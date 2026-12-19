"""Experimental local CTC search for the Nano timestamp head.

The head was optimized to align a known transcript. Unlike forcing a text
onto a recording, our detector permits no match and evaluates each path
against the strongest unconstrained class at each frame. Scores are for
ranking only. Keep this detector out of production until calibrated.
"""

from __future__ import annotations

from itertools import groupby

import numpy as np
from numba import njit

from .acoustic import STEP, Hit, deduplicate

K = 8
SCALE = 12.0
MISSING = 255 / SCALE


def compress(logits: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """8 nonblank IDs + 9 negative log probabilities. Blank is always last."""
    if logits.ndim != 2 or not K < logits.shape[1] <= 65536:
        raise ValueError("Expected 9..65536 classes including the final CTC blank")
    logits = np.asarray(logits, dtype=np.float32)
    nonblank = logits[:, :-1]
    top = np.argpartition(nonblank, -K, axis=1)[:, -K:]
    top_values = np.take_along_axis(nonblank, top, axis=1)
    ordering = np.argsort(-top_values, axis=1)
    ids = np.take_along_axis(top, ordering, axis=1).astype(np.uint16)
    values = np.column_stack((np.take_along_axis(top_values, ordering, axis=1), logits[:, -1]))
    z = logits.max(axis=1, keepdims=True)
    costs = z + np.log(np.exp(logits - z).sum(axis=1, keepdims=True)) - values
    return ids, np.rint(np.clip(costs * SCALE, 0, 255)).astype(np.uint8)


def compress_cuda(logits) -> tuple[np.ndarray, np.ndarray]:
    """Use the same packed layout without transferring dense logits to the host."""
    import torch

    values = logits.float()
    top, indices = values[:, :-1].topk(K, dim=-1, sorted=True)
    selected = torch.cat((top, values[:, -1:]), dim=-1)
    costs = torch.logsumexp(values, dim=-1, keepdim=True) - selected
    scores = (costs * SCALE).clip(0, 255).round().to(torch.uint8)
    return indices.cpu().numpy().astype(np.uint16), scores.cpu().numpy()


def _compact_costs(tokens, ids, scores):
    # Match the dense path's column ordering. Never rebuild a dense vocabulary.
    costs = np.empty((len(ids), len(tokens) + 1), dtype=np.float32)
    costs[:, 0] = scores[:, -1]
    for j, token in enumerate(tokens, 1):
        costs[:, j] = np.where(ids == token, scores[:, :-1], 255).min(axis=1)
    return (costs - scores.min(axis=1, keepdims=True)) / SCALE


def _dense_costs(tokens, logits):
    if min(tokens) < 0 or max(tokens) >= logits.shape[1] - 1:
        raise ValueError("Expected CTC token IDs excluding the blank")
    return np.ascontiguousarray(
        logits.max(axis=1, keepdims=True) - logits[:, [-1, *tokens]], dtype=np.float32
    )


@njit(cache=True, nogil=True)
def _spot(cost, tokens):
    """Best path per end frame, with free starts and explicit repeated-token blanks."""
    n = len(tokens)
    states = 2 * n  # blank, token, blank, token, ..., final token
    prev = np.full(states, np.inf, dtype=np.float32)
    curr = prev.copy()
    starts = np.zeros(states, dtype=np.int64)
    nxt = starts.copy()
    best_cost = np.empty(len(cost), dtype=np.float32)
    best_start = np.empty(len(cost), dtype=np.int64)
    for t in range(len(cost)):
        prev[0] = 0
        starts[0] = t
        for state in range(1, states):
            pred = state - 1
            if (
                state % 2
                and state >= 3
                and tokens[state // 2] != tokens[state // 2 - 1]
                and prev[state - 2] <= prev[pred]
            ):
                pred = state - 2
            if prev[state] < prev[pred]:
                pred = state
            nxt[state] = starts[pred]
            is_label = state % 2 == 1
            column = state // 2 + 1 if is_label else 0
            # Mild path cost prevents long blank runs joining unrelated words.
            curr[state] = prev[pred] + cost[t, column] + (0.01 if is_label else 0.08)
            if t - nxt[state] >= 15 * ((state + 1) // 2):
                curr[state] = np.inf
        best_cost[t] = curr[-1]
        best_start[t] = nxt[-1]
        starts, nxt = nxt, starts
        prev, curr = curr, prev
    return best_start, best_cost


def _search(tokens, archive, get_costs, limit, min_score) -> list[Hit]:
    if not tokens or not archive or limit <= 0:
        return []
    min_frames = len(tokens) * 2 - sum(1 for _ in groupby(tokens))
    labels = np.asarray(tokens, dtype=np.int64)
    hits = []
    for file, data in archive.items():
        values = data if isinstance(data, tuple) else (data,)
        if len(values[0]) < min_frames:
            continue
        costs = get_costs(tokens, *values)
        starts, loss = _spot(costs, labels)
        scores = np.exp(-loss / len(tokens))
        # At least one plausible occurrence of every token is required, even
        # for the low-threshold exploratory mode. A censored top-K is no hit.
        keep = np.flatnonzero((scores >= min_score) & (loss < MISSING - 1))
        if len(keep) > limit * 10:
            keep = keep[np.argsort(-scores[keep], kind="stable")[: limit * 10]]
        hits.extend(
            (file, int(starts[i]) * STEP, int(i + 1) * STEP, float(scores[i])) for i in keep
        )
    return deduplicate(hits, limit)


def search(
    tokens: list[int],
    archive: dict[int, tuple[np.ndarray, np.ndarray]],
    limit: int = 20,
    min_score: float = 0.6,
) -> list[Hit]:
    return _search(tokens, archive, _compact_costs, limit, min_score)


def search_dense(
    tokens: list[int], archive: dict[int, np.ndarray], limit: int = 20, min_score: float = 0.6
) -> list[Hit]:
    return _search(tokens, archive, _dense_costs, limit, min_score)
