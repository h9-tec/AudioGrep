"""Compact spoken-example retrieval. All frame coordinates use an 80 ms grid."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np
from numba import njit

STEP = 0.08
# Bound the two FP32 copies (FAISS and DTW) to about 256 MB combined.
SHARD_FRAMES = 500_000
Hit = tuple[int, float, float, float]


def _normalize(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    return x / np.maximum(1e-8, np.linalg.norm(x, axis=1, keepdims=True))


@dataclass(frozen=True)
class Projection:
    mean: np.ndarray
    components: np.ndarray

    @classmethod
    def fit(cls, matrix: np.ndarray, dimensions: int = 64) -> Projection:
        """Fit once on calibration speech. Never fit on the query or per file."""
        if matrix.ndim != 2 or len(matrix) < 2 or not np.isfinite(matrix).all():
            raise ValueError("PCA needs at least two finite frame vectors")
        x = _normalize(matrix)
        mean = x.mean(axis=0)
        x -= mean
        # Only the hidden-width covariance needs to be decomposed.
        eigenvalues, axes = np.linalg.eigh(x.T @ x)
        k = min(dimensions, matrix.shape[1])
        axes = axes[:, -k:][:, ::-1]
        # Partial whitening reduces speaker/channel bias without amplifying tiny modes.
        weights = np.maximum(eigenvalues[-k:][::-1], 1e-4) ** -0.25
        return cls(mean, np.ascontiguousarray(axes * weights))

    @classmethod
    def random(cls, width: int, dimensions: int = 64) -> Projection:
        """Deterministic fallback for experimental layers without calibration."""
        axes = np.random.default_rng(42).standard_normal((width, dimensions), dtype=np.float32)
        return cls(np.zeros(width, np.float32), axes)

    def save(self, path):
        np.savez_compressed(path, mean=self.mean, components=self.components)

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as data:
            return cls(data["mean"].copy(), data["components"].copy())

    def transform(self, matrix: np.ndarray) -> np.ndarray:
        projected = (_normalize(matrix) - self.mean) @ self.components
        normalized = _normalize(projected)
        return np.clip(np.rint(normalized * 256), -127, 127).astype(np.int8)


@njit(cache=True, nogil=True)
def _dtw(similarity):
    """Query against a local subsequence with steps (1,1), (2,1) or (1,2).

    Each step pays one cost per query frame. Limiting the slope prevents a
    single strong frame from being matched to an entire word. No penalty is
    charged for extra audio before or after the query.
    """
    n, m = similarity.shape
    starts = np.zeros((n + 1, m + 1), dtype=np.int32)
    costs = np.full((n + 1, m + 1), np.inf, dtype=np.float32)
    for j in range(m + 1):
        costs[0, j] = 0
        starts[0, j] = j
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            cost = 1 - similarity[i - 1, j - 1]
            best = costs[i - 1, j - 1] + cost
            start = starts[i - 1, j - 1]
            if i >= 2:
                skip_q = costs[i - 2, j - 1] + cost + (1 - similarity[i - 2, j - 1]) + 0.08
                if skip_q < best:
                    best, start = skip_q, starts[i - 2, j - 1]
            if j >= 2:
                skip_a = costs[i - 1, j - 2] + (cost + 1 - similarity[i - 1, j - 2]) / 2 + 0.04
                if skip_a < best:
                    best, start = skip_a, starts[i - 1, j - 2]
            costs[i, j] = best
            starts[i, j] = start
    end = np.argmin(costs[n])
    return starts[n, end], end, 1 - costs[n, end] / n


def _candidates(query, frames, offsets, budget):
    """Frame neighbours vote for a start offset inside a single recording."""
    import faiss

    index = faiss.IndexFlatIP(query.shape[1])
    index.add(frames)
    nn = min(len(frames), 512)
    similarities, indices = index.search(query, nn)
    # Each query frame contributes its strongest neighbour in a time bucket.
    # Two staggered grids avoid splitting a cluster at a bucket boundary.
    file_ids = np.searchsorted(offsets[1:], indices, side="right")
    predicted = indices - np.arange(len(query))[:, None]
    predicted = np.maximum(offsets[file_ids], predicted)
    width = max(2, len(query) // 3)
    candidates = []
    for shift in (0, width // 2):
        bucket = np.maximum(offsets[file_ids], ((predicted + shift) // width) * width - shift)
        unique, reverse = np.unique(bucket, return_inverse=True)
        votes = np.zeros((len(query), len(unique)), dtype=np.float32)
        np.maximum.at(
            votes, (np.arange(len(query))[:, None], reverse.reshape(bucket.shape)), similarities
        )
        score = votes.sum(axis=0)
        top = np.argsort(-score, kind="stable")[:budget]
        candidates.extend(zip(score[top], unique[top]))
    # Keep distinct regions. DTW handles the uncertainty in exact onset.
    used = set()
    for _, start in sorted(candidates, key=lambda row: (-row[0], row[1])):
        row = np.searchsorted(offsets, start, side="right") - 1
        key = (row, start // width)
        if key not in used:
            yield row, int(start)
            used.add(key)
            if len(used) >= budget:
                return


def search(
    query: np.ndarray,
    archive: Mapping[int, np.ndarray],
    limit: int = 20,
    min_score: float = 0.59,
) -> list[Hit]:
    """Return file ID, beginning, exclusive end and cosine-derived rank score."""
    if not archive or not len(query) or limit <= 0:
        return []
    active = np.flatnonzero(np.any(query, axis=1))
    if not len(active):
        return []
    query = _normalize(query[active[0] : active[-1] + 1])
    hits = []
    for group in _shards(archive, len(query)):
        hits.extend(_search_shard(query, group, min_score))
        hits = deduplicate(hits, limit)
    return hits


def _shards(archive, length):
    """Group complete files. Overlap splits within a file by the longest DTW path."""
    batch, size = [], 0
    for key, frames in archive.items():
        if len(frames) * 2 < length:
            continue
        if batch and size + len(frames) > SHARD_FRAMES:
            yield batch
            batch, size = [], 0
        start = 0
        while len(frames) - start > SHARD_FRAMES:
            yield [(key, start, frames[start : start + SHARD_FRAMES])]
            start += max(1, SHARD_FRAMES - 2 * length)
        batch.append((key, start, frames[start:]))
        size += len(frames) - start
    if batch:
        yield batch


def _search_shard(query, group, min_score):
    if not any(block.any() for _, _, block in group):
        return []
    offsets = np.cumsum([0] + [len(block) for _, _, block in group])
    frames = np.empty((offsets[-1], query.shape[1]), dtype=np.float32)
    for i, (_, _, block) in enumerate(group):
        frames[offsets[i] : offsets[i + 1]] = _normalize(block)
    hits = []
    for row, pos in _candidates(query, frames, offsets, 200):
        left = max(offsets[row], pos - len(query) // 2)
        right = min(offsets[row + 1], pos + 2 * len(query))
        start, end, score = _dtw(query @ frames[left:right].T)
        if score < min_score or end <= start:
            continue
        key, base, _ = group[row]
        origin = base + int(left - offsets[row])
        hits.append((key, (origin + start) * STEP, (origin + end) * STEP, min(score, 1.0)))
    return hits


def deduplicate(hits: list[Hit], limit: int) -> list[Hit]:
    """Keep strongest interval when two predictions cover the same speech."""
    accepted = []
    for hit in sorted(hits, key=lambda item: (-item[3], item[0], item[1])):
        key, a, b, _ = hit
        if any(
            key == other and min(b, d) - max(a, c) >= 0.5 * min(b - a, d - c)
            for other, c, d, _ in accepted
        ):
            continue
        accepted.append(hit)
        if len(accepted) >= limit:
            break
    return accepted


def _vote(scores, files, positions, budget):
    """Vote in local time. Pack file and window in one sortable 64-bit key."""
    times = np.arange(len(scores))[:, None]
    valid = (files >= 0) & (positions >= 0) & np.isfinite(scores)
    if not valid.any():
        return
    starts = np.maximum(positions - times, 0)
    width = max(2, len(scores) // 3)
    prefix = files[valid].astype(np.int64) << 32
    frames = np.broadcast_to(times, scores.shape)[valid]
    votes = np.maximum(scores[valid], 0)
    candidates = []
    for shift in (0, width // 2):
        bins = (starts[valid] + shift) // width
        keys = prefix | bins
        # One vote per query frame in each time bin.
        order = np.lexsort((-votes, frames, keys))
        keys_sorted, t_sorted = keys[order], frames[order]
        first = np.r_[True, (keys_sorted[1:] != keys_sorted[:-1]) | (t_sorted[1:] != t_sorted[:-1])]
        unique, begin = np.unique(keys_sorted[first], return_index=True)
        totals = np.add.reduceat(votes[order[first]], begin)
        for j in np.argsort(-totals, kind="stable")[:budget]:
            code = int(unique[j])
            candidates.append(
                (float(totals[j]), code >> 32, max(0, (code & 0xFFFFFFFF) * width - shift))
            )
    used = set()
    for _, fid, pos in sorted(candidates, key=lambda x: (-x[0], x[1], x[2])):
        key = (fid, pos // width)
        if key not in used:
            used.add(key)
            yield fid, pos
            if len(used) >= budget:
                return


def lookup(query, index, archive, limit=20, min_score=0.59, *, file_ids=None):
    """Find temporal candidates without materializing or scanning archive embeddings."""
    if not len(query) or limit <= 0:
        return []
    active = np.flatnonzero(np.any(query, axis=1))
    if not len(active):
        return []
    query = query[active[0] : active[-1] + 1]
    scores, files, positions = index.search(query, k=512, file_ids=file_ids)
    normalized = _normalize(query)
    hits = []
    for fid, pos in _vote(scores, files, positions, 200):
        if fid not in archive:
            continue
        left = max(0, pos - len(query) // 2)
        window = archive[fid][left : pos + 2 * len(query)]
        if len(window) * 2 < len(query):
            continue
        start, end, score = _dtw(normalized @ _normalize(window).T)
        if end > start and score >= min_score:
            hits.append((fid, (left + start) * STEP, (left + end) * STEP, min(score, 1.0)))
    return deduplicate(hits, limit)
