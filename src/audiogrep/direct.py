"""Find spoken examples while decoding a file, with optional acoustic-only caching."""

from __future__ import annotations

import os
from collections.abc import Callable, Iterator
from contextlib import ExitStack
from itertools import islice
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from . import acoustic, media
from .cohere import HOP

WIDTH = 64
# A 30 s window spans 375 frames. Its 25 shared frames are split 13:12.
LEAD = (media.OVERLAP + 2 * HOP - 1) // (2 * HOP)
STOP = media.STEP // HOP + LEAD
Hit = tuple[float, float, float]


def _encoded(model, path: Path, cancelled: Callable[[], bool]):
    """Publish the first window immediately, then batch the rest for throughput."""
    size = 1
    if getattr(model, "device", None) == "cuda":
        size = max(1, min(16, int(os.getenv("AUDIOGREP_BATCH", "8"))))
    with media.decoded(path) as chunks:
        batch_size = 1
        while not cancelled():
            batch = list(islice(chunks, batch_size))
            if not batch or cancelled():
                break
            active = [np.max(np.abs(samples)) >= 1e-5 for _, samples, _ in batch]
            pcm = [item[1] for item, use in zip(batch, active, strict=True) if use]
            encoded = iter(model.encode_fast(pcm) if pcm else ())
            parts = []
            for (offset, samples, last), use in zip(batch, active, strict=True):
                count = (len(samples) + HOP - 1) // HOP
                vectors = next(encoded) if use else np.zeros((count, WIDTH), dtype=np.int8)
                if vectors.shape != (count, WIDTH) or vectors.dtype != np.int8:
                    raise ValueError("Unexpected acoustic feature format.")
                left = LEAD if offset else 0
                right = count if last else STOP
                parts.append(vectors[left:right])
            offset, samples, last = batch[-1]
            end = (
                (offset + len(samples)) / media.RATE
                if last
                else (offset // HOP + STOP) * acoustic.STEP
            )
            yield np.concatenate(parts), end, last
            if last:
                break
            batch_size = size


def _cached(cache: Path):
    """Keep query RAM bounded even when the recording spans multiple days."""
    data = np.memmap(cache, mode="r", dtype=np.int8).reshape(-1, WIDTH)
    # Do not pay the inference batch overhead on a repeat search.
    for i in range(0, len(data), acoustic.SHARD_FRAMES):
        end = min(i + acoustic.SHARD_FRAMES, len(data))
        yield data[i:end], end * acoustic.STEP, end == len(data)


def spoken(
    model,
    path: Path,
    query: np.ndarray,
    min_score: float,
    cancelled: Callable[[], bool],
    *,
    cache: Path | None = None,
) -> Iterator[tuple[float, list[Hit]]]:
    """Yield cumulative audio seconds and per-batch hits at global file times.

    Keep an overlap of two query lengths, the longest allowed DTW path.
    Assign hits by their midpoint to exactly one side of each search seam.
    """
    if cancelled() or not len(query) or not np.any(query):
        return
    with ExitStack() as stack:
        size = cache.stat().st_size if cache is not None and cache.is_file() else 0
        output = None
        if cache is not None and size and size % WIDTH == 0:
            blocks = _cached(cache)
        else:
            blocks = _encoded(model, path, cancelled)
            if cache is not None:
                temp = Path(stack.enter_context(TemporaryDirectory(dir=cache.parent))) / "frames"
                output = stack.enter_context(temp.open("wb"))
        stack.callback(blocks.close)
        tail = np.empty((0, WIDTH), dtype=np.int8)
        seen = 0
        for block, seconds, last in blocks:
            if cancelled():
                return
            if output is not None:
                block.tofile(output)
            origin = seen - len(tail)
            frames = np.concatenate((tail, block)) if len(tail) else block
            left = max(0, seen - len(query)) * acoustic.STEP
            seen += len(block)
            right = (seen if last else seen - len(query)) * acoustic.STEP
            shift = origin * acoustic.STEP
            hits = []
            for _, start, end, score in acoustic.search(query, {0: frames}, 200, min_score):
                start = round(shift + start, 6)
                end = min(seconds, round(shift + end, 6))
                if start < end and left <= (start + end) / 2 < right:
                    hits.append((start, end, score))
            if cancelled():
                return
            if last and output is not None:
                output.close()
                temp.replace(cache)
            tail = frames[-2 * len(query) :].copy()
            yield seconds, hits
