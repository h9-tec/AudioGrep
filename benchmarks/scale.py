"""Opt-in synthetic memory-bounded test of the acoustic retrieval stage."""

import argparse
import json
import resource
from pathlib import Path
from time import perf_counter

import numpy as np

from audiogrep.acoustic import STEP, deduplicate, search

from .corpus import ROOT


def measure(hours: int, shard_hours: int, repeats: int, seed=314159) -> dict:
    """Measure each search across all simulated hours, excluding fixture generation."""
    rng = np.random.default_rng(seed)
    frames = round(3600 / STEP)
    length = 10
    needle = rng.integers(-64, 65, size=(length, 64), dtype=np.int8)
    # Warm the native kernels and JIT compiler outside the timed region.
    search(needle, {0: needle.copy()})
    totals = np.zeros(repeats)
    found = [[] for _ in range(repeats)]
    for first in range(0, hours, shard_hours):
        # Distinct 1-hour files plus one exact query embedded in the final file.
        archive = {
            i: rng.integers(-64, 65, size=(frames, 64), dtype=np.int8)
            for i in range(first, min(first + shard_hours, hours))
        }
        if hours - 1 in archive:
            archive[hours - 1][100 : 100 + length] = needle
        for i, hits in enumerate(found):
            start = perf_counter()
            hits.extend(search(needle, archive))
            totals[i] += perf_counter() - start
        del archive
    for i, hits in enumerate(found):
        start = perf_counter()
        best = deduplicate(hits, 20)
        totals[i] += perf_counter() - start
        if not best or best[0][0] != hours - 1 or abs(best[0][1] - 100 * STEP) > STEP:
            raise AssertionError("Failed to retrieve exact injected query")
    return {
        "method": "sequential shards of synthetic 64-D INT8 frames; retrieval only",
        "hours": hours,
        "shard_hours": shard_hours,
        "query_frames": length,
        "frames": frames * hours,
        "embedding_bytes": frames * hours * 64,
        "seed": seed,
        "timings_s": totals.tolist(),
        "median_s": float(np.median(totals)),
        "peak_rss_kib_linux": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hours", nargs="+", type=int, choices=(10, 100, 1000), default=[100])
    parser.add_argument("--shard-hours", type=int, choices=range(1, 21), default=10)
    parser.add_argument("--repeats", type=int, choices=range(1, 11), default=3)
    parser.add_argument("--out", type=Path, default=ROOT / "results")
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    for hrs in args.hours:
        result = measure(hrs, args.shard_hours, args.repeats)
        (args.out / f"scale-{hrs}.json").write_text(json.dumps(result, indent=2) + "\n")
        print(json.dumps(result, indent=2), flush=True)
