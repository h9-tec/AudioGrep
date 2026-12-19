"""Measure hot acoustic retrieval at scale. No synthetic speech or extrapolation.

The timed index holds every frame of the requested duration. Its background
is independent normalized random INT8 vectors, not speech. Each genuine probe
comes from a different speaker pool than its inserted FLEURS target. The main
timings exclude encoding and I/O. A separate PCM-to-hits pass includes encoding.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import resource
import sqlite3
import sys
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

import numpy as np
import soundfile as sf

from audiogrep import acoustic
from audiogrep.acoustic import STEP
from audiogrep.engine import FORMAT, FRAME
from audiogrep.retrieval import cuda_lists

from .corpus import ROOT
from .metrics import assignments

PER_HOUR = round(3600 / STEP)
SEED = 314159


@dataclass
class Probe:
    term: str
    language: str
    pcm: np.ndarray
    vectors: np.ndarray
    truth: list[dict]


def background(rng, count):
    """Independent coordinates, uniform before L2 normalization and rounding."""
    x = rng.integers(-128, 128, (count, 64), dtype=np.int8).astype(np.float32)
    norm = np.sqrt(np.einsum("ij,ij->i", x, x))
    x *= (256.0 / np.maximum(1.0, norm))[:, None]
    np.rint(x, out=x)
    return np.clip(x, -127, 127, out=x).astype(np.int8)


def load_speech(folder, library, model, count):
    """Read the real 10-hour frame files without opening a writable engine."""
    db = (library / "library.sqlite").resolve(strict=True).as_uri()
    with sqlite3.connect(db + "?mode=ro&immutable=1", uri=True) as conn:
        rows = conn.execute(
            "SELECT id,path,storage FROM files WHERE status='ready' AND version=? ORDER BY id",
            (f"{FORMAT}:{model.version}",),
        ).fetchall()
    files = {Path(path).name: fid for fid, path, _ in rows}
    expected = {p.name for p in (folder / "media").glob("*.wav")}
    if not rows or set(files) != expected or len(files) != len(rows):
        raise ValueError("Select a complete, idle full-index matching the query model")
    speech = {
        fid: np.memmap(library / storage, mode="r", dtype=FRAME)["embedding"]
        for fid, _, storage in rows
    }
    labels = json.loads((folder / "labels.json").read_text())
    probes = []
    for language in ("ar_eg", "en_us"):
        chosen = [q for q in labels if q["language"] == language and q["truth"]]
        for q in chosen[: count // 2]:
            path = folder / "queries" / f"{language}_{q['term']}.wav"
            pcm, rate = sf.read(path, dtype="float32")
            if rate != 16_000 or pcm.ndim != 1:
                raise ValueError(f"Expected mono 16 kHz probe: {path}")
            truth = [dict(t, file=files[t["file"]]) for t in q["truth"]]
            query = model.encode_fast([pcm])[0]
            probes.append(Probe(q["term"], language, pcm, query, truth))
    if len(probes) != count or len({q.term for q in probes}) != count:
        raise ValueError("Not enough distinct labeled probes")
    return speech, probes


def plant(final, file_id, probes, speech, exact):
    """Space one target per query across the last hour. Preserve real context."""
    spacing = len(final) // (len(probes) + 2)
    targets = []
    for i, probe in enumerate(probes, 1):
        span = probe.truth[0]
        source = speech[span["file"]]
        left = max(0, math.floor(span["start"] / STEP) - 16)
        right = min(len(source), math.ceil(span["end"] / STEP) + 16)
        if not 0 < right - left < spacing:
            raise ValueError("Invalid source interval or insufficient space to plant targets")
        pos = i * spacing
        # Silent target-context rows are skipped by FrameIndex. Keep synthetic
        # distractors there so every simulated 80 ms slot really is indexed.
        block = source[left:right]
        active = np.any(block, axis=1)
        final[pos : pos + len(block)][active] = block[active]
        offset = (pos - left) * STEP
        targets.append([dict(file=file_id, start=span["start"] + offset, end=span["end"] + offset)])
    pos = len(final) - len(exact) - 32
    final[pos : pos + len(exact)] = exact
    return targets, dict(file=file_id, start=pos * STEP, end=(pos + len(exact)) * STEP)


def build(hours, lists, probes_per_frame, seed, cuda, speech, probes):
    from audiogrep.ann import FrameIndex

    start = perf_counter()
    rng = np.random.default_rng(seed)
    exact = background(rng, 10)
    index = FrameIndex(background(rng, 32 * lists), lists=lists, probes=probes_per_frame)
    if cuda:
        import torch

        centroids = torch.tensor(index.centroids, device="cuda", dtype=torch.float32).T.contiguous()
    trained = perf_counter()
    archive = {}
    for fid in range(1, hours + 1):
        frames = background(rng, PER_HOUR)
        if fid == hours:
            targets, exact_span = plant(frames, fid, probes, speech, exact)
        archive[fid] = frames
        if cuda:
            index.add_assigned(fid, frames, cuda_lists(frames, centroids))
        else:
            index.add(fid, frames)
        if fid == 1 or fid % 100 == 0 or fid == hours:
            print(
                f"Built {fid}/{hours} hours in {perf_counter() - start:.1f}s",
                file=sys.stderr,
                flush=True,
            )
    elapsed = perf_counter() - start
    return (
        index,
        archive,
        targets,
        exact,
        exact_span,
        {
            "train_s": round(trained - start, 3),
            "build_s_including_training_and_background": round(elapsed, 3),
            "archive_bytes": sum(a.nbytes for a in archive.values()),
        },
    )


def latency(samples):
    values = np.asarray(samples)
    return {
        "queries": len(values),
        "p50_ms": round(float(np.percentile(values, 50)), 3),
        "p95_ms": round(float(np.percentile(values, 95)), 3),
        "max_ms": round(float(values.max()), 3),
    }


def matched_ranks(truth, hits):
    intervals = [dict(file=fid, start=a, end=b) for fid, a, b, _ in hits]
    return sorted(rank + 1 for rank in assignments(truth, intervals).values())


def evaluate(probes, targets, run, seed):
    """Single sequential requests, excluding two warm-up queries and scoring."""
    for p in probes[:2]:
        run(p)
    records = []
    for i in np.random.default_rng(seed).permutation(len(probes)):
        p = probes[i]
        start = perf_counter()
        hits = run(p)
        elapsed = (perf_counter() - start) * 1000
        ranks = matched_ranks(targets[i], hits)
        records.append(
            dict(
                term=p.term,
                language=p.language,
                frames=len(p.vectors),
                ms=round(elapsed, 4),
                ranks=ranks,
                returned=len(hits),
            )
        )
    tp = sum(len(row["ranks"]) for row in records)
    returned = sum(row["returned"] for row in records)
    positives = sum(map(len, targets))
    return {
        **latency([r["ms"] for r in records]),
        "targets": positives,
        "matched": tp,
        "returned": returned,
        "top1_queries": sum(1 in row["ranks"] for row in records),
        "recall_at_20": tp / positives,
        "precision_at_20": tp / returned if returned else None,
        "records": records,
    }


def frame_search(index, probes, targets, seed):
    for p in probes[:2]:
        index.search(p.vectors, k=512)
    times = []
    covered = 0
    for i in np.random.default_rng(seed).permutation(len(probes)):
        p = probes[i]
        start = perf_counter()
        _, ids, positions = index.search(p.vectors, k=512)
        times.append((perf_counter() - start) * 1000)
        span = targets[i][0]
        covered += int(
            np.any(
                (ids == span["file"])
                & (positions >= math.floor(span["start"] / STEP))
                & (positions < math.ceil(span["end"] / STEP))
            )
        )
    return {**latency(times), "queries_with_any_target_frame": covered}


def benchmark(args):
    import faiss
    import torch

    from audiogrep.cohere import CohereModel

    if args.cuda and not torch.cuda.is_available():
        raise RuntimeError("--cuda requires a CUDA-capable PyTorch installation and GPU")
    model = CohereModel()
    folder = args.root / "full"
    speech, probes = load_speech(folder, args.library, model, args.queries)
    report = {
        "hours": args.hours,
        "frames": args.hours * PER_HOUR,
        "seed": args.seed,
        "model": model.version,
        "query_device": model.device,
        "assignment": torch.cuda.get_device_name() if args.cuda else "CPU",
        "search": "CPU FAISS IVF + candidate voting + DTW. No transcript or decoding.",
        "threads": faiss.omp_get_max_threads(),
        "labels_sha256": hashlib.sha256((folder / "labels.json").read_bytes()).hexdigest(),
        "background": "Independent seeded uniform coordinates normalized to L2 256, rounded to INT8.",
        "targets": "First positive terms per language. Active frames of first labeled span "
        "plus 16 frames on each side copied into the last hour. Independent FLEURS probes.",
        "scoring": "Same file, temporal IoU >= 0.30. Top 20, min score 0.59. "
        "Provisional reference timing. Synthetic distractors do not estimate real-speech accuracy.",
        "timing": "Two warmups per pass. Single requests, clock stops before scoring. "
        "lookup_ms uses precomputed embeddings. pcm_to_hits_ms includes support for one "
        "mono 16 kHz PCM example, excluding file reads and HTTP.",
    }
    if not args.skip_control:
        report["real_full_frame_scan"] = evaluate(
            probes,
            [p.truth for p in probes],
            lambda p: acoustic.search(p.vectors, speech),
            args.seed,
        )
        report["real_full_hours"] = sum(map(len, speech.values())) * STEP / 3600
    index, archive, targets, exact, exact_span, stats = build(
        args.hours, args.lists, args.probes, args.seed, args.cuda, speech, probes
    )
    if index.ntotal != report["frames"]:
        raise AssertionError(f"Expected {report['frames']} actual entries, saw {index.ntotal}")
    report.update(
        **stats,
        index_entries=index.ntotal,
        index_payload_bytes=index.ntotal * 72,
        lists=index.lists,
        probes=index.probes,
        exact_control_top1=matched_ranks([exact_span], acoustic.lookup(exact, index, archive))
        == [1],
    )
    report["lookup_ms"] = evaluate(
        probes, targets, lambda p: acoustic.lookup(p.vectors, index, archive), args.seed + 1
    )
    report["frame_neighbors_ms"] = frame_search(index, probes, targets, args.seed + 2)
    report["pcm_to_hits_ms"] = evaluate(
        probes,
        targets,
        lambda p: acoustic.lookup(model.encode_fast([p.pcm])[0], index, archive),
        args.seed + 3,
    )
    report["peak_rss_kib_linux"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hours", type=int, default=1, help="90M frames at 2000, allow ~18GB RAM")
    parser.add_argument("--lists", type=int, default=4096)
    parser.add_argument("--probes", type=int, default=16)
    parser.add_argument("--queries", type=int, default=24, help="Even count between 2 and 60")
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument(
        "--cuda", action="store_true", help="Use GPU for IVF assignment at build time"
    )
    parser.add_argument("--skip-control", action="store_true", help="Skip the real 10h full scan")
    parser.add_argument("--root", type=Path, default=ROOT / "data")
    parser.add_argument("--library", type=Path, default=ROOT / "results/release/full-index")
    parser.add_argument("--out", type=Path, default=ROOT / "results", help="Output directory")
    args = parser.parse_args()
    if not 2 <= args.queries <= 60 or args.queries % 2:
        parser.error("Select an even query count between 2 and 60")
    if args.hours < 1 or not 1 <= args.probes <= args.lists <= 8192:
        parser.error("Expected positive hours and 1 <= probes <= lists <= 8192")
    report = benchmark(args)
    args.out.mkdir(parents=True, exist_ok=True)
    dest = args.out / f"ann-scale-{args.hours}h.json"
    dest.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    for section in report.values():
        if isinstance(section, dict):
            section.pop("records", None)
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
