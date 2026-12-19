"""Compare indexed spoken search to frozen exact-search reports on the same clips."""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import shutil
import tempfile
from pathlib import Path
from time import perf_counter

import numpy as np

from audiogrep import acoustic, media
from audiogrep.engine import Engine

from .corpus import ROOT
from .metrics import summarize

METHODS = ("audio", "spoken_hybrid")
BASELINES = {"confirmation": "confirmation.json", "full": "full-final.json"}


def build(engine):
    rows = engine._select(None, None, metadata=True)
    archive = {fid: x["embedding"] for fid, x in engine._archive(rows).items()}
    if not rows or len(rows) != len(engine.files()):
        raise ValueError("The snapshot has missing or stale recordings")
    start = perf_counter()
    engine.retrieval.clear()
    if not engine.prepare_lookup():
        raise RuntimeError("Cannot build a candidate index from this snapshot")
    index = engine.retrieval.index
    stats = {
        "lists": index.lists,
        "probes": index.probes,
        "frames": index.ntotal,
        "build_and_save_s": round(perf_counter() - start, 3),
    }
    print("Built frame index", stats, flush=True)
    return archive, stats


def elapsed(start):
    return round((perf_counter() - start) * 1000, 3)


def measure(engine, archive, folder, label, baseline):
    path = folder / "queries" / f"{label['language']}_{label['term']}.wav"
    if any(label[key] != baseline[key] for key in ("language", "term", "truth")):
        raise ValueError("Baseline and query labels are out of sync")
    record = {key: baseline[key] for key in ("language", "term", "truth")}
    record["hits"] = {"transcript": baseline["hits"]["transcript"]}
    record["ms"] = {}
    for method in METHODS:
        start = perf_counter()
        samples = media.query_samples(path)
        rows = engine._select(None, None, metadata=True)
        engine.retrieval.prepare(rows)
        phrases, query = engine.prepare_audio(samples, hybrid=method == "spoken_hybrid")
        match = perf_counter()
        hits = engine.match_audio(rows, samples, phrases, query, 20, 0.59)
        record["ms"][method] = elapsed(start)
        record["ms"][method + "_match"] = elapsed(match)
        record["hits"][method] = [
            {key: h[key] for key in ("file", "start", "end", "score")} for h in hits
        ]
    # Explicitly time coarse search, temporal voting, and DTW on an encoded example.
    start = perf_counter()
    acoustic.lookup(query, engine.retrieval.index, archive, 200, 0.35)
    record["ms"]["lookup"] = elapsed(start)
    return record


def evaluate(engine, archive, stats, folder, out, device):
    profile = folder.name
    source = out / BASELINES[profile]
    baseline = json.loads(source.read_text())
    content = (folder / "labels.json").read_bytes()
    labels = json.loads(content)
    hours = sum(f["duration"] for f in engine.files()) / 3600
    if (
        baseline["labels_sha256"] != hashlib.sha256(content).hexdigest()
        or baseline["model"] != engine.model.version
        or not np.isclose(hours, baseline["duration_h"])
    ):
        raise ValueError("The frozen baseline, query set, model and library must match")
    measure(engine, archive, folder, labels[0], baseline["records"][0])
    records = []
    for label, original in zip(labels, baseline["records"], strict=True):
        records.append(measure(engine, archive, folder, label, original))
        if len(records) % 20 == 0:
            print(profile, len(records), "queries complete", flush=True)
    timing = {}
    for key in records[0]["ms"]:
        values = np.asarray([row["ms"][key] for row in records])
        timing[key] = dict(zip(("p50", "p95"), np.round(np.percentile(values, [50, 95]), 2)))
    metrics = summarize(records, hours)
    comparison = {}
    for method in METHODS:
        comparison[method] = {
            "exact": baseline["metrics"]["overall"][method],
            "ann": metrics["overall"][method],
        }
    report = {
        "profile": profile,
        "baseline": source.name,
        "model": engine.model.version,
        "device": device,
        "baseline_device": baseline["device"],
        "labels_sha256": baseline["labels_sha256"],
        "manually_verified": baseline["manually_verified"],
        "duration_h": hours,
        "index": stats,
        "timing_ms": timing,
        "comparison": comparison,
        "metrics": metrics,
        "records": records,
    }
    dest = out / f"{profile}-ann.json"
    dest.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    print(dest, json.dumps({"timing_ms": timing, "comparison": comparison}, indent=2), flush=True)


def main():
    import torch

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", nargs="+", choices=BASELINES, default=list(BASELINES))
    parser.add_argument("--out", type=Path, default=ROOT / "results" / "release")
    parser.add_argument("--root", type=Path, default=ROOT / "data")
    parser.add_argument("--require-cuda", action="store_true")
    args = parser.parse_args()
    if args.require_cuda and not torch.cuda.is_available():
        parser.error("CUDA is unavailable")
    device = torch.cuda.get_device_name() if torch.cuda.is_available() else platform.machine()
    # Engine may write SQLite metadata. Never mutate the frozen reference library.
    with tempfile.TemporaryDirectory() as tmp:
        snapshot = shutil.copytree(args.out / "full-index", Path(tmp) / "snapshot")
        engine = Engine(data_dir=snapshot)
        archive, stats = build(engine)
        for profile in args.profile:
            evaluate(engine, archive, stats, args.root / profile, args.out, device)


if __name__ == "__main__":
    main()
