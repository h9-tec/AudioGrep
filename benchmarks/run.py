"""Time production search paths and score their top 20 matches against frozen labels."""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import re
from pathlib import Path
from time import perf_counter

from audiogrep.cohere import CohereModel

from .corpus import PROFILES, ROOT
from .labels import label, make_probes
from .metrics import summarize


def queries(engine, q):
    term = q["term"]
    return {
        "transcript": lambda: engine.search_text(term, limit=20, fuzzy=True),
        "typed_exact": lambda: engine.search_text(term, limit=20),
        "ctc": lambda: engine.search_text(term, limit=20, ctc=True, transcript=False),
        "typed_hybrid": lambda: engine.search_text(term, limit=20, ctc=True, fuzzy=True),
        "audio": lambda: engine.search_audio(q["path"], limit=20, hybrid=False),
        "spoken_hybrid": lambda: engine.search_audio(q["path"], limit=20),
    }


def query_runs(engine, labels):
    # Warm model, Numba and SQLite caches before timing.
    for lookup in queries(engine, labels[0]).values():
        lookup()
    rows = []
    for q in labels:
        result = {k: q[k] for k in ("language", "term", "truth")}
        result.update(hits={}, ms={})
        for name, lookup in queries(engine, q).items():
            start = perf_counter()
            hits = lookup()
            result["ms"][name] = round((perf_counter() - start) * 1000, 2)
            result["hits"][name] = [
                {k: hit[k] for k in ("file", "start", "end", "score")} for hit in hits
            ]
        rows.append(result)
        print(q["language"], q["term"], flush=True)
    return rows


def report(folder: Path, out: Path, report_tag: str = ""):
    import torch

    from audiogrep.engine import Engine

    model = CohereModel()
    labels = label(folder, model)
    make_probes(folder, labels)
    db = out / f"{folder.name}-index"
    db.mkdir(parents=True, exist_ok=True)
    engine = Engine(data_dir=db, model=model)
    t = perf_counter()

    def progress(name, current, total):
        if not name:
            print(f"Indexed {current}/{total} · {perf_counter() - t:.1f}s", flush=True)

    engine.index(folder / "media", progress=progress)
    index_wall_s = perf_counter() - t
    files = engine.files()
    expected = {p.name for p in (folder / "media").glob("*.wav")}
    bad = [(f["path"], f.get("error")) for f in files if f["status"] != "ready"]
    if bad or not files or {Path(f["path"]).name for f in files} != expected:
        raise RuntimeError(f"Benchmark index has missing, unexpected or failed media: {bad}")
    records = query_runs(engine, labels)
    duration_h = sum(f["duration"] for f in files) / 3600
    verified = all(s["verified"] for q in labels for s in [q["probe"], *q["truth"]])
    size_bytes = sum(p.stat().st_size for p in db.rglob("*") if p.is_file())
    results = {
        "profile": folder.name,
        "model": model.version,
        "device": torch.cuda.get_device_name() if torch.cuda.is_available() else platform.machine(),
        "labels_sha256": hashlib.sha256((folder / "labels.json").read_bytes()).hexdigest(),
        "manually_verified": verified,
        "duration_h": duration_h,
        "index_wall_s_including_cache_hits": round(index_wall_s, 2),
        "index_bytes": size_bytes,
        "mb_per_hour": size_bytes / duration_h / 1e6,
        "metrics": summarize(records, duration_h),
        "records": records,
    }
    suffix = f"-{report_tag}" if report_tag else ""
    path = out / f"{folder.name}{suffix}.json"
    path.write_text(json.dumps(results, indent=2, ensure_ascii=False) + "\n")
    print("Report:", path)
    print(json.dumps({k: v for k, v in results.items() if k != "records"}, indent=2))
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", choices=[*PROFILES, "supplemental"], default="smoke")
    parser.add_argument("--root", type=Path, default=ROOT / "data")
    parser.add_argument("--out", type=Path, default=ROOT / "results")
    parser.add_argument("--require-cuda", action="store_true", help="Fail before indexing on CPU")
    parser.add_argument(
        "--report-tag",
        default="",
        help="Optional suffix for a separate report using the same index",
    )
    args = parser.parse_args()
    if args.report_tag and not re.fullmatch(r"[a-zA-Z0-9_-]+", args.report_tag):
        parser.error("Use letters, digits, dash or underscore in --report-tag")
    if args.require_cuda:
        import torch

        if not torch.cuda.is_available():
            parser.error("The selected Python environment cannot access CUDA.")
        print(torch.cuda.get_device_name(), flush=True)
    report((args.root / args.profile).resolve(), args.out.resolve(), args.report_tag)
