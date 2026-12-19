"""Evaluate an idle AudioGrep index against frozen human reference segments.

Use --data DIR with the schema in benchmarks/README.md. The built-in scorer
is self-contained. Passing --evaluator DIR executes trusted local Python code.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import random
import shutil
import sys
import tempfile
from collections import Counter
from pathlib import Path
from time import perf_counter

import numpy as np

from audiogrep.engine import Engine
from audiogrep.text import normalize

ROOT = Path(__file__).resolve().parent
METHODS = {
    "text": ("queries", "search_text", {"fuzzy": False}),
    "fuzzy": ("queries", "search_text", {"fuzzy": True}),
    "voice": ("voice", "search_audio", {"min_score": 0.59}),
    "broad": ("voice", "search_audio", {"min_score": 0.43}),
    "acoustic": ("voice", "search_audio", {"min_score": 0.59, "hybrid": False}),
    "voice-text": ("voice", "search_text", {"fuzzy": False}),
}


class MidpointScorer:
    """One credit per reference segment, with duplicate hits excluded from precision."""

    LIMIT = 20
    TOL = 0.3
    STOP = frozenset()

    @staticmethod
    def fold(value):
        return normalize(value).replace("ة", "ه").replace("ى", "ي")

    @classmethod
    def tokens(cls, value):
        return cls.fold(value).split()

    @classmethod
    def score(cls, hits, key):
        matched = set()
        wrong = 0
        for hit in hits:
            midpoint = (hit["start"] + hit["end"]) / 2
            for i, (name, start, end) in enumerate(key):
                if name == hit["file"] and start - cls.TOL <= midpoint <= end + cls.TOL:
                    matched.add(i)
                    break
            else:
                wrong += 1
        count = len(matched)
        return dict(
            hits=len(hits),
            occ=len(key),
            right=count,
            found=count,
            wrong=wrong,
            dup=len(hits) - wrong - count,
        )

    @staticmethod
    def summarize(rows):
        found = sum(r["found"] for r in rows)
        total = sum(r["occ"] for r in rows)
        wrong = sum(r["wrong"] for r in rows)
        return {
            "queries": len(rows),
            "occurrences": total,
            "found": found,
            "wrong": wrong,
            "precision": round(100 * found / (found + wrong), 1) if found + wrong else None,
            "recall": round(100 * found / total, 1) if total else None,
            "absent_with_hits": sum(not r["occ"] and r["hits"] > 0 for r in rows),
        }


def load_scorer(folder=None):
    """Reuse evaluate.py and its sibling import without writing bytecode there."""
    if folder is None:
        return MidpointScorer

    def load(name):
        spec = importlib.util.spec_from_file_location(name, folder / f"{name}.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module

    original = sys.modules.get("make_queries")
    previous = sys.dont_write_bytecode
    state = random.getstate()
    try:
        sys.dont_write_bytecode = True
        sys.modules["make_queries"] = load("make_queries")
        evaluator = load("evaluate")
        evaluator.query_generator = sys.modules["make_queries"]
        return evaluator
    finally:
        random.setstate(state)
        sys.dont_write_bytecode = previous
        if original is None:
            sys.modules.pop("make_queries", None)
        else:
            sys.modules["make_queries"] = original


def input_arguments(parser):
    parser.add_argument("--data", type=Path, required=True, help="Trusted local evaluation bundle")
    parser.add_argument(
        "--evaluator",
        type=Path,
        help="Optional trusted Python directory. Executes evaluate.py and make_queries.py",
    )
    parser.add_argument("--require-cuda", action="store_true")


def check_destination(parser, args, dest):
    for folder in (args.data, args.evaluator):
        if folder is not None and dest.resolve().is_relative_to(folder.resolve()):
            parser.error("Choose a report path outside the reference data and scoring scripts")


def model_tag(version):
    # A locally supplied checkpoint can have an absolute path in its version.
    if "/" in version or "\\" in version:
        return "local-sha256:" + hashlib.sha256(version.encode()).hexdigest()
    return version


def split_for(query, fold):
    """One bucket for all spellings, duplicates and modalities of the same term."""
    digest = hashlib.sha256(fold(query).encode("utf-8")).hexdigest()
    return "heldout" if int(digest, 16) % 100 < 35 else "dev"


def digest(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def group_hash(paths):
    return hashlib.sha256("".join(digest(p) for p in paths).encode()).hexdigest()


def timing(times):
    return dict(
        median_ms=round(float(np.median(times)), 2),
        p95_ms=round(float(np.percentile(times, 95)), 2),
        first_ms=round(times[0], 2),
    )


def evaluate(engine, scorer, items, mode, source_of):
    """Score each original query once with the supplied score and summarize."""
    collection, method, options = METHODS[mode]
    search = getattr(engine, method)
    rows, times = [], []
    by_archive = {src: [] for src in sorted(set(source_of.values()))}
    channels = Counter()
    for q in items:
        value = Path(q["path"]) if method == "search_audio" else q["query"]
        start = perf_counter()
        hits = search(value, scorer.LIMIT, **options)
        times.append(1000 * (perf_counter() - start))
        key = [tuple(k) for k in q["key"]]
        rows.append(scorer.score(hits, key) | {"kind": q["kind"], "source": q["source"]})
        channels.update("+".join(h.get("matched_by", [])) or "unknown" for h in hits)
        # Source of each returned recording may differ from the query's source.
        for source, source_rows in by_archive.items():
            local_hits = [h for h in hits if source_of[h["file"]] == source]
            local_key = [k for k in key if source_of[k[0]] == source]
            source_rows.append(scorer.score(local_hits, local_key))
    if not rows:
        raise ValueError("No queries in selected split")
    result = {
        "collection": collection,
        "method": method,
        "options": options,
        "all": scorer.summarize(rows),
        **timing(times),
        "hit_channels": dict(channels),
        "by_archive_source": {s: scorer.summarize(group) for s, group in by_archive.items()},
    }
    for field in ("kind", "source"):
        for value in sorted({r[field] for r in rows}):
            selected = [i for i, r in enumerate(rows) if r[field] == value]
            result[f"{field}={value}"] = scorer.summarize([rows[i] for i in selected]) | timing(
                [times[i] for i in selected]
            )
    return result


def run(data, evaluator, modes, split, require_cuda=False, wer=False):
    if require_cuda:
        import torch

        if not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but unavailable")
    scorer = load_scorer(evaluator)
    labels = json.loads((data / "labels.json").read_text())
    sources = {name: f["source"] for name, f in labels["archive"].items()}
    paths = [data / f"{name}.json" for name in ("labels", "queries", "voice")]
    if evaluator is not None:
        paths += [evaluator / "evaluate.py", evaluator / "make_queries.py"]
    elif wer:
        raise ValueError("--wer requires a trusted evaluator with transcript_wer")
    paths.append(Path(__file__))
    hashes = {path.name: digest(path) for path in paths}
    sets, counts = {}, {}
    for name in ("queries", "voice"):
        items = json.loads((data / f"{name}.json").read_text())
        if name == "voice":
            for item in items:
                item["path"] = str(data / item["path"])
        flags = [split_for(q["query"], scorer.fold) for q in items]
        counts[name] = dict(Counter(flags))
        hashes[f"{name}_partition"] = hashlib.sha256("|".join(flags).encode()).hexdigest()
        sets[name] = [q for q, flag in zip(items, flags, strict=True) if split in ("all", flag)]
        if name == "voice" and any(METHODS[m][1] == "search_audio" for m in modes):
            hashes["voice_clips"] = group_hash(Path(q["path"]) for q in items)

    with tempfile.TemporaryDirectory(prefix="audiogrep-evaluation-") as tmp:
        snapshot = shutil.copytree(data / "index", Path(tmp) / "index")
        hashes["library.sqlite"] = digest(snapshot / "library.sqlite")
        hashes["frames"] = group_hash(sorted((snapshot / "frames").rglob("*.bin")))
        engine = Engine(data_dir=snapshot)
        files = engine.files()
        if (
            not files
            or any(f["status"] != "ready" for f in files)
            or {Path(f["path"]).name for f in files} != set(sources)
        ):
            raise ValueError("Original media, frozen index, labels or model version do not match")
        report = {
            "split": split,
            "partition": "SHA-256 of UTF-8 evaluator.fold(query), integer mod 100 < 35 is heldout",
            "counts": counts,
            "model": model_tag(engine.model.version),
            "scorer": "external" if evaluator is not None else "midpoint",
            "device": engine.model.device,
            "archive_files": len(files),
            "archive_seconds": round(sum(f["duration"] for f in files), 3),
            "sha256": hashes,
            "limit": scorer.LIMIT,
            "tolerance_s": scorer.TOL,
            "timing": "One call per query in original order, including first call. Scoring excluded.",
            "grouping": "source= uses original query cohorts. by_archive_source scores all queries "
            "after filtering hits and reference segments to the returned recording source.",
            "results": {},
        }
        if wer:
            report["full_archive_wer_percent"] = scorer.transcript_wer(engine, labels)
        for mode in modes:
            result = evaluate(engine, scorer, sets[METHODS[mode][0]], mode, sources)
            report["results"][mode] = result
            print(
                mode,
                result["all"],
                "median_ms",
                result["median_ms"],
                "p95_ms",
                result["p95_ms"],
                flush=True,
            )
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    input_arguments(parser)
    parser.add_argument("--out", type=Path, default=ROOT / "results", help="JSON file or directory")
    parser.add_argument("--split", choices=("dev", "heldout", "all"), default="dev")
    parser.add_argument("--modes", nargs="+", choices=list(METHODS), default=["text", "voice"])
    parser.add_argument(
        "--wer", action="store_true", help="Use external evaluator's transcript_wer"
    )
    args = parser.parse_args()
    args.modes = list(dict.fromkeys(args.modes))
    dest = args.out
    if dest.suffix.lower() != ".json":
        dest = dest / f"realtest-{args.split}-{'-'.join(args.modes)}.json"
    check_destination(parser, args, dest)
    report = run(args.data, args.evaluator, args.modes, args.split, args.require_cuda, args.wer)
    dest.parent.mkdir(exist_ok=True, parents=True)
    dest.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    print("Report", dest)


if __name__ == "__main__":
    main()
