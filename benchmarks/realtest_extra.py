"""Check frozen retrieval on additional words absent from both original manifests.

The original archive and source recordings stay fixed. Temporary probes are
discarded after scoring. Use --data DIR with the schema in benchmarks/README.md.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import shutil
import tempfile
from collections import defaultdict
from pathlib import Path

import soundfile as sf

from audiogrep.engine import Engine

from .corpus import ROOT
from .realtest import check_destination, digest, evaluate, input_arguments, load_scorer, model_tag

SEED = 17431
OUTPUT = ROOT / "results" / "release"


def select(scorer, archive, held, excluded):
    spans = defaultdict(list)
    for name, info in archive.items():
        for segment in info["segments"]:
            for term in set(scorer.tokens(segment["ref"])):
                spans[term].append([name, segment["start"], segment["end"]])
    examples = defaultdict(list)
    for row in held:
        tokens = scorer.tokens(row["ref"])
        for word in tokens:
            if (
                word in excluded
                or not word.isalpha()
                or len(word) < 4
                or tokens.count(word) != 1
                or len(spans[word]) > 10
                or (not spans[word] and len(word) < 5)
            ):
                continue
            examples[word].append(row)
    rng = random.Random(SEED)
    for present in (True, False):
        pool = sorted(w for w in examples if bool(spans[w]) == present)
        rng.shuffle(pool)
        for term in pool:
            yield term, spans[term], rng.choice(examples[term])


def run(data, evaluator, require_cuda, remaining=False, *, out=OUTPUT, positives=150, negatives=39):
    if min(positives, negatives) <= 0:
        raise ValueError("Sample sizes must be positive")
    scorer = load_scorer(evaluator)
    labels = json.loads((data / "labels.json").read_text())
    excluded = {
        scorer.fold(item["query"])
        for name in ("queries", "voice")
        for item in json.loads((data / f"{name}.json").read_text())
    }
    generator = getattr(scorer, "query_generator", scorer)
    excluded.update(map(scorer.fold, generator.STOP))
    archive = labels["archive"]
    sources = {name: row["source"] for name, row in archive.items()}
    with tempfile.TemporaryDirectory(prefix="audiogrep-extra-") as folder:
        root = Path(folder)
        engine = Engine(shutil.copytree(data / "index", root / "snapshot"))
        if require_cuda and engine.model.device != "cuda":
            raise RuntimeError("CUDA required")
        if set(sources) != {f["name"] for f in engine.files() if f["status"] == "ready"}:
            raise ValueError("The frozen archive does not match the media")
        quota = {True: positives, False: negatives}
        selected = []
        checks = []
        prior = []
        absent_left = 0
        for term, key, row in select(scorer, archive, labels["heldout"], excluded):
            present = bool(key)
            if not remaining and not quota[present]:
                continue
            if remaining and not present and not quota[False] and absent_left == 0:
                break
            source = data / row["path"]
            x, sr = sf.read(source, dtype="float32")
            if sr != 16000 or x.ndim != 1 or len(x) > 30 * sr:
                continue
            words, _, _ = engine.model.extract(x, layers=(18,), reference=row["ref"])
            spans = [(a, b) for w, a, b in words if scorer.tokens(w) == [term]]
            if len(spans) != 1:
                continue
            a, b = spans[0]
            a, b = max(0, a - 0.08), min(len(x) / sr, b + 0.08)
            if not 0.35 <= b - a <= 3:
                continue
            path = root / f"probe-{len(selected) + len(prior)}.wav"
            sf.write(path, x[int(a * sr) : int(b * sr)], sr)
            if remaining and quota[present]:
                prior.append((term, key, digest(path)))
                quota[present] -= 1
                if not present and quota[False] == 0:
                    absent_left = round(len(selected) * negatives / positives)
                continue
            checks.append((term, key, digest(path)))
            selected.append(
                dict(
                    query=term,
                    kind="word" if present else "absent",
                    source=sources[key[0][0]] if key else "-",
                    path=str(path),
                    key=key,
                )
            )
            if remaining:
                if not present:
                    absent_left -= 1
            else:
                quota[present] -= 1
                if not any(quota.values()):
                    break
        if any(quota.values()):
            raise ValueError("Not enough additional clips")
        if not selected or len({item["query"] for item in selected} - excluded) != len(selected):
            raise ValueError("Expected a nonempty set of distinct additional query terms")
        if remaining:
            previous = out / "realtest-extra.json"
            if (
                json.loads(previous.read_text())["manifest_sha256"]
                != hashlib.sha256(json.dumps(prior).encode()).hexdigest()
            ):
                raise ValueError("Earlier sample mismatch. Use the same source and device.")
        result = dict(
            seed=SEED,
            manifest_sha256=hashlib.sha256(json.dumps(checks).encode()).hexdigest(),
            device=engine.model.device,
            model=model_tag(engine.model.version),
            scorer="external" if evaluator is not None else "midpoint",
            sample="remaining" if remaining else "extra",
            sample_counts={
                "present": sum(bool(q["key"]) for q in selected),
                "absent": sum(not q["key"] for q in selected),
            },
            limit=scorer.LIMIT,
            tolerance_s=scorer.TOL,
            note="New terms, same archive and held-out source recordings. Reference segments unchanged.",
        )
        print("Frozen extra sample", len(selected), result["manifest_sha256"], flush=True)
        original = os.getenv("AUDIOGREP_QUERY_LANGUAGE")
        try:
            for mode in ("multilingual", "auto"):
                os.environ["AUDIOGREP_QUERY_LANGUAGE"] = mode
                result[mode] = evaluate(engine, scorer, selected, "voice", sources)
                print(mode, result[mode]["all"], result[mode]["median_ms"], flush=True)
        finally:
            if original is None:
                os.environ.pop("AUDIOGREP_QUERY_LANGUAGE", None)
            else:
                os.environ["AUDIOGREP_QUERY_LANGUAGE"] = original
        return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    input_arguments(parser)
    parser.add_argument("--out", type=Path, default=OUTPUT, help="Report directory")
    parser.add_argument("--positives", type=int, default=150, help="Initial positive sample size")
    parser.add_argument("--negatives", type=int, default=39, help="Initial absent sample size")
    parser.add_argument(
        "--remaining",
        action="store_true",
        help="Exclude the first sample and use every remaining eligible positive plus matched proportion of negatives",
    )
    args = parser.parse_args()
    name = "realtest-remaining.json" if args.remaining else "realtest-extra.json"
    path = args.out / name
    check_destination(parser, args, path)
    report = run(
        args.data,
        args.evaluator,
        args.require_cuda,
        args.remaining,
        out=args.out,
        positives=args.positives,
        negatives=args.negatives,
    )
    path.parent.mkdir(exist_ok=True, parents=True)
    path.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
