"""Hold out new FLEURS test terms and source prompts for a frozen 10-hour library."""

import argparse
import hashlib
import json
import platform
import shutil
import tempfile
from pathlib import Path

from audiogrep.cohere import CohereModel

from .corpus import LANGS, RATE, ROOT, choose_terms, fetch, metadata, unpack
from .labels import label, make_probes
from .metrics import summarize
from .review import render
from .run import query_runs


def select(archive, pool, excluded, prompts, count=30, absent=8):
    """Avoid both earlier terms and alternate readings of the same query prompts."""
    # Reject truncated sources. One 2.37 s Arabic file carries a 33-word reference.
    pool = [
        row
        for row in pool
        if row["prompt"] not in prompts and len(row["text"].split()) * RATE <= 5 * row["frames"]
    ]
    blocked = set(excluded)
    while True:
        queries = choose_terms(archive, pool, count, absent, exclude=blocked)
        used = set()
        for query in queries:
            prompt = query["source"]["prompt"]
            if prompt in used:
                blocked.add(query["term"])
                break
            used.add(prompt)
        else:
            return queries


def prepare(root):
    folder = root / "confirmation"
    folder.mkdir(exist_ok=True)
    media = folder / "media"
    if not media.exists():
        media.symlink_to((root / "full/media").resolve(), target_is_directory=True)
    if not media.samefile(root / "full/media"):
        raise ValueError("Use the original full/media archive")
    excluded = {"satellite"}
    prompts = {"1548"}
    for profile in ("smoke", "calibration", "full"):
        manifest = json.loads((root / profile / "manifest.json").read_text())
        for group in manifest["languages"].values():
            for q in group["queries"]:
                excluded.add(q["term"])
                prompts.add(q["source"]["prompt"])
    for lang in LANGS:
        group = manifest["languages"][lang]
        pool = metadata(fetch(root / "raw", f"{lang}/test.tsv"))
        chosen = select(group["archive"], pool, excluded, prompts)
        group["queries"] = chosen
        prompts.update(q["source"]["prompt"] for q in chosen)
        excluded.update(q["term"] for q in chosen)
        unpack(
            fetch(root / "raw", f"{lang}/audio/test.tar.gz"),
            folder / "sources",
            lang,
            {q["source"]["name"] for q in chosen},
        )
    manifest["profile"] = "confirmation"
    path = folder / "manifest.json"
    content = json.dumps(manifest, indent=2, ensure_ascii=False) + "\n"
    if path.exists() and path.read_text() != content:
        raise ValueError("Existing confirmation manifest differs. Use a new data directory.")
    path.write_text(content)
    labels = label(folder, CohereModel())
    render(folder)
    make_probes(folder, labels)
    print("Queries", len(labels), "Occurrences", sum(len(q["truth"]) for q in labels))


def score(root, out, require_cuda):
    import torch

    from audiogrep.engine import Engine

    if require_cuda and not torch.cuda.is_available():
        raise RuntimeError("CUDA required by --require-cuda")
    folder = root / "confirmation"
    source = out / "full-index"
    paths = {p.resolve() for p in (root / "full/media").glob("*.wav")}
    labels_path = folder / "labels.json"
    labels = json.loads(labels_path.read_text())
    if not (folder / "media").samefile(root / "full/media") or len(labels) != 76:
        raise ValueError("Prepare the confirmation set first")
    make_probes(folder, labels)
    model = CohereModel()
    # Engine initialization can write SQLite metadata. Score a temporary snapshot.
    with tempfile.TemporaryDirectory() as tmp:
        snapshot = shutil.copytree(source, Path(tmp) / "snapshot")
        engine = Engine(data_dir=snapshot, model=model)
        files = engine.files()
        if (
            not files
            or any(f["status"] != "ready" for f in files)
            or {Path(f["path"]) for f in files} != paths
        ):
            raise ValueError("Frozen index does not match the original 10-hour media and model")
        hours = sum(f["duration"] for f in files) / 3600
        records = query_runs(engine, labels)
    result = {
        "profile": "confirmation",
        "model": model.version,
        "device": torch.cuda.get_device_name() if torch.cuda.is_available() else platform.machine(),
        "labels_sha256": hashlib.sha256(labels_path.read_bytes()).hexdigest(),
        "manually_verified": all(s["verified"] for q in labels for s in [q["probe"], *q["truth"]]),
        "duration_h": hours,
        "metrics": summarize(records, hours),
        "records": records,
    }
    dest = out / "confirmation.json"
    dest.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n")
    print(dest, json.dumps(result["metrics"]["overall"], indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["prepare", "score"])
    parser.add_argument("--root", type=Path, default=ROOT / "data")
    parser.add_argument("--out", type=Path, default=ROOT / "results")
    parser.add_argument("--require-cuda", action="store_true")
    args = parser.parse_args()
    if args.action == "prepare":
        prepare(args.root.resolve())
    else:
        score(args.root.resolve(), args.out.resolve(), args.require_cuda)
