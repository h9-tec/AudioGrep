"""Compare intermediate representations and dense vs packed CTC on calibration only."""

import argparse
import json
from pathlib import Path

import numpy as np
import soundfile as sf

from audiogrep import acoustic, ctc
from audiogrep.cohere import CohereModel

from .corpus import LANGS, PCA_COUNT, RATE, ROOT
from .labels import label, make_probes
from .metrics import calibrate, summarize

LAYERS = (4, 8, 12, 18, 23)


def fit(model, directory, out):
    features = {layer: [] for layer in LAYERS}
    # Reproduce the lexicographic file order used to fit the packaged projection.
    for lang in sorted(LANGS):
        paths = sorted(directory.glob(f"{lang}_*.wav"))
        if len(paths) != PCA_COUNT:
            raise ValueError("Prepare the calibration profile first")
        for p in paths:
            pcm, _ = sf.read(p, dtype="float32")
            _, hidden, _ = model.extract(pcm[: RATE * 30], layers=LAYERS, transcribe=False)
            for layer in LAYERS:
                features[layer].append(hidden[layer])
    for layer in LAYERS:
        projection = acoustic.Projection.fit(np.concatenate(features[layer]))
        projection.save(out / f"nano-layer{layer}.npz")


def calibration_archive(folder, model, projections):
    """Work on a small, fixed corpus to bound dense CTC RAM to ~0.6GB."""
    by_layer = {layer: {} for layer in LAYERS}
    dense, compact = {}, {}
    seconds = 0
    for path in sorted((folder / "media").glob("*.wav")):
        pcm, sr = sf.read(path, dtype="float32")
        seconds += len(pcm) / sr
        layers = {layer: [] for layer in LAYERS}
        parts = []
        # Match the application's 30s window and 28s stride, cropping overlap
        # at 1.04s (nearest frame) in the interior.
        for start in range(0, len(pcm), 28 * sr):
            chunk = pcm[start : start + 30 * sr]
            last = start + len(chunk) >= len(pcm)
            _, hidden, logits = model.extract(chunk, layers=LAYERS, transcribe=False)
            use = slice(13 if start else 0, None if last else 363)
            for layer in LAYERS:
                layers[layer].append(projections[layer].transform(hidden[layer][use]))
            parts.append(logits[use])
            if last:
                break
        dense[path.name] = np.concatenate(parts)
        compact[path.name] = ctc.compress(dense[path.name])
        for layer in LAYERS:
            by_layer[layer][path.name] = np.concatenate(layers[layer])
    return by_layer, dense, compact, seconds / 3600


def hits(items):
    return [
        {"file": file, "start": float(a), "end": float(b), "score": float(score)}
        for file, a, b, score in items
    ]


def run(root, out, projections_dir):
    folder = root / "calibration"
    model = CohereModel()
    out.mkdir(parents=True, exist_ok=True)
    if not projections_dir:
        fit(model, root / "calib_pca", out)
        projections_dir = out
    project = {i: acoustic.Projection.load(projections_dir / f"nano-layer{i}.npz") for i in LAYERS}
    labels = label(folder, model)
    make_probes(folder, labels)
    archive, dense, compact, hours = calibration_archive(folder, model, project)
    records = []
    for q in labels:
        pcm, _ = sf.read(q["path"], dtype="float32")
        _, features, _ = model.extract(pcm, layers=LAYERS, transcribe=False)
        channels = {}
        for i in LAYERS:
            query = project[i].transform(features[i])
            channels[f"layer{i}"] = hits(acoustic.search(query, archive[i], min_score=0.0))
        tokens = model.tokens(q["term"])
        channels["ctc_dense"] = hits(ctc.search_dense(tokens, dense, min_score=0.0))
        channels["ctc_top8"] = hits(ctc.search(tokens, compact, min_score=0.0))
        records.append({k: q[k] for k in ("term", "truth", "language")} | {"hits": channels})
        print(q["term"], flush=True)
    thresholds = {m: calibrate(records, m, hours) for m in records[0]["hits"]}
    score = summarize(
        records, hours, {m: t if t is not None else 2.0 for m, t in thresholds.items()}
    )
    report = {
        "profile": "calibration",
        "model": model.version,
        "duration_h": hours,
        "unverified_alignment": any(
            not s["verified"] for q in labels for s in [q["probe"], *q["truth"]]
        ),
        "thresholds": thresholds,
        "calibrated": score,
        "top20": summarize(records, hours),
        "records": records,
    }
    (out / "sweep.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps({"thresholds": thresholds, "metrics": score["overall"]}, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT / "data")
    parser.add_argument("--out", type=Path, default=ROOT / "results")
    parser.add_argument(
        "--projections", type=Path, help="Reuse the five PCA files from a previous run"
    )
    args = parser.parse_args()
    run(args.root, args.out, args.projections)
