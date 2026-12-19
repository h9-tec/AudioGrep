"""Distill a block-8 retrieval head and evaluate cross-speaker acoustic search.

Run from the repository root with OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4:
    python -m benchmarks.distill --train --require-cuda
The training command replaces src/audiogrep/exit8.npz with the linear solution.
Omit --train to evaluate the bundled weights without writing anything. Training
uses the 100 FLEURS PCA files. Calibration is for reporting and model selection.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import soundfile as sf

from audiogrep import acoustic, student
from audiogrep.cohere import HOP, RATE, CohereModel
from audiogrep.direct import LEAD, STOP

from .corpus import LANGS, PCA_COUNT, ROOT
from .metrics import calibrate, metrics

DATA = ROOT / "data"
CAL = DATA / "calibration"
LAYERS = (student.SOURCE_LAYER, student.TARGET_LAYER)


def training_paths():
    """Reject missing training files and overlap with the search benchmark."""
    manifest = json.loads((CAL / "manifest.json").read_text())
    files = []
    for lang in sorted(LANGS):
        part = manifest["languages"][lang]
        excluded = {s["name"] for s in part["archive"]}
        excluded.update(q["source"]["name"] for q in part["queries"])
        paths = sorted((DATA / "calib_pca").glob(f"{lang}_*.wav"))
        if len(paths) != PCA_COUNT or any(p.name[len(lang) + 1 :] in excluded for p in paths):
            raise ValueError("Expected disjoint PCA training files. Prepare calibration first.")
        files.extend(paths)
    return files


def read(path: Path):
    signal, rate = sf.read(path, dtype="float32")
    if rate != RATE or signal.ndim != 1:
        raise ValueError(f"Expected mono 16 kHz PCM in {path}")
    return signal


def extract(model, signal):
    _, states, _ = model.extract(signal, layers=LAYERS, transcribe=False)
    return states[LAYERS[0]], states[LAYERS[1]]


def fit(sequences, targets, *, context=False, ridge=0.5):
    """Ridge regression on normalized teacher coordinates, before INT8 rounding.

    The lower input scale for neighbors penalizes relying on context near
    phrase boundaries. Fold centering and scaling into weights for deployment.
    """
    scales = np.array([0.3, 1, 0.3] if context else [1], np.float32)
    blocks = []
    for x in sequences:
        x = acoustic._normalize(x)
        if context:
            pad = np.pad(x, ((1, 1), (0, 0)), mode="edge")
            x = np.concatenate([s * pad[i : i + len(x)] for i, s in enumerate(scales)], axis=1)
        blocks.append(x)
    design = np.concatenate(blocks)
    mean = design.mean(axis=0)
    design -= mean
    center = targets.mean(axis=0)
    gram = design.T @ design
    gram.flat[:: len(gram) + 1] += ridge
    weight = np.linalg.solve(gram, design.T @ (targets - center))
    bias = center - mean @ weight
    return student.ExitHead(weight.reshape(len(scales), 768, 64) * scales[:, None, None], bias)


def train(model):
    started = perf_counter()
    xs, ys = [], []
    projection = model.projection
    for path in training_paths():
        x, y = extract(model, read(path)[: 30 * RATE])
        xs.append(x)
        projected = (acoustic._normalize(y) - projection.mean) @ projection.components
        ys.append(acoustic._normalize(projected))
    target = np.concatenate(ys)
    print(f"Training only on {len(xs)} PCA files, {len(target)} frames")
    heads = {
        "linear": fit(xs, target),
        "temporal": fit(xs, target, context=True),
    }
    print(f"Extraction and fitting: {perf_counter() - started:.2f}s")
    return heads


def encode(model, heads, samples):
    early, late = extract(model, samples)
    result = {"teacher": model.projection.transform(late)}
    result.update({key: head.transform(early) for key, head in heads.items()})
    blocks = np.pad(samples, (0, len(late) * HOP - len(samples))).reshape(-1, HOP)
    power = np.mean(np.square(blocks), axis=1)
    for vectors in result.values():
        vectors[power < max(1e-9, power.max(initial=0) * 1e-5)] = 0
    return result, early


def evaluate(model, heads):
    """Identical audio, tail handling, quiet masking and DTW for all pairs."""
    archive = {key: {} for key in ("teacher", *heads)}
    sample = None
    seconds = 0
    for path in sorted((CAL / "media").glob("*.wav")):
        signal = read(path)
        seconds += len(signal) / RATE
        parts = {key: [] for key in archive}
        for start in range(0, len(signal), 28 * RATE):
            samples = signal[start : start + 30 * RATE]
            last = start + len(samples) >= len(signal)
            vectors, h = encode(model, heads, samples)
            if sample is None:
                sample = h
            for key in parts:
                parts[key].append(vectors[key][LEAD if start else 0 : None if last else STOP])
            if last:
                break
        for key in archive:
            archive[key][path.name] = np.concatenate(parts[key])
    teacher = np.concatenate(list(archive["teacher"].values()))
    for name, head in heads.items():
        student_frames = np.concatenate(list(archive[name].values()))
        valid = teacher.any(1)
        cosine = np.sum(
            acoustic._normalize(teacher[valid]) * acoustic._normalize(student_frames[valid]), axis=1
        )
        print(f"{name}: mean frame cosine {cosine.mean():.4f}")
        for n in (10, 375):
            x = sample[:n]
            times = []
            for _ in range(50):
                start = perf_counter()
                head.transform(x)
                times.append((perf_counter() - start) * 1000)
            print(f"{name}: {n} frames, head only {np.median(times):.3f} ms median CPU")

    labels = json.loads((CAL / "labels.json").read_text())
    verified = all(s["verified"] for row in labels for s in (row["probe"], *row["truth"]))
    print(f"{len(labels)} queries, {seconds:.2f}s, manually verified={verified}")
    records = []
    for row in labels:
        path = CAL / "queries" / f"{row['language']}_{row['term']}.wav"
        query, _ = encode(model, heads, read(path))
        channels = {}
        for q, vectors in query.items():
            for a, index in archive.items():
                if q != a and "teacher" not in (q, a):
                    continue
                hits = acoustic.search(vectors, index, min_score=0.0)
                channels[f"{q}->{a}"] = [
                    dict(file=f, start=s, end=e, score=v) for f, s, e, v in hits
                ]
        records.append(dict(truth=row["truth"], language=row["language"], hits=channels))

    print("query->archive, mAP@20, recall@20, TP/FP per threshold, calibrated operating point")
    for name in records[0]["hits"]:
        all_hits = metrics(records, name, seconds / 3600)
        best = calibrate(records, name, seconds / 3600)
        point = metrics(records, name, seconds / 3600, 2 if best is None else best)
        extra = []
        for threshold in (0.35, 0.38, 0.40, 0.43, 0.59):
            fixed = metrics(records, name, seconds / 3600, threshold)
            extra.append(f"{threshold}:{fixed['true_positives']}/{fixed['false_positives']}")
        print(
            f"{name}: {all_hits['mean_average_precision']:.4f}, "
            f"{all_hits['recall']:.4f}, "
            + " ".join(extra)
            + f", threshold={best} for {point['true_positives']}/{point['false_positives']}"
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", action="store_true")
    parser.add_argument("--require-cuda", action="store_true")
    args = parser.parse_args()
    model = CohereModel()
    if not model.available or model.layer != 18:
        raise RuntimeError("Requires the local Nano checkpoint and layer-18 PCA")
    if args.require_cuda and model.device != "cuda":
        raise RuntimeError("Expected CUDA for calibration")
    print(model.version, model.device)
    heads = train(model) if args.train else {"student": student.load()}
    evaluate(model, heads)
    if args.train:
        # One frame sufficed for equal candidate recall in calibration.
        head = heads["linear"]
        np.savez_compressed(student.WEIGHTS, weight=head.weight, bias=head.bias)


if __name__ == "__main__":
    main()
