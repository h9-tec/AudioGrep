"""Frozen Cascade gate recall on the 76 FLEURS confirmation probes.

This measures the retention of labeled midpoints, not end-to-end detection.
The archive's early activations are captured once in memory and never persisted.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import dataclass
from itertools import islice

import numpy as np

from audiogrep import direct, media, student
from audiogrep.cascade import Cascade
from audiogrep.cohere import HOP, CohereModel

from .corpus import ROOT

THRESHOLD = 0.36
DATA = ROOT / "data" / "confirmation"
OUT = ROOT / "results" / "release"


@dataclass
class Window:
    file: str
    start: int
    end: int
    last: bool
    vectors: np.ndarray

    def contains(self, midpoint, *, trimmed):
        # The production scan takes each frame from exactly one of the two
        # overlapping windows. Also track retention before this seam crop.
        a = self.start + (direct.LEAD * HOP if trimmed and self.start else 0)
        b = self.start + direct.STOP * HOP if trimmed and not self.last else self.end
        return a <= midpoint < b


class Capture:
    layer = student.SOURCE_LAYER

    def __init__(self):
        self.head = student.load()
        self.rows = []

    def select(self, projected):
        self.rows.extend(projected)
        return []


def archive(model):
    windows = []
    samples = 0
    paths = sorted((DATA / "media").glob("*.wav"))
    capture = Capture()
    for i, path in enumerate(paths, 1):
        with media.decoded(path) as chunks:
            # Match the single first window and default 8-row GPU batches
            # used by direct._encoded, including per-recording padding.
            batch = list(islice(chunks, 1))
            while batch:
                if any(np.max(np.abs(x)) < 1e-5 for _, x, _ in batch):
                    raise ValueError("Silent input would bypass the production encoder")
                capture.rows.clear()
                model.encode_fast([x for _, x, _ in batch], gate=capture)
                for (offset, pcm, last), row in zip(batch, capture.rows, strict=True):
                    windows.append(Window(path.name, offset, offset + len(pcm), last, row))
                    if last:
                        samples += offset + len(pcm)
                batch = list(islice(chunks, 8))
        if i % 10 == 0:
            print(f"Captured {i}/{len(paths)} recordings", flush=True)
    return windows, samples / media.RATE / 3600


def evaluate(model, windows, label):
    path = DATA / "queries" / f"{label['language']}_{label['term']}.wav"
    gate = Cascade(model, media.query_samples(path), threshold=THRESHOLD)
    kept = set(gate.select([w.vectors for w in windows]))
    n = len(gate.query)
    bypass = len(windows) if n > 12 else 0
    tails = sum(len(w.vectors) < 2 * n for w in windows) if not bypass else 0
    if gate.windows != len(windows) or gate.verified != len(kept):
        raise RuntimeError("Gate did not score all windows")
    intervals = []
    for truth in label["truth"]:
        midpoint = round((truth["start"] + truth["end"]) * media.RATE / 2)
        covered = [
            i
            for i, w in enumerate(windows)
            if w.file == truth["file"] and w.contains(midpoint, trimmed=False)
        ]
        (owner,) = [i for i in covered if windows[i].contains(midpoint, trimmed=True)]
        intervals.append(
            dict(
                **truth,
                owner_start=windows[owner].start / media.RATE,
                retained=owner in kept,
                covering_windows=len(covered),
                kept_covering_windows=len(kept.intersection(covered)),
                bypassed=bool(bypass or len(windows[owner].vectors) < 2 * n),
            )
        )
    return dict(
        language=label["language"],
        term=label["term"],
        frames=n,
        windows=len(windows),
        retained=len(kept),
        skipped=len(windows) - len(kept),
        long_probe_bypasses=bypass,
        short_tail_bypasses=tails,
        positives=len(intervals),
        missed=sum(not x["retained"] for x in intervals),
        intervals=intervals,
    )


def summarize(records):
    totals = {
        key: sum(row[key] for row in records)
        for key in (
            "windows",
            "retained",
            "skipped",
            "long_probe_bypasses",
            "short_tail_bypasses",
            "positives",
            "missed",
        )
    }
    intervals = [x for row in records for x in row["intervals"]]
    eligible = totals["windows"] - totals["long_probe_bypasses"] - totals["short_tail_bypasses"]
    return dict(
        **totals,
        queries=len(records),
        long_probes=sum(r["frames"] > 12 for r in records),
        absent_probes=sum(not r["positives"] for r in records),
        eligible_windows=eligible,
        skip_fraction=totals["skipped"] / totals["windows"],
        eligible_skip_fraction=totals["skipped"] / eligible,
        bypassed_positives=sum(x["bypassed"] for x in intervals),
        midpoint_retention=1 - totals["missed"] / len(intervals),
        covering_windows=sum(x["covering_windows"] for x in intervals),
        kept_covering_windows=sum(x["kept_covering_windows"] for x in intervals),
        no_covering_window_kept=sum(not x["kept_covering_windows"] for x in intervals),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--require-cuda", action="store_true")
    args = parser.parse_args()
    model = CohereModel()
    if not model.available or (args.require_cuda and model.device != "cuda"):
        raise RuntimeError("Local model and requested device unavailable")
    raw = (DATA / "labels.json").read_bytes()
    labels = json.loads(raw)
    baseline = json.loads((OUT / "confirmation.json").read_text())
    if (
        len(labels) != 76
        or hashlib.sha256(raw).hexdigest() != baseline["labels_sha256"]
        or model.version != baseline["model"]
        or not (DATA / "media").samefile(ROOT / "data" / "full" / "media")
    ):
        raise ValueError("Expected the unchanged confirmation set, model and archive")
    windows, hours = archive(model)
    if not np.isclose(hours, baseline["duration_h"]):
        raise ValueError("Archive duration mismatch")
    records = [evaluate(model, windows, label) for label in labels]
    summary = summarize(records)
    result = dict(
        profile="confirmation",
        model=model.version,
        device=model.device,
        labels_sha256=baseline["labels_sha256"],
        manually_verified=baseline["manually_verified"],
        weights_sha256=hashlib.sha256(student.WEIGHTS.read_bytes()).hexdigest(),
        duration_h=hours,
        windows_per_probe=len(windows),
        threshold=THRESHOLD,
        criterion="Kept window owning each labeled midpoint after the production overlap crop.",
        summary=summary,
        by_language={
            lang: summarize([r for r in records if r["language"] == lang])
            for lang in sorted({r["language"] for r in records})
        },
        records=records,
    )
    path = OUT / "gate-recall.json"
    path.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n")
    print(path, json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
