"""Find evaluation intervals using reference transcripts only, for subsequent human review."""

from __future__ import annotations

import argparse
import json
import math
import re
from pathlib import Path

import soundfile as sf

from audiogrep.cohere import CohereModel
from audiogrep.text import normalize

from .corpus import PROFILES, RATE, ROOT


def locate(term, row, index, aligned, file):
    nth = normalize(row["text"]).split()[:index].count(term)
    intervals = [
        (start, end)
        for word, start, end in aligned
        for part in normalize(word).split()
        if part == term
    ]
    a, b = intervals[nth] if nth < len(intervals) else (None, None)
    offset = row.get("offset", 0)
    return {
        "file": file,
        "start": None if a is None else round(a + offset, 4),
        "end": None if b is None else round(b + offset, 4),
        "verified": False,
    }


def label(folder: Path, model) -> list:
    dest = folder / "labels.json"
    if dest.is_file():
        return json.loads(dest.read_text())
    manifest = json.loads((folder / "manifest.json").read_text())
    labels, cache = [], {}

    def aligned(row, filename):
        key = filename, row["name"]
        if key not in cache:
            x, _ = sf.read(
                folder / filename,
                start=round(row.get("offset", 0) * RATE),
                frames=row["frames"],
                dtype="float32",
            )
            words, _, _ = model.extract(x, layers=(8,), reference=row["text"])
            cache[key] = words
        return cache[key]

    for lang, data in manifest["languages"].items():
        rows = {r["name"]: r for r in data["archive"]}
        for q in data["queries"]:
            term, src = q["term"], q["source"]
            path = "sources/" + lang + "_" + src["name"]
            probe = locate(term, src, 0, aligned(src, path), path)
            truth = []
            for occ in q["occurrences"]:
                row = rows[occ["name"]]
                words = aligned(row, "media/" + row["track"])
                truth.append(locate(term, row, occ["token"], words, row["track"]))
            labels.append({"language": lang, "term": term, "probe": probe, "truth": truth})
            print(lang, term, len(truth), flush=True)
    dest.write_text(json.dumps(labels, indent=2, ensure_ascii=False) + "\n")
    return labels


def validate_labels(folder: Path, labels: list) -> None:
    """Validate editable references before writing any probes or starting a long run."""
    if not labels:
        raise ValueError("labels.json must contain queries")
    durations = {}
    keys = set()
    for q in labels:
        language = q["language"]
        term = q["term"]
        if (
            not re.fullmatch(r"[a-zA-Z0-9_-]{1,32}", language)
            or language == "overall"
            or not term.strip()
            or len(term.encode()) > 180
            or not re.fullmatch(r"[\w .’'-]+", term)
        ):
            raise ValueError(f"Invalid language or term in labels.json for {term!r}")
        if (language, term) in keys:
            raise ValueError(f"Duplicate query in labels.json for {term!r}")
        keys.add((language, term))
        for segment in [q["probe"], *q["truth"]]:
            is_probe = segment is q["probe"]
            root = folder / ("sources" if is_probe else "media")
            path = (folder if is_probe else root) / segment["file"]
            if path.resolve().parent != root.resolve() or path.suffix != ".wav":
                raise ValueError(f"Bad media path in labels.json for {term!r}")
            if path not in durations:
                info = sf.info(path)
                if info.samplerate != RATE or info.channels != 1:
                    raise ValueError(f"Expected mono 16 kHz in {path}")
                durations[path] = info.duration
            a, b = segment["start"], segment["end"]
            if (
                a is None
                or b is None
                or not 0 <= a < b <= durations[path] + 0.001
                or not math.isfinite(b)
                or not isinstance(segment.get("verified"), bool)
            ):
                raise ValueError(f"Check labels.json manually for {term!r}")


def make_probes(folder: Path, labels: list) -> None:
    validate_labels(folder, labels)
    (folder / "queries").mkdir(exist_ok=True)
    for q in labels:
        p = q["probe"]
        start = max(0, p["start"] - 0.04)
        end = max(start + 0.31, p["end"] + 0.04)
        x, sr = sf.read(
            folder / p["file"], start=round(start * RATE), stop=round(end * RATE), dtype="float32"
        )
        if not 0.3 <= len(x) / sr <= 8:
            raise ValueError(f"Check duration in labels.json for {q['term']!r}")
        path = folder / "queries" / f"{q['language']}_{q['term']}.wav"
        sf.write(path, x, sr)
        q["path"] = path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", choices=PROFILES, default="smoke")
    parser.add_argument("--root", type=Path, default=ROOT / "data")
    args = parser.parse_args()
    folder = args.root / args.profile
    make_probes(folder, label(folder, CohereModel()))
