"""Build fixed, speaker-disjoint FLEURS media and query manifests."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import shutil
import tarfile
import tempfile
from collections import defaultdict
from pathlib import Path
from urllib.request import urlopen

import soundfile as sf
from rapidfuzz import fuzz, process

from audiogrep.text import normalize

ROOT = Path(__file__).resolve().parent
REV = "70bb2e84b976b7e960aa89f1c648e09c59f894dd"
BASE = f"https://huggingface.co/datasets/google/fleurs/resolve/{REV}/data/"
LANGS = ("en_us", "ar_eg")
RATE = 16000
# Per-language minimum duration in seconds, positive queries and absent queries.
PROFILES = {"smoke": (65, 3, 1), "calibration": (360, 12, 4), "full": (18000, 30, 8)}
PCA_COUNT = 50


def fetch(raw: Path, relative: str) -> Path:
    path = raw / relative
    sha = json.loads((ROOT / "checksums.json").read_text())[relative]
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        with path.open("rb") as src:
            if hashlib.file_digest(src, "sha256").hexdigest() == sha:
                return path
    part = path.with_suffix(path.suffix + ".part")
    print("Downloading", relative, flush=True)
    with urlopen(BASE + relative, timeout=120) as src, part.open("wb") as out:
        shutil.copyfileobj(src, out, length=1024 * 1024)
    with part.open("rb") as src:
        if hashlib.file_digest(src, "sha256").hexdigest() != sha:
            raise ValueError(f"Failed checksum for {relative}")
    part.replace(path)
    return path


def metadata(path: Path) -> list[dict]:
    with path.open(encoding="utf-8", newline="") as src:
        rows = [
            {"prompt": r[0], "name": r[1], "text": r[2], "frames": int(r[5])}
            for r in csv.reader(src, delimiter="\t", quoting=csv.QUOTE_NONE)
            if re.fullmatch(r"\d+\.wav", r[1])
        ]
    return sorted(rows, key=lambda row: row["name"])


def split_archive(rows: list[dict], profile: str) -> list[dict]:
    """Keep PCA, calibration and test audio files mutually exclusive."""
    allowed = [r for r in rows[PCA_COUNT:] if r["frames"] <= RATE * 29]
    at, calibration_frames = 0, 0
    while at < len(allowed) and calibration_frames < RATE * PROFILES["calibration"][0]:
        calibration_frames += allowed[at]["frames"]
        at += 1
    # Smoke is a prefix of calibration, never of the final test.
    pool = allowed[at:] if profile == "full" else allowed[:at]
    selected, frames = [], 0
    for row in pool:
        selected.append(row)
        frames += row["frames"]
        if frames >= PROFILES[profile][0] * RATE:
            return selected
    raise ValueError(f"Insufficient usable archive audio for {profile}")


def choose_terms(
    archive: list[dict], pool: list[dict], n: int, absent: int, exclude: set[str] | None = None
) -> list[dict]:
    """Choose queries from references alone, without inspecting any hypotheses."""
    index = defaultdict(list)
    for row in archive:
        for i, word in enumerate(normalize(row["text"]).split()):
            index[word].append({"name": row["name"], "token": i})
    examples = {}
    for row in pool:
        if row["frames"] > RATE * 29:
            continue
        words = normalize(row["text"]).split()
        for word in words:
            if len(word) >= 5 and word.isalpha() and words.count(word) == 1:
                examples.setdefault(word, row)
    candidates = set(examples) - (exclude or set())
    present = [w for w in candidates if 1 <= len(index.get(w, [])) <= 8]

    # Favor uncommon long words and non-initial capitalized English names.
    def rank(w):
        name = any(t[:1].isupper() and normalize(t) == w for t in examples[w]["text"].split()[1:])
        return (-int(name), -min(10, len(w)), -len(index[w]), w)

    positives = sorted(present, key=rank)[:n]
    # Absent terms with a close spelling in the archive are hard distractors.
    missing = sorted(candidates - index.keys())
    negatives = []
    for w in positives:
        near = process.extractOne(w, missing, scorer=fuzz.ratio, score_cutoff=50)
        if near is not None and len(negatives) < absent:
            negatives.append(near[0])
            missing.remove(near[0])
    negatives += missing[: absent - len(negatives)]
    if len(positives) < n or len(negatives) < absent:
        raise ValueError(f"Only {len(positives)} positives and {len(negatives)} distractors")
    return [
        {"term": w, "source": examples[w], "occurrences": index.get(w, [])}
        for w in positives + negatives
    ]


def unpack(tar_path: Path, dest: Path, lang: str, names: set[str]):
    """Only copy explicitly named WAV members. Do not extract archive paths."""
    dest.mkdir(parents=True, exist_ok=True)
    pending = set(names)
    with tarfile.open(tar_path, "r|gz") as tar:
        for item in tar:
            name = Path(item.name).name
            if item.isfile() and name in pending:
                target = dest / f"{lang}_{name}"
                with tar.extractfile(item) as source, target.open("wb") as out:
                    shutil.copyfileobj(source, out)
                pending.remove(name)
            if not pending:
                break
    if pending:
        raise ValueError(f"{len(pending)} missing recordings in {tar_path.name}")


def concatenate(dest: Path, lang: str, rows: list[dict], parts: Path) -> None:
    """Create realistic long tracks and record each source offset at sample precision."""
    dest.mkdir(parents=True, exist_ok=True)
    stream = None
    try:
        for i, row in enumerate(rows):
            path = parts / f"{lang}_{row['name']}"
            pcm, sr = sf.read(path, dtype="float32")
            if sr != RATE or pcm.ndim != 1 or abs(len(pcm) - row["frames"]) > 1024:
                raise ValueError(f"Unexpected format or duration in {path}")
            if stream is None or stream.tell() >= RATE * 600:
                if stream:
                    stream.close()
                filename = f"{lang}_{i:04d}.wav"
                stream = sf.SoundFile(dest / filename, "w", RATE, 1, subtype="PCM_16")
            # Some official TSV durations overstate a clip by 1024 samples.
            row.update(track=filename, offset=stream.tell() / RATE, frames=len(pcm))
            stream.write(pcm)
    finally:
        if stream:
            stream.close()


def prepare(root: Path, profile: str) -> dict:
    meta = {
        "source": BASE,
        "license": "CC BY 4.0",
        "profile": profile,
        "archive_split": "train",
        "languages": {},
    }
    split = "test" if profile == "full" else "dev"
    meta["query_split"] = split
    raw, out = root / "raw", root / profile
    for lang in LANGS:
        rows = metadata(fetch(raw, f"{lang}/train.tsv"))
        archive = split_archive(rows, profile)
        exclude = set()
        if profile == "full":
            dev = metadata(fetch(raw, f"{lang}/dev.tsv"))
            for p in ["smoke", "calibration"]:
                exclude.update(
                    q["term"] for q in choose_terms(split_archive(rows, p), dev, *PROFILES[p][1:])
                )
        pool = metadata(fetch(raw, f"{lang}/{split}.tsv"))
        queries = choose_terms(archive, pool, *PROFILES[profile][1:], exclude=exclude)
        train = fetch(raw, f"{lang}/audio/train.tar.gz")
        if profile == "calibration":
            unpack(train, root / "calib_pca", lang, {r["name"] for r in rows[:PCA_COUNT]})
        parts = out / "sources"
        # Avoid keeping the source WAVs in addition to the concatenated tracks.
        out.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=out) as temp:
            unpack(train, Path(temp), lang, {r["name"] for r in archive})
            concatenate(out / "media", lang, archive, Path(temp))
        unpack(
            fetch(raw, f"{lang}/audio/{split}.tar.gz"),
            parts,
            lang,
            {q["source"]["name"] for q in queries},
        )
        secs = sum(r["frames"] for r in archive) / RATE
        meta["languages"][lang] = {"archive": archive, "queries": queries, "seconds": secs}
        print(f"{lang} {secs:.2f}s, {len(queries)} queries", flush=True)
    (out / "manifest.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n")
    return meta


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", choices=PROFILES, default="smoke")
    parser.add_argument("--root", type=Path, default=ROOT / "data")
    args = parser.parse_args()
    prepare(args.root, args.profile)
