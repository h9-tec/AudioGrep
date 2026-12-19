"""Discover local subtitle sidecars and estimate word positions from timed cues."""

from __future__ import annotations

import html
import os
import re
import stat
from functools import lru_cache
from pathlib import Path

from .text import normalize

_MAX_BYTES = 8 * 1024 * 1024
_MAX_WORDS = 250_000
_LANG = re.compile(r"[a-z]{2,3}(?:[-_][a-z0-9]{2,8})*", re.I)
_TIME = r"(?:[0-9]{1,4}:)?[0-5]?[0-9]:[0-5][0-9][.,][0-9]{1,3}"
_TIMING = re.compile(rf"({_TIME})\s*-->\s*({_TIME})(?:\s+.*)?")
_TAG = re.compile(r"<[/!?a-zA-Z0-9][^<>\n]{0,512}>|\{\\[^{}\n]{1,256}\}")
_INVISIBLE = str.maketrans("", "", "\u200b\u200e\u200f\ufeff\u202a\u202b\u202c\u202d\u202e")


@lru_cache(maxsize=8)
def _directory(folder: Path, stamp: tuple[int, int, int]) -> dict[str, list[str]]:
    # Avoid scanning the same directory for every media file. The stat stamp
    # invalidates the name cache on additions, renames and removals.
    names = {}
    with os.scandir(folder) as entries:
        for entry in entries:
            stem, ext = os.path.splitext(entry.name)
            if ext.lower() not in (".srt", ".vtt"):
                continue
            names.setdefault(stem, []).append(entry.name)
            base, _, tail = stem.rpartition(".")
            if base and _LANG.fullmatch(tail):
                names.setdefault(base, []).append(entry.name)
            if tail.lower() in {"forced", "sdh", "cc", "auto"}:
                prefix, _, lang = base.rpartition(".")
                if prefix and _LANG.fullmatch(lang):
                    names.setdefault(prefix, []).append(entry.name)
    return names


def _local(path: Path) -> bool:
    return not path.is_symlink() and path.parent.resolve(strict=True) == Path(
        os.path.abspath(path.parent)
    )


def find(path: Path) -> Path | None:
    """Prefer exact SRT, then exact VTT, then a language-tagged sibling."""
    try:
        if not _local(path):
            return None
        info = path.parent.stat()
        stamp = info.st_ino, info.st_mtime_ns, info.st_ctime_ns
        names = _directory(path.parent, stamp).get(path.stem, [])

        def priority(name):
            stem, ext = os.path.splitext(name)
            return stem != path.stem, ext.lower() != ".srt", name.casefold(), name

        for name in sorted(names, key=priority):
            candidate = path.with_name(name)
            try:
                st = candidate.lstat()
            except OSError:
                continue
            if stat.S_ISREG(st.st_mode) and 0 < st.st_size <= _MAX_BYTES:
                return candidate
    except (OSError, RuntimeError):
        pass
    return None


def _seconds(value: str) -> float:
    parts = value.replace(",", ".").split(":")
    hours = int(parts[0]) if len(parts) == 3 else 0
    return hours * 3600 + int(parts[-2]) * 60 + float(parts[-1])


def _tokens(lines):
    body = " ".join(lines)
    clean = _TAG.sub(lambda m: " " if m[0].lower().startswith("<br") else "", body)
    # Preserve display punctuation and accents, skip standalone dialogue markers.
    decoded = html.unescape(clean).translate(_INVISIBLE)
    return [w for w in decoded.split() if len(w) <= 256 and any(c.isalnum() for c in w)]


def _cues(source: str):
    # An optional identifier or sequence number can precede the timing line.
    source = source.replace("\r\n", "\n").replace("\r", "\n")
    total = 0
    cues = []
    for block in re.split(r"\n[ \t]*\n", source):
        if len(block) > 16_384:
            continue
        lines = block.strip().splitlines()
        if not lines or lines[0].split(maxsplit=1)[0] in {"NOTE", "STYLE", "REGION"}:
            continue
        for i, line in enumerate(lines[:2]):
            m = _TIMING.fullmatch(line.strip())
            if not m:
                continue
            a, b = map(_seconds, m.groups())
            if b <= a:
                break
            words = _tokens(lines[i + 1 :])
            if words:
                total += len(words)
                if total > _MAX_WORDS or len(cues) >= 60_000:
                    return []
                cues.append((a, b, words))
            break
    return sorted(cues, key=lambda cue: cue[0])


def _words(cues):
    result = []
    prev_end = 0
    tail = []
    for a, b, words in cues:
        # Rolling captions often repeat the previous line at the top of a cue.
        # Preserve independent repetitions separated by a pause.
        if tail and a <= prev_end + 0.05:
            head = [normalize(w) for w in words[:32]]
            minimum = 1 if a < prev_end else 2
            for n in range(min(len(tail), len(head)), minimum - 1, -1):
                if tail[-n:] == head[:n]:
                    words = words[n:]
                    if a < prev_end < b:
                        a = prev_end
                    break
        prev_end = b
        if not words:
            continue
        step = (b - a) / len(words)
        for i, word in enumerate(words):
            result.append([word, a + i * step, a + (i + 1) * step])
        tail = (tail + [normalize(word) for word in words[-32:]])[-32:]
    return sorted(result, key=lambda row: row[1])


def read(path: Path) -> list[list]:
    """Read UTF-8 or BOM-marked UTF-16 captions. Unusable sidecars yield no words."""
    try:
        if path.suffix.lower() not in {".srt", ".vtt"} or not _local(path):
            return []
        # O_NOFOLLOW protects against a link substitution after discovery.
        # O_NONBLOCK prevents a substituted pipe from hanging the scanner.
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
        with os.fdopen(fd, "rb") as stream:
            info = os.fstat(fd)
            if not stat.S_ISREG(info.st_mode) or info.st_size > _MAX_BYTES:
                return []
            data = stream.read(_MAX_BYTES + 1)
        if len(data) > _MAX_BYTES:
            return []
        encoding = "utf-16" if data.startswith((b"\xff\xfe", b"\xfe\xff")) else "utf-8-sig"
        source = data.decode(encoding)
        if "\x00" in source:
            return []
        return _words(_cues(source))
    except (OSError, RuntimeError, ValueError):
        return []
