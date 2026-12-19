"""Verify short spoken queries using decoder agreement and local acoustic alignment."""

from __future__ import annotations

import math
import os
from collections import defaultdict
from dataclasses import dataclass
from itertools import islice

import numpy as np

from . import acoustic, text


def arabic_scope(db, ids=None):
    """Use the language of a bounded sample of ready transcripts as a prior."""
    mode = os.getenv("AUDIOGREP_QUERY_LANGUAGE", "auto")
    if mode != "auto":
        return mode == "ar"
    if ids is None:
        sample = db.execute("SELECT substr(body,1,512) FROM phrases WHERE rowid>0 LIMIT 16")
    elif ids:
        keys = list(ids)
        step = max(1, len(keys) // 16)
        choices = keys[::step][:16]
        params = ",".join("?" * len(choices))
        sample = db.execute(
            f"SELECT substr(body,1,512) FROM phrases WHERE rowid IN ({params})", choices
        )
    else:
        return False
    letters = [c for (s,) in sample for c in s if c.isalpha()]
    return bool(letters) and sum("\u0600" <= c <= "\u06ff" for c in letters) >= len(letters) * 0.7


def crops(pcm):
    """Original, two symmetric trims, silence padding and two one-sided trims."""
    r = min(1280, int(len(pcm) * 0.12))
    k = min(640, r)
    return [pcm, pcm[k:-k], pcm[r:-r], np.pad(pcm, (3200, 3200)), pcm[r:], pcm[:-r]]


@dataclass
class Views:
    phrases: list[str]
    vectors: list[np.ndarray]

    def proposals(self):
        """Vote once per crop and language. A fragment carries less evidence."""
        by_text = defaultdict(dict)
        for i, phrase in enumerate(self.phrases):
            normalized = text.normalize(phrase)
            parts = normalized.split()
            if not parts or len(parts) > 5:
                continue
            candidates = {normalized}
            if len(parts) > 1:
                candidates.update(parts)
                candidates.add("".join(parts))
            for candidate in candidates:
                if 3 <= len(candidate) <= 64:
                    key = " ".join(min(text._spellings(t)) for t in candidate.split())
                    by_text[key][i] = candidate == normalized
        return by_text


def similarity(queries, frames, start, end):
    """A match must actually land on the proposed word in this recording."""
    offset = max(0, int(start / acoustic.STEP) - 2)
    block = frames[offset : round(end / acoustic.STEP) + 2]
    if not len(block):
        return 0.0
    reference = acoustic._normalize(block).T
    weights = []
    for q in queries:
        a, b, score = acoustic._dtw(q @ reference)
        mid = (offset + (a + b) / 2) * acoustic.STEP
        weights.append(max(0.0, score) if start - 0.08 <= mid <= end + 0.08 else 0.0)
    return (max(weights) + sum(weights) / len(weights)) / 2


def verify(views, db, rows, archive, load_words, proposals, limit):
    """Bound word expansion, score individual timestamps, and reject weak proposals."""
    # Padded audio is for decoding only. Rank against clean query features.
    vectors = [acoustic._normalize(x) for i, x in enumerate(views.vectors) if i != 3]
    evidence = {}
    for fid, start, end, score in proposals:
        evidence.setdefault(fid, []).append((start, end, score))
    candidates = []
    spellings = views.proposals()
    for term, votes in sorted(spellings.items()):
        count = len({i % len(views.vectors) for i in votes})
        whole = sum(votes.values())
        if count < 2 and not whole:
            continue
        weight = whole + 0.65 * (len(votes) - whole)
        ids = text.candidates(db, term, orthography=True).intersection(rows)
        if not ids:
            continue
        # Prioritize recordings with independent support. Even a common
        # hallucination cannot force a scan of every transcript.
        preferred = [fid for fid in evidence if fid in ids]
        ordered = preferred + sorted(ids.difference(preferred))
        found = []
        for fid in ordered[:32]:
            locations = text.phrase_hits(term, load_words(fid), orthography=True)
            for a, b, _ in islice(locations, 128):
                nearby = max(
                    (s for x, y, s in evidence.get(fid, ()) if min(y, b) > max(x, a)), default=0.0
                )
                found.append((nearby, fid, a, b))
        frequency = len(found)
        if not found or (len(term) < 4 and frequency > 10):
            continue
        spans = []
        for _, fid, a, b in sorted(found, key=lambda h: -h[0])[: max(128, limit)]:
            score = similarity(vectors, archive[fid], a, b)
            spans.append((fid, a, b, score))
        spans.sort(key=lambda h: -h[3])
        peak = spans[0][3]
        if count < 2 and peak < 0.56:
            continue
        # Symmetric trims remove a neighbouring syllable from an imprecise cut.
        centered = sum(is_word for i, is_word in votes.items() if i % len(views.vectors) in (1, 2))
        quality = (
            peak
            + 0.025 * min(weight, 6)
            + 0.01 * min(6, len(term))
            + 0.035 * centered
            - 0.04 * math.log(max(1, frequency / 4))
        )
        if (
            quality < 0.60
            or (" " in term and peak < 0.50)
            or (weight < 4 and peak < 0.50)
            or (not whole and peak < 0.46 and count < 4)
        ):
            continue
        floor = max(0.32, peak - 0.24)
        if count <= 2 or weight < 5 or whole < 2 or peak < 0.5:
            floor = max(floor, peak - 0.06)
        # Require agreement between the uncut and centered views before
        # expanding to acoustically weaker occurrences of the same spelling.
        if not centered or not (0 in votes or len(views.vectors) in votes):
            floor = max(floor, peak - 0.09)
        if any(term.startswith(other) and other != term for other in spellings):
            floor = max(floor, peak - 0.03)
        if quality < 0.66 or frequency > 16 or len(term) <= 3:
            floor = max(floor, peak - 0.02)
        candidates.append((quality, [hit for hit in spans if hit[3] >= floor]))
    if not candidates:
        return []
    candidates.sort(key=lambda candidate: -candidate[0])
    best, hits = candidates[0]
    # Do not amplify ambiguity across the rest of an archive.
    if len(candidates) > 1 and best - candidates[1][0] < 0.045:
        hits = hits[:1]
    return hits[:limit]
