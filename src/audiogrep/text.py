"""Phrase retrieval. Search normalized tokens, keep originals for display."""

from __future__ import annotations

import re
import unicodedata
from collections import defaultdict
from functools import lru_cache
from itertools import product

from rapidfuzz import fuzz, process

_FOLD = str.maketrans("أإآٱ٠١٢٣٤٥٦٧٨٩۰۱۲۳۴۵۶۷۸۹", "اااا01234567890123456789", "ـ")
_MARKS = re.compile("[\u0610-\u061a\u064b-\u065f\u0670\u06d6-\u06ed]")
_WORDS = re.compile(r"[^\W_]+")
_ARABIC = re.compile(r"[ء-غف-ي]{4,}")
_ENDING = {"ي": "ى", "ى": "ي", "ة": "ه", "ه": "ة"}
# Short names, prepositions and some common possessives are distinct words.
# Keep the distinction when a conjunction or preposition is attached too.
_AMBIGUOUS = re.compile(
    r"[وف]?[بكل]?(?:(?:عل|ال|من|لد|هد|ذكر|يسر)[يى]|(?:كتاب|وجه|عمل|ملك|حكم)[ةه])"
)


@lru_cache(maxsize=32_768)
def normalize(text: str) -> str:
    clean = unicodedata.normalize("NFKC", text).casefold().translate(_FOLD)
    return " ".join(_WORDS.findall(_MARKS.sub("", clean)))


def normalized_file(words):
    return " ".join(term for w, _, _ in words if (term := normalize(w)))


@lru_cache(maxsize=32_768)
def _spellings(term: str) -> tuple[str, ...]:
    """Allow a single Arabic word-final variant, never a medial substitution."""
    last = term[-1:]
    if last not in _ENDING or not _ARABIC.fullmatch(term) or _AMBIGUOUS.fullmatch(term):
        return (term,)
    return (term, term[:-1] + _ENDING[last])


def _orthographic_phrase(query):
    forms = [_spellings(term) for term in query.split()]
    changes = sum(len(group) > 1 for group in forms)
    if not changes:
        return f'"{query}"'
    if changes <= 3:
        # The usual case. Keep FTS position filtering on whole phrases.
        return " OR ".join(f'"{" ".join(parts)}"' for parts in product(*forms))
    # Bound the FTS expression for long queries. phrase_hits verifies order.
    return " AND ".join("(" + " OR ".join(f'"{term}"' for term in group) + ")" for group in forms)


def candidates(db, query, *, fuzzy=False, orthography=False):
    """Use a rare anchor to prune files. Check all positions against the phrase later."""
    if not fuzzy:
        statement = _orthographic_phrase(query) if orthography else f'"{query}"'
        return {
            r[0]
            for r in db.execute("SELECT rowid FROM phrases WHERE phrases MATCH ?", (statement,))
        }
    tokens = query.split()
    vocabulary = dict(db.execute("SELECT term,doc FROM vocab"))
    anchor = min(tokens, key=lambda w: (vocabulary.get(w, 0), -len(w)))
    variants = set(_spellings(anchor)) if orthography else {anchor}
    if len(anchor) >= 4:
        variants.update(
            term
            for term, _, _ in process.extract(
                anchor, vocabulary.keys(), scorer=fuzz.ratio, score_cutoff=78, limit=40
            )
        )
    # A multiword query may have a word break or an error in the anchor itself.
    if len(tokens) > 1:
        variants.add(
            min(
                (w for w in tokens if w != anchor),
                key=lambda w: vocabulary.get(w, 0),
                default=anchor,
            )
        )
        if len(tokens) == 2:
            variants.add("".join(tokens))
    # Inputs have already been reduced to alphanumeric tokens.
    statement = " OR ".join(f'"{v}"' for v in sorted(variants))
    return {
        r[0] for r in db.execute("SELECT rowid FROM phrases WHERE phrases MATCH ?", (statement,))
    }


def phrase_hits(query, words, *, fuzzy=False, orthography=False):
    """Emit best overlapping windows once. Repeated nearby mentions stay separate."""
    target = query.split()
    aliases = {}
    if orthography:
        # Only normalize endings mentioned in this query. The stored vocabulary,
        # source words, and the separate voice verification path stay untouched.
        for term in target:
            forms = _spellings(term)
            if len(forms) > 1:
                aliases[max(forms)] = min(forms)
        if aliases:
            target = [aliases.get(t, t) for t in target]
            query = " ".join(target)
    tokens, positions = [], []
    for i, (word, _, _) in enumerate(words):
        for part in normalize(word).split():
            tokens.append(aliases.get(part, part) if aliases else part)
            positions.append(i)
    n = len(target)
    for i, token in enumerate(tokens):
        if not fuzzy:
            if token == target[0] and tokens[i : i + n] == target:
                start, end = words[positions[i]][1], words[positions[i + n - 1]][2]
                if end - start <= max(4, n * 2.5):
                    yield start, end, 1.0
            continue
        if (
            token != target[0]
            and fuzz.ratio(token, target[0]) < 76
            and not (n > 1 and token == target[0] + target[1])
        ):
            continue
        best = (0, 0)
        for width in (n, n + 1, n - 1):
            if width < 1 or i + width > len(tokens):
                continue
            a, b = positions[i], positions[i + width - 1]
            if words[b][2] - words[a][1] > max(4, n * 2.5):
                continue
            phrase = " ".join(tokens[i : i + width])
            score = fuzz.ratio(phrase, query) / 100
            if score > best[0]:
                best = score, b
            if score == 1:
                break
        score, b = best
        if score >= (1.0 if len(query) < 4 else 0.78 if n == 1 else 0.84):
            yield words[positions[i]][1], words[b][2], score


def context(words, start, end):
    return " ".join(w for w, s, e in words if e >= start - 2.2 and s <= end + 2.2)


def fuse(channels, limit):
    """Weighted reciprocal-rank fusion with per-signal temporal suppression."""
    groups = defaultdict(list)
    for name, hits in channels.items():
        rank = 0
        for fid, start, end, score in sorted(hits, key=lambda h: (-h[3], h[0], h[1])):
            if start >= end:
                continue
            same = next(
                (
                    g
                    for g in reversed(groups[fid])
                    if (
                        min(end, g["end"]) - max(start, g["start"])
                        >= 0.5 * min(end - start, g["end"] - g["start"])
                    )
                ),
                None,
            )
            if same is None:
                same = dict(
                    file_id=fid,
                    start=float(start),
                    end=float(end),
                    score=0.0,
                    matched_by=[],
                    rank=0.0,
                )
                groups[fid].append(same)
            if name in same["matched_by"]:
                continue
            # A word timestamp can include the pause after a sentence. Keep
            # precise transcript edges for normal agreement, but use an
            # independent spoken match when the word exceeds the DTW slope.
            if (
                name == "acoustic"
                and "transcript" in same["matched_by"]
                and score >= 0.59
                and same["end"] - same["start"] > 2 * (end - start)
            ):
                same.update(start=float(start), end=float(end))
            rank += 1
            same["matched_by"].append(name)
            same["score"] = max(same["score"], round(float(score), 5))
            same["rank"] += {"ctc": 0.6, "fuzzy": 0.3}.get(name, 1) / (60 + rank)
    ranked = sorted((h for group in groups.values() for h in group), key=lambda h: -h["rank"])
    for h in ranked[:limit]:
        h.pop("rank")
        yield h
