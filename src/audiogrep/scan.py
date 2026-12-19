"""Single-use, streaming CLI search. No library, checkpoints or saved features."""

import itertools
import os
import sys
from pathlib import Path

import numpy as np

from . import captions, media, text
from .engine import _merge_words


def _media(root):
    if root.is_file():
        yield root
        return
    if not root.is_dir():
        raise ValueError("Choose an existing recording or directory.")
    for parent, dirs, names in os.walk(root):
        dirs[:] = sorted(d for d in dirs if not d.startswith("."))
        for name in sorted(names):
            path = Path(parent) / name
            if (
                not name.startswith(".")
                and path.suffix.lower() in media.EXTENSIONS
                and not path.is_symlink()
                and path.is_file()
            ):
                yield path


def _hit(path, s, e, score, method, context=""):
    return dict(
        file=str(path),
        start=round(s, 4),
        end=round(e, 4),
        score=round(float(score), 5),
        matched_by=[method],
        text=context,
    )


def _transcripts(model, path, q):
    size = 1
    if model.device == "cuda":
        size = max(1, min(16, int(os.getenv("AUDIOGREP_BATCH", "8"))))
    words = []
    batch_size = 1
    flushed_until = 0.0
    with media.decoded(path) as chunks:
        while batch := list(itertools.islice(chunks, batch_size)):
            batch_size = size
            active = [x for _, x, _ in batch if np.max(np.abs(x)) >= 1e-5]
            segments = iter(model.transcribe_batch(active)) if active else iter(())
            for offset, x, last in batch:
                segment = next(segments) if np.max(np.abs(x)) >= 1e-5 else []
                _merge_words(words, segment, offset / media.RATE)
            # The final overlap may change when the next batch arrives.
            safe = float("inf") if last else (offset + media.STEP) / media.RATE
            for s, e, score in text.phrase_hits(q, words, orthography=True):
                if flushed_until < e <= safe:
                    yield _hit(path, s, e, score, "transcript", text.context(words, s, e))
            flushed_until = safe
            words = words[-max(40, len(q.split()) + 10) :]


def scan_media(path, query=None, audio=None, captions_only=False, cascade=False):
    """Use matching sidecars as the text source, fall back to speech when absent."""
    from .cohere import CohereModel

    model = CohereModel()
    if audio:
        from .direct import spoken

        pcm = media.query_samples(audio)
        if cascade:
            from .cascade import Cascade

            model = Cascade(model, pcm)
            features = model.features
        else:
            features = model.encode_fast([pcm])[0]
    else:
        q = text.normalize(query or "")
        if not q or len(q) > 256:
            raise ValueError("Enter a phrase with 1–256 characters.")
    for source in _media(path.expanduser().resolve()):
        try:
            if audio:
                previous = []
                for seconds, hits in spoken(model, source, features, 0.59, lambda: False):
                    for s, e, score in hits:
                        if not any(
                            min(b, e) - max(a, s) >= 0.5 * min(b - a, e - s) for a, b in previous
                        ):
                            yield _hit(source, s, e, score, "acoustic")
                            previous.append((s, e))
                    previous = [(a, b) for a, b in previous if b > seconds - 20]
                continue
            sidecar = captions.find(source)
            words = captions.read(sidecar) if sidecar else []
            if words:
                for s, e, score in text.phrase_hits(q, words, orthography=True):
                    yield _hit(source, s, e, score, "captions", text.context(words, s, e))
            elif not captions_only:
                yield from _transcripts(model, source, q)
        except (ValueError, OSError) as exc:
            print(f"Skipped {source}: {exc}", file=sys.stderr)
