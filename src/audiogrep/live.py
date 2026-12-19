"""Progressive search over a changing library, independent of browser polling."""

from __future__ import annotations

import hashlib
import os
import shutil
import threading
import time
from contextlib import contextmanager
from pathlib import Path

from . import text
from .engine import Cancelled, Reassigned, _fingerprint


class Feed:
    """One import. Keep partial words out of the durable full-text index."""

    def __init__(self, folder_id, cancel):
        self.folder_id = folder_id
        self.cancel = cancel
        self.cv = threading.Condition()
        self.revision = 0
        self.pending = None
        self.priority = None
        self.events = []
        self.partial = {}
        self.coverage = {}
        self.voice_coverage = {}
        self.closed = False
        self.readers = 0
        self.resume_at = 0
        self.scanning = set()
        self.deferred = {}

    def _notify(self):
        self.revision += 1
        self.cv.notify_all()

    def scanned(self, queue):
        with self.cv:
            self.pending = {row[0] for row in queue}
            self._notify()

    def changed(self, fid):
        with self.cv:
            self.events.append(fid)
            self._notify()

    def finished(self, fid):
        with self.cv:
            self.pending.discard(fid)
            if self.priority == fid:
                self.priority = None
            self.partial.pop(fid, None)
            self.coverage.pop(fid, None)
            self.voice_coverage.pop(fid, None)
            self.changed(fid)

    def publish(self, fid, path, words, seconds):
        with self.cv:
            # _merge_words replaces just the tail. A shallow copy isolates readers.
            self.partial[fid] = (path, words.copy())
            self.coverage[fid] = seconds
            self._notify()

    def set_priority(self, fid):
        with self.cv:
            if fid is not None and (self.pending is None or fid not in self.pending):
                raise ValueError("That recording is no longer waiting in this import.")
            self.priority = fid
            self._notify()

    def prioritize(self, pending):
        with self.cv:
            if self.priority is not None:
                item = next((x for x in pending if x[0] == self.priority), None)
                if item:
                    pending.remove(item)
                    pending.appendleft(item)

    def checkpoint(self, fid):
        with self.cv:
            # Prioritize the first spoken results, but never starve a long
            # import. Later batches share the model's inference lock.
            while self.readers and not self.cancel.is_set():
                remaining = self.resume_at - time.monotonic()
                if remaining <= 0:
                    break
                self.cv.wait(min(remaining, 0.25))
            if self.cancel.is_set():
                raise Cancelled()
            if self.priority is not None and self.priority != fid:
                raise Reassigned()

    @contextmanager
    def fast_lane(self):
        with self.cv:
            if not self.readers:
                self.resume_at = time.monotonic() + 1.5
            self.readers += 1
            self._notify()
        try:
            yield
        finally:
            with self.cv:
                self.readers -= 1
                if not self.readers:
                    self.voice_coverage.clear()
                self._notify()

    @contextmanager
    def claim(self, fid, cancelled):
        """Share a completed feature cache among simultaneous spoken searches."""
        with self.cv:
            while fid in self.scanning:
                if cancelled():
                    raise Cancelled()
                self.cv.wait(0.1)
            self.scanning.add(fid)
        try:
            yield
        finally:
            with self.cv:
                self.scanning.discard(fid)
                if directory := self.deferred.pop(fid, None):
                    shutil.rmtree(directory, ignore_errors=True)
                self.cv.notify_all()

    def retire_cache(self, fid, directory):
        with self.cv:
            if fid in self.scanning:
                self.deferred[fid] = directory
            else:
                shutil.rmtree(directory, ignore_errors=True)

    def close(self):
        with self.cv:
            self.closed = True
            self._notify()

    def snapshot(self):
        with self.cv:
            return dict(
                revision=self.revision,
                priority_file_id=self.priority,
                voice_scan=bool(self.readers),
            )

    def decorate(self, files):
        with self.cv:
            for item in files:
                fid = item["id"]
                if fid in self.voice_coverage and item["status"] != "ready":
                    item["searched_seconds"] = min(item["duration"], self.voice_coverage[fid])
                    continue
                if fid in self.coverage and item["status"] != "ready":
                    item["searched_seconds"] = max(item["searched_seconds"], self.coverage[fid])


def _top(hits, limit):
    """Bound each session's memory. Suppress the same match from overlapping sources."""
    best = []
    for h in sorted(hits, key=lambda h: (-h["score"], h["file_id"], h["start"])):
        if any(
            other["file_id"] == h["file_id"]
            and min(other["end"], h["end"]) - max(other["start"], h["start"])
            >= 0.5 * min(other["end"] - other["start"], h["end"] - h["start"])
            for other in best
        ):
            continue
        best.append(h)
        if len(best) >= limit:
            break
    return best


class LiveSearch:
    """Compute on new data, not on each poll. Disconnects eventually release the GPU."""

    def __init__(self, engine, feed, limit, folder_id, file_id):
        self.engine = engine
        self.feed = feed
        self.limit = limit
        self.folder_id = folder_id
        self.file_id = file_id
        self.stop = threading.Event()
        self.lock = threading.Lock()
        self.touched = time.monotonic()
        self.results = []
        self.progress = {}
        self.done = False
        self.error = None

    def snapshot(self):
        with self.lock:
            self.touched = time.monotonic()
            return dict(results=self.results, done=self.done, error=self.error, **self.progress)

    def _progress(self, count, total, current=""):
        with self.lock:
            self.progress = dict(scanned_files=count, total_files=total, current=current)

    def expired(self):
        return self.stop.is_set() or time.monotonic() - self.touched > 90

    def cancelled(self):
        return self.expired() or self.feed.cancel.is_set()

    def start(self, **options):
        self.thread = threading.Thread(target=self._run, kwargs=options, daemon=True)
        self.thread.start()

    def _run(self, **options):
        try:
            if "samples" in options:
                self._spoken(**options)
            else:
                self._typed(**options)
        except Cancelled:
            pass
        except Exception as exc:
            with self.lock:
                self.error = str(exc)[:500] or type(exc).__name__
        finally:
            with self.lock:
                self.done = True

    def _set(self, hits):
        with self.lock:
            self.results = hits

    def _typed(self, query, fuzzy=False, ctc=False):
        feed = self.feed
        q = text.normalize(query)
        saved, cursor, revision = [], 0, -1
        options = dict(
            query=query,
            limit=self.limit,
            fuzzy=fuzzy,
            file_id=self.file_id,
            folder_id=self.folder_id,
            ctc=ctc,
        )
        while not self.expired():
            with feed.cv:
                if feed.revision == revision and not feed.closed:
                    feed.cv.wait(0.5)
                    continue
                changed = set(feed.events[cursor:])
                cursor = len(feed.events)
                initial = revision == -1
                revision = feed.revision
                final = feed.closed or (
                    self.file_id is not None
                    and feed.pending is not None
                    and self.file_id not in feed.pending
                )
                partial = feed.partial.copy()
            if final and feed.cancel.is_set():
                return
            if final:
                self._set(self.engine.search_text(**options))
                return
            if initial or changed:
                updates = self.engine.search_text(**options, changed=None if initial else changed)
                saved = _top(
                    [h for h in saved if h["file_id"] not in changed] + updates, self.limit
                )
            hits = []
            for fid, (path, words) in partial.items():
                if self.file_id is not None and self.file_id != fid:
                    continue
                for start, end, score in text.phrase_hits(q, words, fuzzy=fuzzy, orthography=True):
                    hits.append(
                        dict(
                            file_id=fid,
                            file=path.name,
                            start=start,
                            end=end,
                            score=score,
                            text=text.context(words, start, end),
                            matched_by=["transcript" if score == 1 else "fuzzy"],
                        )
                    )
                    if len(hits) >= self.limit:
                        break
            self._set(_top(saved + hits, self.limit))
            # Coalesce rapid CPU-only events, such as caption reads and silent chunks.
            self.stop.wait(0.05)

    def _spoken(self, samples, min_score, cascade=None):
        from .direct import spoken

        feed, engine = self.feed, self.engine
        with feed.fast_lane():
            with feed.cv:
                while feed.pending is None and not feed.closed and not self.cancelled():
                    feed.cv.wait(0.25)
            if self.cancelled():
                return
            with feed.cv:
                pending = set(feed.pending or ())
            files = [
                item
                for item in engine.files()
                if (self.folder_id is None or item["folder_id"] == self.folder_id)
                and (self.file_id is None or self.file_id == item["id"])
            ]
            ready = [f for f in files if f["status"] == "ready"]
            queued = [f for f in files if f["status"] != "ready" and f["id"] in pending]
            total = len(ready) + len(queued)
            self._progress(0, total)
            scanner = engine.model
            if cascade is None:
                cascade = os.getenv("AUDIOGREP_CASCADE") == "1"
            adaptive = bool(queued) and cascade
            if adaptive:
                from .cascade import Cascade

                scanner = Cascade(engine.model, samples)
            rows = engine._select(self.folder_id, self.file_id, metadata=True) if ready else {}
            if adaptive and not ready:
                phrases, features = None, scanner.features
            else:
                phrases, features = engine.prepare_audio(samples, hybrid=bool(ready), rows=rows)
            # Search all covered files in a single index lookup. Group only
            # the new or unindexed remainder for bounded exact searches.
            covered = engine.retrieval.covered(rows) & {f["id"] for f in ready}
            completed = 0
            if covered:
                hits = engine.match_audio(
                    {fid: rows[fid] for fid in covered},
                    samples,
                    phrases,
                    features,
                    self.limit,
                    min_score,
                    index_only=True,
                )
                if hits is not None:
                    self._set(hits)
                    completed = len(covered)
                    self._progress(completed, total)
                    ready = [f for f in ready if f["id"] not in covered]
            ids, duration = set(), 0
            for i, item in enumerate(ready):
                if self.cancelled():
                    return
                ids.add(item["id"])
                duration += item["duration"]
                if i + 1 == len(ready) or duration >= 36000 or len(ids) >= 256:
                    hits = engine.match_audio(
                        {fid: rows[fid] for fid in ids if fid in rows},
                        samples,
                        phrases,
                        features,
                        self.limit,
                        min_score,
                    )
                    self._set(_top(self.results + hits, self.limit))
                    self._progress(completed + i + 1, total)
                    ids, duration = set(), 0
            if feed.priority:
                queued.sort(key=lambda f: f["id"] != feed.priority)
            errors = 0
            for i, item in enumerate(queued):
                if self.cancelled():
                    return
                fid, path = item["id"], Path(item["path"])
                self._progress(completed + len(ready) + i, total, path.name)
                try:
                    with feed.claim(fid, self.cancelled):
                        if not item["duration"]:
                            engine.media_info(fid, path)
                        row = engine.get_file(fid)
                        if row["status"] == "ready":
                            # The background writer finished this recording while
                            # we searched earlier files or waited for another reader.
                            saved = engine.match_audio(
                                {fid: row}, samples, phrases, features, self.limit, min_score
                            )
                            self._set(_top(self.results + saved, self.limit))
                            continue
                        key = hashlib.sha256(
                            f"{engine.version}/{row['fingerprint']}".encode()
                        ).hexdigest()[:20]
                        cache = engine.data / "fast" / str(fid) / (key + ".i8")
                        cache.parent.mkdir(parents=True, exist_ok=True)
                        for seconds, hits in spoken(
                            scanner,
                            path,
                            features,
                            min_score,
                            self.cancelled,
                            cache=None if adaptive else cache,
                        ):
                            if self.cancelled():
                                return
                            with feed.cv:
                                feed.voice_coverage[fid] = max(
                                    seconds, feed.voice_coverage.get(fid, 0)
                                )
                                feed._notify()
                            if hits:
                                found = [
                                    dict(
                                        file_id=fid,
                                        file=path.name,
                                        start=s,
                                        end=min(e, row["duration"]),
                                        text="",
                                        score=round(float(score), 5),
                                        matched_by=["acoustic"],
                                    )
                                    for s, e, score in hits
                                    if s < row["duration"]
                                ]
                                self._set(_top(self.results + found, self.limit))
                        if _fingerprint(path) != row["fingerprint"]:
                            self._set([h for h in self.results if h["file_id"] != fid])
                            errors += 1
                except (OSError, ValueError, KeyError):
                    errors += 1
            self._progress(total - errors, total)
            if errors:
                raise ValueError(
                    f"Could not scan {errors} recordings. Refresh the folder to retry."
                )
