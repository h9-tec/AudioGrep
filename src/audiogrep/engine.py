"""Persistent, incremental local library. Original media are never modified."""

from __future__ import annotations

import hashlib
import json
import math
import os
import shutil
import sqlite3
import threading
import zlib
from collections import deque
from collections.abc import Callable
from contextlib import contextmanager
from pathlib import Path

import numpy as np

from . import captions, consensus, media, text
from .retrieval import Retrieval, Windows

FORMAT = 1
FRAME = np.dtype([("embedding", "i1", (64,)), ("ids", "<u2", (8,)), ("cost", "u1", (9,))])
SCHEMA = """
CREATE TABLE IF NOT EXISTS folders(id INTEGER PRIMARY KEY AUTOINCREMENT,path TEXT NOT NULL UNIQUE);
CREATE TABLE IF NOT EXISTS files(
 id INTEGER PRIMARY KEY AUTOINCREMENT,
 folder_id INTEGER NOT NULL REFERENCES folders ON DELETE CASCADE,
 path TEXT NOT NULL UNIQUE, fingerprint TEXT NOT NULL,
 version TEXT NOT NULL, duration REAL DEFAULT 0, video INTEGER DEFAULT 0,
 status TEXT NOT NULL, error TEXT, words BLOB, storage TEXT
);
CREATE VIRTUAL TABLE IF NOT EXISTS phrases USING fts5(body);
CREATE VIRTUAL TABLE IF NOT EXISTS vocab USING fts5vocab(phrases,'row');
CREATE TABLE IF NOT EXISTS subtitles(
 file_id INTEGER PRIMARY KEY REFERENCES files ON DELETE CASCADE,
 path TEXT NOT NULL, fingerprint TEXT NOT NULL, words BLOB NOT NULL
);
CREATE TRIGGER IF NOT EXISTS remove_subtitles AFTER DELETE ON subtitles BEGIN
 DELETE FROM phrases WHERE rowid=-old.file_id;
END;
CREATE TRIGGER IF NOT EXISTS remove_text AFTER DELETE ON files BEGIN
 DELETE FROM phrases WHERE rowid=old.id;
END;
"""


def default_data_dir():
    return Path(os.environ.get("AUDIOGREP_HOME", Path.home() / ".local/share/audiogrep-studio"))


def examples_dir():
    installed = Path(__file__).with_name("examples")
    return installed if installed.is_dir() else Path(__file__).resolve().parents[2] / "examples"


def _fingerprint(path):
    info = path.stat()
    return f"{info.st_size}:{info.st_mtime_ns}"


def _words(row):
    return json.loads(zlib.decompress(row["words"])) if row["words"] else []


def _pack(words):
    return zlib.compress(json.dumps(words, ensure_ascii=False).encode())


def _merge_words(words, segment, seconds):
    """Favor the half with more context, keeping words omitted on the other side."""
    current = [[w, round(seconds + s, 4), round(seconds + e, 4)] for w, s, e in segment]
    if not seconds:
        words.extend(current)
        return
    previous = []
    while words and words[-1][2] > seconds:
        previous.append(words.pop())
    edge = seconds + media.OVERLAP / media.RATE
    midpoint = seconds + 1.04
    overlap = [(item, False) for item in previous] + [
        (item, True) for item in current if item[1] < edge
    ]

    # The midpoint belongs to exactly one half. Drop competing words that
    # cover most of the same speech rather than dropping the entire overlap.
    def priority(pair):
        (_, start, end), new = pair
        return (new != ((start + end) / 2 > midpoint), start)

    selected = []
    for item, _ in sorted(overlap, key=priority):
        _, s, e = item
        if not any(min(b, e) - max(a, s) >= 0.5 * min(e - s, b - a) for _, a, b in selected):
            selected.append(item)
    words.extend(sorted(selected, key=lambda item: item[1]))
    words.extend(item for item in current if item[1] >= edge)


class Cancelled(Exception):
    pass


class Reassigned(Exception):
    """The user chose a different recording. Resume this one from checkpoints later."""


class Engine:
    def __init__(self, data_dir: Path | str | None = None, model=None):
        if model is None:
            from .cohere import CohereModel

            model = CohereModel()
        self.model = model
        self.data = Path(data_dir or default_data_dir()).expanduser().resolve()
        self.data.mkdir(mode=0o700, parents=True, exist_ok=True)
        self._writing = threading.Lock()
        self.version = f"{FORMAT}:{model.version}"
        self.retrieval = Retrieval(self.data, FRAME)
        with self.db() as db:
            version = db.execute("PRAGMA user_version").fetchone()[0]
            if version not in (0, FORMAT):
                raise RuntimeError("Incompatible library format. Choose a new AUDIOGREP_HOME.")
            db.execute("PRAGMA journal_mode=WAL")
            db.executescript(SCHEMA)
            db.execute(f"PRAGMA user_version={FORMAT}")

    @contextmanager
    def db(self):
        conn = sqlite3.connect(self.data / "library.sqlite", timeout=20)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys=ON")
        try:
            with conn:
                yield conn
        finally:
            conn.close()

    def folders(self):
        with self.db() as db:
            return [dict(row) for row in db.execute("SELECT * FROM folders ORDER BY path")]

    def files(self):
        with self.db() as db:
            rows = db.execute(
                """SELECT id,path,folder_id,duration,video,status,error,version,fingerprint,
                   EXISTS(SELECT 1 FROM subtitles WHERE file_id=files.id) captions
                   FROM files ORDER BY path"""
            )
            result = []
            for row in rows:
                item = dict(row)
                path = Path(item["path"])
                item.update(name=path.name, video=bool(item["video"]))
                item["captions"] = bool(item["captions"])
                fp, version = item.pop("fingerprint"), item.pop("version")
                if item["status"] == "ready":
                    try:
                        if version != self.version or _fingerprint(path) != fp:
                            item.update(
                                status="pending",
                                error="Changed recording or model. Rescan this folder.",
                            )
                    except OSError:
                        item.update(
                            status="missing", error="File unavailable. Reconnect or rescan."
                        )
                item["searched_seconds"] = (
                    item["duration"] if item["status"] == "ready" or item["captions"] else 0.0
                )
                result.append(item)
            return result

    def get_file(self, fid):
        with self.db() as db:
            row = db.execute(
                """SELECT files.*,folders.path root FROM files JOIN folders ON
             files.folder_id=folders.id WHERE files.id=?""",
                (fid,),
            ).fetchone()
        if row is None:
            raise KeyError("Unknown recording.")
        path = Path(row["path"])
        if not path.is_file() or path.resolve() != path or not path.is_relative_to(row["root"]):
            raise KeyError("Recording is no longer available in this folder.")
        if (
            row["status"] not in {"ready", "pending", "indexing", "error"}
            or row["duration"] <= 0
            or _fingerprint(path) != row["fingerprint"]
            or row["version"] != self.version
        ):
            raise ValueError("Recording not ready. Rescan the folder.")
        return row

    def remove(self, folder_id):
        with self._writer(), self.db() as db:
            ids = [r[0] for r in db.execute("SELECT id FROM files WHERE folder_id=?", (folder_id,))]
            if not db.execute("DELETE FROM folders WHERE id=?", (folder_id,)).rowcount:
                raise KeyError("Unknown folder.")
            db.commit()
            self.retrieval.clear()
            for fid in ids:
                self._purge(fid)

    def _purge(self, fid):
        # Only generated subdirectories inside the managed data directory.
        for folder in ("frames", "partial", "preview", "fast"):
            target = self.data / folder / str(int(fid))
            if target.exists():
                shutil.rmtree(target)

    @contextmanager
    def _writer(self):
        import fcntl

        with self._writing, open(self.data / "writer.lock", "ab") as f:
            try:
                fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as exc:
                raise ValueError("Another process is already changing this library.") from exc
            yield

    def validate_root(self, folder):
        path = Path(folder).expanduser().resolve()
        if not path.is_dir() or path.is_relative_to(self.data):
            raise ValueError("Choose an existing media folder outside the index directory.")
        for row in self.folders():
            other = Path(row["path"])
            if path != other and (other.is_relative_to(path) or path.is_relative_to(other)):
                raise ValueError("This library already contains an overlapping folder.")
        return path

    def register(self, root):
        with self.db() as db:
            db.execute("INSERT OR IGNORE INTO folders(path) VALUES(?)", (str(root),))
            return db.execute("SELECT id FROM folders WHERE path=?", (str(root),)).fetchone()[0]

    def _scan(self, root, cancel=None):
        paths = []
        for parent, dirs, names in os.walk(root, followlinks=False):
            if cancel and cancel.is_set():
                raise Cancelled()
            dirs[:] = sorted(
                d for d in dirs if not d.startswith(".") and Path(parent, d) != self.data
            )
            for name in sorted(names):
                p = Path(parent, name)
                if (
                    not name.startswith(".")
                    and p.suffix.lower() in media.EXTENSIONS
                    and not p.is_symlink()
                    and p.is_file()
                ):
                    paths.append(p)
        folder_id = self.register(root)
        with self.db() as db:
            old = {
                Path(r["path"]): r
                for r in db.execute(
                    "SELECT id,path,fingerprint,version,status,storage FROM files WHERE folder_id=?",
                    (folder_id,),
                )
            }
            queue, sidecars = [], []
            previous = {
                r["file_id"]: r
                for r in db.execute(
                    """SELECT file_id,subtitles.path,subtitles.fingerprint FROM subtitles
                   JOIN files ON files.id=file_id WHERE folder_id=?""",
                    (folder_id,),
                )
            }
            for p in paths:
                if cancel and cancel.is_set():
                    raise Cancelled()
                row = old.pop(p, None)
                fp = _fingerprint(p)
                changed = not row or row["fingerprint"] != fp or row["version"] != self.version
                ready = (
                    not changed
                    and row["status"] == "ready"
                    and row["storage"]
                    and (self.data / row["storage"]).is_file()
                    and (self.data / row["storage"]).stat().st_size > 0
                    and (self.data / row["storage"]).stat().st_size % FRAME.itemsize == 0
                )
                if ready:
                    fid = row["id"]
                elif row:
                    fid = row["id"]
                    db.execute("DELETE FROM phrases WHERE rowid=?", (fid,))
                    db.execute(
                        "UPDATE files SET fingerprint=?,version=?,status='pending',error=NULL,words=NULL,storage=NULL WHERE id=?",
                        (fp, self.version, fid),
                    )
                    if changed:
                        self._purge(fid)
                        db.execute("UPDATE files SET duration=0,video=0 WHERE id=?", (fid,))
                else:
                    fid = db.execute(
                        "INSERT INTO files(folder_id,path,fingerprint,version,status) VALUES(?,?,?,?,'pending')",
                        (folder_id, str(p), fp, self.version),
                    ).lastrowid
                if not ready:
                    queue.append((fid, p, fp))
                sidecar = captions.find(p)
                prev = previous.get(fid)
                stamp = _fingerprint(sidecar) if sidecar else None
                if (
                    prev
                    and not changed
                    and str(sidecar) == prev["path"]
                    and stamp == prev["fingerprint"]
                ):
                    continue
                if prev:
                    db.execute("DELETE FROM subtitles WHERE file_id=?", (fid,))
                if sidecar:
                    sidecars.append((fid, p, sidecar, stamp))
            for row in old.values():
                db.execute(
                    "UPDATE files SET status='missing', error='No longer in folder' WHERE id=?",
                    (row["id"],),
                )
        return folder_id, queue, sidecars

    def media_info(self, fid, path):
        info = media.probe(path)
        with self.db() as db:
            db.execute(
                "UPDATE files SET duration=?,video=? WHERE id=? AND status!='ready'",
                (info["duration"], info["video"], fid),
            )
        return info

    def _captions(self, item):
        fid, path, sidecar, stamp = item
        try:
            words = captions.read(sidecar)
            if not words or _fingerprint(sidecar) != stamp:
                return
            info = self.media_info(fid, path)
        except (OSError, ValueError):
            return
        words = [[w, a, min(b, info["duration"])] for w, a, b in words if a < info["duration"]]
        if words:
            with self.db() as db:
                db.execute(
                    "INSERT INTO subtitles VALUES(?,?,?,?)",
                    (fid, str(sidecar), stamp, _pack(words)),
                )
                db.execute(
                    "INSERT INTO phrases(rowid,body) VALUES(?,?)",
                    (-fid, text.normalized_file(words)),
                )

    def index(
        self,
        folder,
        *,
        progress: Callable[[str, int, int], None] | None = None,
        cancel: threading.Event | None = None,
        feed=None,
    ):
        """Rescan and resume interrupted files at the last completed 28s step."""
        report = progress or (lambda *args: None)
        cancel = cancel or threading.Event()
        with self._writer():
            root = self.validate_root(folder)
            folder_id, queue, sidecars = self._scan(root, cancel)
            if feed:
                feed.scanned(queue)
            total = len(queue)
            if sidecars:
                from concurrent.futures import ThreadPoolExecutor

                # Give captioned recordings an immediate text path, without loading
                # Nano. Submit only a bounded number of probes at a time.
                with ThreadPoolExecutor(max_workers=4) as pool:
                    for start in range(0, len(sidecars), 12):
                        if cancel.is_set():
                            raise Cancelled()
                        group = sidecars[start : start + 12]
                        report(f"Reading captions {start + 1} / {len(sidecars)}", 0, total)
                        for item, _ in zip(group, pool.map(self._captions, group), strict=True):
                            if feed:
                                feed.changed(item[0])
            failures = []
            pending = deque(queue)
            while pending:
                if cancel.is_set():
                    raise Cancelled()
                if feed:
                    feed.prioritize(pending)
                i = total - len(pending)
                fid, path, fp = pending.popleft()
                report(path.name, i, total)
                try:
                    with self.db() as db:
                        db.execute("UPDATE files SET status='indexing' WHERE id=?", (fid,))
                    self._process(
                        fid,
                        path,
                        fp,
                        cancel,
                        lambda info, path=path, i=i: report(f"{path.name} · {info}", i, total),
                        feed,
                    )
                except (Cancelled, Reassigned) as exc:
                    with self.db() as db:
                        db.execute("UPDATE files SET status='pending' WHERE id=?", (fid,))
                    if isinstance(exc, Reassigned):
                        pending.appendleft((fid, path, fp))
                        continue
                    raise
                except Exception as exc:
                    message = (str(exc) or type(exc).__name__)[:500]
                    failures.append(f"{path.name}: {message}")
                    with self.db() as db:
                        db.execute(
                            "UPDATE files SET status='error',error=? WHERE id=?", (message, fid)
                        )
                if feed:
                    feed.finished(fid)
                report("", i + 1, total)
            if not cancel.is_set():
                self.prepare_lookup(cancel, report)
            return {
                "folder_id": folder_id,
                "indexed": len(queue) - len(failures),
                "errors": failures,
            }

    def _batches(self, chunks, work, cancel, feed, fid):
        """Batch GPU work without crossing file boundaries or redoing saved chunks."""
        import itertools

        size = 1
        if hasattr(self.model, "encode_batch") and self.model.device == "cuda":
            size = max(1, min(16, int(os.getenv("AUDIOGREP_BATCH", "8"))))
        while True:
            if feed:
                feed.checkpoint(fid)
            items = list(itertools.islice(chunks, size))
            if not items:
                break
            if cancel.is_set():
                raise Cancelled()
            active = [
                samples
                for offset, samples, _ in items
                if not (work / f"{offset}.npz").exists() and np.max(np.abs(samples)) >= 1e-5
            ]
            prepared = iter(self.model.encode_batch(active)) if len(active) > 1 else None
            for j, (offset, samples, last) in enumerate(items):
                yield offset, samples, last, prepared, j == len(items) - 1

    def _process(self, fid, path, fp, cancel, progress, feed):
        info = self.media_info(fid, path)
        key = hashlib.sha256(f"{self.version}/{fp}".encode()).hexdigest()[:20]
        work = self.data / "partial" / str(fid) / key
        work.mkdir(parents=True, exist_ok=True)
        target = self.data / "frames" / str(fid) / f"{key}.bin"
        target.parent.mkdir(parents=True, exist_ok=True)
        stage = target.with_suffix(".stage")
        words = []
        with stage.open("wb") as frames, media.decoded(path) as chunks:
            for offset, samples, last, batch, publish in self._batches(
                chunks, work, cancel, feed, fid
            ):
                if cancel.is_set():
                    raise Cancelled()
                seconds = offset / media.RATE
                progress(f"{int(seconds)} / {int(info['duration'])} s")
                saved = work / f"{offset}.npz"
                if saved.exists():
                    with np.load(saved, allow_pickle=False) as data:
                        segment = json.loads(str(data["words"]))
                        block = data["frames"]
                else:
                    n = math.ceil(len(samples) / 1280)
                    if np.max(np.abs(samples)) < 1e-5:
                        segment, block = [], np.zeros(n, dtype=FRAME)
                        block["cost"][:, :-1] = 255
                    else:
                        segment, embed, ids, scores = (
                            next(batch) if batch is not None else self.model.encode(samples)
                        )
                        block = np.zeros(n, dtype=FRAME)
                        block["cost"][:, :-1] = 255
                        count = min(len(embed), n)
                        block["embedding"][:count] = embed[:count]
                        if ids is not None:
                            block["ids"][:count] = ids[:count]
                            block["cost"][:count] = scores[:count]
                    if not last or offset:
                        with saved.with_suffix(".tmp").open("wb") as tmp:
                            np.savez(
                                tmp, frames=block, words=json.dumps(segment, ensure_ascii=False)
                            )
                        saved.with_suffix(".tmp").replace(saved)
                # 13 frames taken from the previous window, 12 from this one.
                left = 13 if offset else 0
                right = len(block) if last else 363
                block[left:right].tofile(frames)
                _merge_words(words, segment, seconds)
                real_duration = seconds + len(samples) / media.RATE
                if publish and feed and not last:
                    feed.publish(fid, path, words, real_duration)
        if cancel.is_set():
            raise Cancelled()
        if _fingerprint(path) != fp:
            raise ValueError("Recording changed while indexing. Rescan the folder.")
        stage.replace(target)
        with self.db() as db:
            db.execute(
                """UPDATE files SET duration=?,video=?,status='ready',words=?,storage=?,error=NULL WHERE id=?""",
                (
                    real_duration,
                    info["video"],
                    _pack(words),
                    str(target.relative_to(self.data)),
                    fid,
                ),
            )
            db.execute(
                "INSERT INTO phrases(rowid,body) VALUES(?,?)", (fid, text.normalized_file(words))
            )
        shutil.rmtree(work, ignore_errors=True)
        cache = self.data / "fast" / str(fid)
        if feed:
            feed.retire_cache(fid, cache)
        else:
            shutil.rmtree(cache, ignore_errors=True)

    def prepare_lookup(self, cancel=None, report=None):
        rows = self._select(None, None, metadata=True)
        if self.retrieval.enabled(rows):
            if report:
                report("Preparing spoken lookup", len(rows), len(rows))
            return self.retrieval.prepare(rows, cancel, cuda=self.model.device == "cuda")
        if os.getenv("AUDIOGREP_EXACT") != "1":
            self.retrieval.clear()
        return False

    def _select(self, folder_id, file_id, query=None, *, fuzzy=False, ids=None, metadata=False):
        with self.db() as db:
            if query is not None:
                ids = text.candidates(db, query, fuzzy=fuzzy, orthography=True)
            if ids == set():
                return {}
            # Restrict by rowid before reading potentially large transcript blobs.
            where = " AND id IN (SELECT value FROM json_each(?))" if ids is not None else ""
            params = (json.dumps(sorted(ids)),) if ids is not None else ()
            columns = "id,path,fingerprint,storage,duration,folder_id" if metadata else "*"
            rows = db.execute(
                f"""SELECT {columns} FROM files WHERE status='ready' AND version=?
                        AND (? IS NULL OR folder_id=?) AND (? IS NULL OR id=?)"""
                + where,
                (self.version, folder_id, folder_id, file_id, file_id, *params),
            )
            result = {}
            for r in rows:
                try:
                    if _fingerprint(Path(r["path"])) == r["fingerprint"]:
                        result[r["id"]] = r
                except OSError:
                    continue
            return result

    def _archive(self, rows):
        result = {}
        for fid, r in rows.items():
            path = self.data / r["storage"]
            if (
                not path.is_file()
                or not path.stat().st_size
                or path.stat().st_size % FRAME.itemsize
            ):
                raise ValueError("Index incomplete. Rescan the affected folder.")
            result[fid] = np.memmap(path, dtype=FRAME, mode="r")
        return result

    def _load_words(self, row):
        if "words" in row.keys():
            return _words(row)
        with self.db() as db:
            found = db.execute(
                "SELECT words FROM files WHERE id=? AND storage=?", (row["id"], row["storage"])
            ).fetchone()
            return _words(found) if found else []

    def _results(self, channels, limit, rows, wordmap):
        result = []
        for hit in text.fuse(channels, limit):
            fid = hit["file_id"]
            if fid not in wordmap:
                wordmap[fid] = self._load_words(rows[fid])
            hit["file"] = Path(rows[fid]["path"]).name
            hit["end"] = min(hit["end"], rows[fid]["duration"])
            hit["text"] = text.context(wordmap[fid], hit["start"], hit["end"])
            result.append(hit)
        return result

    def search_text(
        self,
        query,
        limit=20,
        *,
        ctc=False,
        transcript=True,
        fuzzy=False,
        folder_id=None,
        file_id=None,
        changed=None,
    ):
        q = text.normalize(query)
        if not q or len(q) > 256:
            raise ValueError("Enter a word or phrase of up to 256 characters.")
        with self.db() as db:
            ids = text.candidates(db, q, fuzzy=fuzzy, orthography=True) if transcript else set()
            if changed is not None:
                ids = {key for key in ids if abs(key) in changed}
            cap_ids = [-key for key in ids if key < 0]
            subtitles = {}
            if cap_ids:
                for row in db.execute(
                    """SELECT f.id,f.path,f.duration,f.fingerprint,s.words,s.path cap_path,
                       s.fingerprint cap_fp FROM files f JOIN subtitles s ON f.id=s.file_id
                       WHERE f.id IN (SELECT value FROM json_each(?)) AND f.version=?
                       AND f.status!='missing' AND (? IS NULL OR f.folder_id=?)
                       AND (? IS NULL OR f.id=?)""",
                    (json.dumps(cap_ids), self.version, folder_id, folder_id, file_id, file_id),
                ):
                    try:
                        if (
                            _fingerprint(Path(row["path"])) == row["fingerprint"]
                            and _fingerprint(Path(row["cap_path"])) == row["cap_fp"]
                        ):
                            subtitles[row["id"]] = row
                    except OSError:
                        continue
        rows = self._select(
            folder_id, file_id, ids=changed if ctc else {k for k in ids if k > 0}, metadata=True
        )
        channels, wordmap = {}, {}
        if transcript:
            channels["transcript"] = []
            channels["fuzzy"] = []
            for fid, row in rows.items():
                if fid not in ids:
                    continue
                words = self._load_words(row)
                for s, e, score in text.phrase_hits(q, words, fuzzy=fuzzy, orthography=True):
                    wordmap[fid] = words
                    channels["transcript" if score == 1 else "fuzzy"].append((fid, s, e, score))
                    if len(channels["transcript"]) >= limit:
                        break
                if len(channels["transcript"]) >= limit:
                    break
            channels["captions"] = []
            for fid, row in subtitles.items():
                words = _words(row)
                if fid not in wordmap:
                    wordmap[fid] = words
                for s, e, score in text.phrase_hits(q, words, fuzzy=fuzzy, orthography=True):
                    channels["captions"].append((fid, s, e, score))
                    if len(channels["captions"]) >= limit:
                        break
                if len(channels["captions"]) >= limit:
                    break
        if ctc and rows:
            from .ctc import search

            archive = {k: (v["ids"], v["cost"]) for k, v in self._archive(rows).items()}
            channels["ctc"] = search(self.model.tokens(query), archive, limit)
        results = self._results(channels, limit, subtitles | rows, wordmap)
        for h in results:
            if h["matched_by"] == ["captions"] and h["file_id"] in rows:
                h["text"] = text.context(_words(subtitles[h["file_id"]]), h["start"], h["end"])
        return results

    def _spoken_phrases(self, phrases, hits, rows, wordmap, limit):
        """Check the acoustic candidates before expanding a spelling across the library."""
        if not hits:
            return []
        by_file = {}
        for fid, start, end, score in sorted(hits, key=lambda h: -h[3]):
            by_file.setdefault(fid, []).append((start, end, score))
        best, selected = 0, None
        with self.db() as db:
            for phrase in dict.fromkeys(map(text.normalize, phrases)):
                if not phrase or len(phrase) > 256:
                    continue
                candidates = text.candidates(db, phrase).intersection(rows)
                # Visits are in decreasing order of acoustic confidence.
                threshold = 0.55 if len(phrase) < 4 else 0.35
                for fid, spans in by_file.items():
                    if spans[0][2] <= best or spans[0][2] < threshold:
                        break
                    if fid not in candidates:
                        continue
                    if fid not in wordmap:
                        wordmap[fid] = self._load_words(rows[fid])
                    for s, e, _ in text.phrase_hits(phrase, wordmap[fid]):
                        for a, b, score in spans:
                            if score <= best or score < threshold:
                                break
                            if min(e, b) - max(s, a) >= 0.5 * max(e - s, b - a):
                                best, selected = score, (phrase, candidates)
                                break
        if not selected:
            return []
        phrase, candidates = selected
        found = []
        # Preserve the earliest lexical results and any later agreement with
        # a spoken hit, even when the decoded word occurs in thousands of files.
        for fid in sorted(candidates):
            spans = by_file.get(fid, ())
            if len(found) >= limit and not spans:
                continue
            if fid not in wordmap:
                wordmap[fid] = self._load_words(rows[fid])
            for s, e, _ in text.phrase_hits(phrase, wordmap[fid]):
                if len(found) >= limit:
                    if not spans:
                        break
                    if not any(
                        min(e, b) - max(s, a) >= 0.5 * min(e - s, b - a) for a, b, _ in spans
                    ):
                        continue
                found.append((fid, s, e, 1.0))
        return found

    def search_audio(
        self, path, limit=20, *, folder_id=None, file_id=None, min_score=0.59, hybrid=True
    ):
        samples = media.query_samples(Path(path))
        rows = self._select(folder_id, file_id, metadata=True)
        if not rows:
            return []
        if folder_id is None and file_id is None and not self._writing.locked():
            if self.retrieval.enabled(rows):
                self.retrieval.prepare(rows, cuda=self.model.device == "cuda")
        phrases, query = self.prepare_audio(samples, hybrid, rows=rows)
        return self.match_audio(rows, samples, phrases, query, limit, min_score)

    def prepare_audio(self, samples, hybrid=True, *, rows=None):
        if hybrid and 3200 <= len(samples) <= 19200 and hasattr(self.model, "encode_views"):
            with self.db() as db:
                if consensus.arabic_scope(db, rows):
                    return self.model.encode_views(samples)
        if hybrid and hasattr(self.model, "encode_query"):
            return self.model.encode_query(samples)
        if hasattr(self.model, "encode_fast"):
            return None, self.model.encode_fast([samples])[0]
        _, query, _, _ = self.model.encode(samples, transcribe=False)
        return None, query

    def match_audio(self, rows, samples, phrases, query, limit, min_score, *, index_only=False):
        from .acoustic import search

        requested = limit if phrases is None else 200
        cutoff = min_score if phrases is None else min(min_score, 0.35)
        hits = self.retrieval.search(rows, query, requested, cutoff)
        if hits is None:
            if index_only:
                return None
            archive = {k: v["embedding"] for k, v in self._archive(rows).items()}
            hits = search(query, archive, requested, min_score=cutoff)
        if phrases is None:
            return self._results({"acoustic": hits}, limit, rows, {})
        wordmap = {}
        if isinstance(phrases, consensus.Views):

            def load(fid):
                if fid not in wordmap:
                    wordmap[fid] = self._load_words(rows[fid])
                return wordmap[fid]

            archive = Windows(self.data, rows, FRAME)
            try:
                with self.db() as db:
                    verified = consensus.verify(phrases, db, rows, archive, load, hits, limit)
            finally:
                archive._read.cache_clear()
            threshold = min_score if min_score < 0.59 else max(min_score, 0.70)
            strong = [h for h in hits if h[3] >= threshold]
            return self._results(
                {"transcript": verified, "acoustic": verified + strong}, limit, rows, wordmap
            )
        lexical = self._spoken_phrases(phrases, hits, rows, wordmap, limit)
        if not lexical and hits and len(samples) > media.RATE // 2:
            # A clipped adjacent syllable can change the whole decoded word.
            # Retry without the outer half frame on each side. Validate the
            # new spelling against the original, untrimmed acoustic search.
            margin = media.RATE // 25
            retry, _ = self.model.encode_query(samples[margin:-margin])
            lexical = self._spoken_phrases(retry, hits, rows, wordmap, limit)
        # Preserve independent acoustic matches even when the recognizer
        # omitted the word. Broad mode also admits weaker examples.
        threshold = min_score if min_score < 0.59 else max(min_score, 0.70)
        supported = {}
        for fid, start, end, _ in lexical:
            supported.setdefault(fid, []).append((start, end))
        acoustic = [
            (fid, s, e, score)
            for fid, s, e, score in hits
            if score >= threshold
            or any(
                min(e, b) - max(s, a) >= 0.5 * min(e - s, b - a) for a, b in supported.get(fid, [])
            )
        ]
        return self._results({"transcript": lexical, "acoustic": acoustic}, limit, rows, wordmap)
