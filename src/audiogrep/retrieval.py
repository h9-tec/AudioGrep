"""Persistent candidate index for millisecond spoken search on larger libraries."""

from __future__ import annotations

import hashlib
import json
import logging
import os
import threading
from collections.abc import Mapping
from contextlib import contextmanager
from functools import lru_cache
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from . import acoustic

logger = logging.getLogger(__name__)
MIN_SECONDS = 2 * 3600


class Windows(Mapping):
    """Map only the original windows selected for exact temporal verification."""

    def __init__(self, root, rows, dtype):
        self.root, self.rows, self.dtype = root, rows, dtype
        self._read = lru_cache(maxsize=128)(self._open)

    def __len__(self):
        return len(self.rows)

    def __iter__(self):
        return iter(self.rows)

    def __contains__(self, fid):
        return fid in self.rows

    def __getitem__(self, fid):
        return self._read(fid)

    def _open(self, fid):
        path = self.root / self.rows[fid]["storage"]
        size = path.stat().st_size
        if not size or size % self.dtype.itemsize:
            raise ValueError("Index incomplete. Rescan the affected folder.")
        return np.memmap(path, mode="r", dtype=self.dtype)["embedding"]


def _digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def _sample(archive):
    # Equal per-recording allocation over up to 256 recordings. No full-library
    # FP32 conversion. Include the entire duration of a single long recording.
    ids = list(archive)
    rng = np.random.default_rng(196)
    picks = rng.choice(ids, min(len(ids), 256), replace=False)
    count = 131072 // len(picks)
    blocks = []
    for key in picks:
        x = archive[int(key)]
        blocks.append(x[np.linspace(0, len(x) - 1, min(count, len(x)), dtype=np.int64)])
    return np.concatenate(blocks)


class Retrieval:
    """One reusable FAISS index. The original compact frame files remain authoritative."""

    def __init__(self, root: Path, dtype):
        self.root, self.dtype = root, dtype
        self.path = root / "spoken.faiss"
        self.meta = root / "spoken.json"
        self.lock = threading.RLock()
        self._readers = threading.Condition()
        self._active = 0
        self.index = None
        self.signatures = {}

    @contextmanager
    def _reading(self):
        """Allow concurrent FAISS reads, never queue a query behind a rebuild."""
        if os.getenv("AUDIOGREP_EXACT") == "1" or not self.lock.acquire(blocking=False):
            yield None, {}
            return
        try:
            with self._readers:
                self._active += 1
            index, sources = self.index, self.signatures
        finally:
            self.lock.release()
        try:
            yield index, sources
        finally:
            with self._readers:
                self._active -= 1
                if not self._active:
                    self._readers.notify_all()

    def _drain(self):
        # Called under the writer lock so no new reader can enter while waiting.
        with self._readers:
            self._readers.wait_for(lambda: self._active == 0)

    def clear(self):
        with self.lock:
            self._drain()
            self.index = None
            self.signatures = {}
            self.meta.unlink(missing_ok=True)
            self.path.unlink(missing_ok=True)

    @staticmethod
    def enabled(rows):
        return (
            os.getenv("AUDIOGREP_EXACT") != "1"
            and sum(r["duration"] for r in rows.values()) >= MIN_SECONDS
        )

    def _restore(self):
        from .ann import FrameIndex

        if not self.meta.is_file() or not self.path.is_file():
            return
        try:
            meta = json.loads(self.meta.read_text())
            if meta.get("format") != 1 or _digest(self.path) != meta["sha256"]:
                return
            self.signatures = {int(k): v for k, v in meta["sources"].items()}
            self.index = FrameIndex.load(self.path)
        except (OSError, RuntimeError, ValueError, KeyError, TypeError, AttributeError):
            self.index = None
            self.signatures = {}

    def _save(self):
        # A crash between the two renames leaves a mismatched digest and
        # triggers a rebuild from the original frame files on next open.
        with TemporaryDirectory(dir=self.root) as folder:
            artifact = Path(folder) / "spoken.faiss"
            meta = Path(folder) / "spoken.json"
            self.index.save(artifact)
            meta.write_text(
                json.dumps(dict(format=1, sha256=_digest(artifact), sources=self.signatures))
            )
            artifact.replace(self.path)
            meta.replace(self.meta)

    def prepare(self, rows, cancel=None, *, cuda=False):
        from .ann import FrameIndex

        with self.lock:
            if not self.enabled(rows):
                return False
            signatures = {k: r["storage"] for k, r in rows.items()}
            if self.index is None:
                self._restore()
            if signatures == self.signatures and self.index is not None:
                return True
            self._drain()
            archive = Windows(self.root, rows, self.dtype)
            try:
                stale = [k for k, v in self.signatures.items() if signatures.get(k) != v]
                if self.index is None or len(stale) > 8:
                    self.index = FrameIndex(_sample(archive))
                    self.signatures = {}
                else:
                    for fid in stale:
                        self.index.remove(fid)
                        self.signatures.pop(fid)
                centroids = None
                for fid, storage in signatures.items():
                    if cancel and cancel.is_set():
                        self.index = None
                        self.signatures = {}
                        return False
                    if fid in self.signatures:
                        continue
                    frames = archive[fid]
                    assignments = None
                    if cuda and len(frames) >= 1024:
                        import torch

                        try:
                            if centroids is None:
                                centroids = torch.tensor(
                                    self.index.centroids, device="cuda", dtype=torch.float32
                                ).T.contiguous()
                            assignments = cuda_lists(frames, centroids)
                        except torch.cuda.OutOfMemoryError:
                            logger.info("Using CPU for remaining centroid assignments")
                            cuda = False
                            centroids = None
                    if assignments is None:
                        self.index.add(fid, frames)
                    else:
                        self.index.add_assigned(fid, frames, assignments)
                    self.signatures[fid] = storage
                self._save()
                return True
            except (ValueError, RuntimeError, OSError, MemoryError):
                logger.warning(
                    "Could not prepare spoken lookup. Using exact frame search.", exc_info=True
                )
                self.index = None
                self.signatures = {}
                return False
            finally:
                archive._read.cache_clear()

    def covered(self, rows):
        """IDs with current, ready frame data in the resident index."""
        with self._reading() as (index, sources):
            if index is None:
                return set()
            return {k for k, row in rows.items() if k in sources and sources[k] == row["storage"]}

    def search(self, rows, query, limit, min_score):
        from .ann import FragmentedScope

        with self._reading() as (index, sources):
            if index is None or any(
                k not in sources or sources[k] != row["storage"] for k, row in rows.items()
            ):
                return None
            scope = None if len(rows) == len(sources) else set(rows)
            archive = Windows(self.root, rows, self.dtype)
            try:
                return acoustic.lookup(query, index, archive, limit, min_score, file_ids=scope)
            except FragmentedScope:
                return None
            finally:
                archive._read.cache_clear()


def cuda_lists(frames, centroids):
    """Bound scratch space independently of recording length, including strided input."""
    import torch

    labels = np.empty(len(frames), dtype=np.int64)
    for start in range(0, len(frames), 16_384):
        block = frames[start : start + 16_384]
        x = torch.tensor(np.ascontiguousarray(block), device="cuda", dtype=torch.float32)
        labels[start : start + len(block)] = torch.max(x @ centroids, dim=1).indices.cpu().numpy()
    return labels
