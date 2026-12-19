"""A persistent FAISS inverted file for 64-D spoken-example frame retrieval.

Each stored vector costs 64 bytes plus one 64-bit label. Labels encode a
nonnegative 31-bit file ID and a 32-bit local frame offset. Silence has no
direction, so it is omitted without renumbering subsequent frames.
"""

from __future__ import annotations

from operator import index
from pathlib import Path

import faiss
import numpy as np

_DIM = 64
_SCALE = 127
_STRIDE = 1 << 32
_MAX_SAMPLE = 131_072
_BATCH = 65_536
_QTYPE = faiss.ScalarQuantizer.QT_8bit_direct_signed
_MAX_RANGES = 16


class FragmentedScope(ValueError):
    """Too many disjoint file ranges to test efficiently per candidate."""


def _frames(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values)
    if values.ndim != 2 or values.shape[1] != _DIM or values.dtype != np.int8:
        raise ValueError("Expected an int8 matrix with 64 columns")
    return values


def _base(file_id: int) -> int:
    file_id = index(file_id)
    if not 0 <= file_id < (1 << 31):
        raise ValueError("File ID must fit in 31 nonnegative bits")
    return file_id * _STRIDE


def _selectors(file_ids: set[int]) -> list:
    """Keep every native selector alive. The last item is the union's root."""
    ranges = []
    for fid in sorted(file_ids):
        start = _base(fid)
        stop = min(start + _STRIDE, (1 << 63) - 1)
        if ranges and ranges[-1][1] == start:
            ranges[-1] = (ranges[-1][0], stop)
        else:
            if len(ranges) >= _MAX_RANGES:
                raise FragmentedScope("Too many disjoint file ranges for fast lookup")
            ranges.append((start, stop))
    nodes = [faiss.IDSelectorRange(lo, hi) for lo, hi in ranges]
    # Pair the oldest two nodes, keeping depth logarithmic in the number of ranges.
    cursor = 0
    while cursor + 1 < len(nodes):
        nodes.append(faiss.IDSelectorOr(nodes[cursor], nodes[cursor + 1]))
        cursor += 2
    return nodes


def _directions(frames: np.ndarray):
    """Return active offsets and unit vectors, keeping scratch space batch-sized."""
    x = np.ascontiguousarray(frames, dtype=np.float32)
    norms = np.sqrt(np.einsum("ij,ij->i", x, x))
    active = np.flatnonzero(norms)
    if len(active) != len(x):
        x = x[active]
        norms = norms[active]
    x /= norms[:, None]
    return active, x


class FrameIndex:
    """Train once, add each recording once, then reuse in RAM across queries.

    Use separate synchronization for mutations. Concurrent searches are safe
    while the index is read-only. Only load trusted, locally generated files.
    """

    def __init__(self, sample: np.ndarray, *, lists: int = 4096, probes: int = 16):
        sample = _frames(sample)
        lists = index(lists)
        if lists <= 0:
            raise ValueError("Expected a positive list count")
        if len(sample) > _MAX_SAMPLE:
            rows = np.random.default_rng(42).choice(len(sample), _MAX_SAMPLE, replace=False)
            sample = sample[np.sort(rows)]
        _, training = _directions(sample)
        if not len(training):
            # A single list still works if the sample was entirely silent.
            training = np.eye(1, _DIM, dtype=np.float32)
        lists = min(lists, max(1, len(training) // 16))
        self._index = faiss.IndexIVFScalarQuantizer(
            faiss.IndexFlatIP(_DIM), _DIM, lists, _QTYPE, faiss.METRIC_INNER_PRODUCT, False
        )
        self._index.cp.min_points_per_centroid = 1
        self._index.cp.niter = 8
        self.probes = probes
        self._index.train(training)

    @property
    def ntotal(self) -> int:
        return self._index.ntotal

    @property
    def lists(self) -> int:
        return self._index.nlist

    @property
    def probes(self) -> int:
        return self._index.nprobe

    @probes.setter
    def probes(self, value: int):
        value = index(value)
        if value <= 0:
            raise ValueError("Expected a positive probe count")
        self._index.nprobe = min(self.lists, value)

    @property
    def centroids(self) -> np.ndarray:
        """Coarse directions [lists, 64] for optional external assignment."""
        return self._index.quantizer.reconstruct_n(0, self.lists)

    def add(self, file_id: int, frames: np.ndarray) -> None:
        """Append a complete file. To replace a file, first remove its old ID."""
        self._add(file_id, _frames(frames), None)

    def add_assigned(self, file_id: int, frames: np.ndarray, assignments: np.ndarray) -> None:
        """As add(), with argmax(frames.float() @ centroids.T) computed externally."""
        frames = _frames(frames)
        assignments = np.asarray(assignments)
        if (
            assignments.shape != (len(frames),)
            or assignments.dtype.kind not in "iu"
            or (len(frames) and (assignments.min() < 0 or assignments.max() >= self.lists))
        ):
            raise ValueError("Expected one valid integer centroid index per frame")
        self._add(file_id, frames, assignments)

    def _add(self, file_id: int, frames: np.ndarray, assignments: np.ndarray | None):
        base = _base(file_id)
        if len(frames) >= _STRIDE:
            raise ValueError("Too many frames in one recording")
        for start in range(0, len(frames), _BATCH):
            active, x = _directions(frames[start : start + _BATCH])
            if not len(active):
                continue
            ids = active.astype(np.int64, copy=False) + (base + start)
            if assignments is None:
                coarse = self._index.quantizer.assign(x, 1)
            else:
                coarse = np.ascontiguousarray(assignments[start + active], dtype=np.int64)
            # Compute assignments before quantization, just like external
            # callers. The signed codes need a common length for cosine.
            x *= _SCALE
            np.rint(x, out=x)
            self._index.add_core(
                len(x), faiss.swig_ptr(x), faiss.swig_ptr(ids), faiss.swig_ptr(coarse)
            )

    def remove(self, file_id: int) -> int:
        """Remove a file with a single scan of labels, without rebuilding the IVF."""
        start = _base(file_id)
        stop = min(start + _STRIDE, (1 << 63) - 1)
        return self._index.remove_ids(faiss.IDSelectorRange(start, stop))

    def search(
        self, query: np.ndarray, k: int = 512, *, file_ids: set[int] | None = None
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return approximate cosine scores, file IDs, and local frame offsets.

        All matrices have shape [query frames, k]. Missing neighbors and silent
        query rows use -inf scores and -1 IDs/positions. Optional file IDs
        restrict the neighbors before top-k selection, independently per call.
        """
        query = _frames(query)
        k = index(k)
        if k < 0:
            raise ValueError("Expected a nonnegative neighbor count")
        scores = np.full((len(query), k), -np.inf, dtype=np.float32)
        labels = np.full(scores.shape, -1, dtype=np.int64)
        active = np.flatnonzero(np.any(query, axis=1))
        if len(active) and k and self.ntotal and (file_ids is None or file_ids):
            # Direct signed SQ casts the query to int8 internally. Normalizing
            # it to unit floats before calling search would truncate to zero.
            x = np.ascontiguousarray(query[active], dtype=np.float32)
            params = None
            if file_ids is not None:
                selectors = _selectors(file_ids)
                params = faiss.SearchParametersIVF(nprobe=self.probes, sel=selectors[-1])
            d, ids = self._index.search(x, min(k, self.ntotal), params=params)
            d /= np.linalg.norm(x, axis=1, keepdims=True) * _SCALE
            np.clip(d, -1, 1, out=d)
            d[ids < 0] = -np.inf
            scores[active, : d.shape[1]] = d
            labels[active, : d.shape[1]] = ids
        positions = labels & (_STRIDE - 1)
        positions[labels < 0] = -1
        return scores, labels >> 32, positions

    def save(self, path: Path | str) -> None:
        faiss.write_index(self._index, str(path))

    @classmethod
    def load(cls, path: Path | str) -> FrameIndex:
        """Read an existing trusted index directly into RAM, without retraining."""
        ivf = faiss.read_index(str(path))
        if (
            not isinstance(ivf, faiss.IndexIVFScalarQuantizer)
            or ivf.d != _DIM
            or ivf.sq.qtype != _QTYPE
            or ivf.metric_type != faiss.METRIC_INNER_PRODUCT
            or ivf.by_residual
            or not ivf.is_trained
        ):
            raise ValueError("Incompatible AudioGrep frame index")
        result = cls.__new__(cls)
        result._index = ivf
        return result
