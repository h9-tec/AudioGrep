"""Frame search preserves local coordinates and signed directional similarity."""

import faiss
import numpy as np
import pytest

from audiogrep import ann
from audiogrep.ann import FrameIndex


def sample(count=384):
    return np.random.default_rng(17).integers(-127, 128, size=(count, 64), dtype=np.int8)


def test_cosine_not_magnitude_and_original_offsets():
    frames = np.zeros((6, 64), np.int8)
    frames[1, :2] = [100, 100]
    frames[2, 0] = -128
    frames[4, 0] = 2
    frames[5, 1] = 5
    query = frames[[4, 3]]
    original = frames.copy()
    ix = FrameIndex(frames, lists=1)
    ix.add(12, frames)
    assert ix.ntotal == 4
    scores, files, positions = ix.search(query, 6)
    assert scores.dtype == np.float32 and files.dtype == positions.dtype == np.int64
    np.testing.assert_allclose(scores[0, :4], [1, np.sqrt(0.5), 0, -1], atol=0.01)
    np.testing.assert_array_equal(files[0], [12] * 4 + [-1] * 2)
    np.testing.assert_array_equal(positions[0], [4, 1, 5, 2, -1, -1])
    assert np.isneginf(scores[files == -1]).all()
    assert (files[1] == -1).all() and (positions[1] == -1).all()
    np.testing.assert_array_equal(frames, original)


def test_silent_or_empty_sample_and_queries():
    empty = np.empty((0, 64), np.int8)
    ix = FrameIndex(empty)
    ix.add(1, np.zeros((20, 64), np.int8))
    assert ix.ntotal == 0
    assert ix.lists == ix.probes == 1
    for query, k in ((empty, 8), (sample(2), 0), (sample(2), 10)):
        scores, files, positions = ix.search(query, k)
        assert scores.shape == files.shape == positions.shape == (len(query), k)
        assert np.isneginf(scores).all()
        assert (files == -1).all() and (positions == -1).all()
    ix.add(1, sample(5))
    assert ix.search(sample(1), 1)[1][0, 0] == 1


def test_round_trip_removal_and_noncontiguous_frames(tmp_path, monkeypatch):
    # Existing archive records have an 89-byte stride.
    records = np.zeros((512, 89), dtype=np.int8)
    records[:, :64] = sample(512)
    x = records[:, :64]
    ix = FrameIndex(x, lists=16, probes=3)
    # Exercise the add batch boundary without allocating large fixtures.
    monkeypatch.setattr(ann, "_BATCH", 128)
    high = (1 << 31) - 1
    ix.add(0, x[:256])
    ix.add(high, x[256:])
    query = x[[0, 255, 256, 511]]
    before = ix.search(query)
    scores, files, positions = before
    np.testing.assert_array_equal(files[:, 0], [0, 0, high, high])
    np.testing.assert_array_equal(positions[:, 0], [0, 255, 0, 255])
    np.testing.assert_allclose(scores[:, 0], 1, atol=0.02)
    assert np.isneginf(scores[files < 0]).all()
    assert (positions[files < 0] == -1).all()
    path = tmp_path / "archive.faiss"
    ix.save(path)
    restored = FrameIndex.load(path)
    assert (restored.lists, restored.probes, restored.ntotal) == (16, 3, 512)
    for a, b in zip(before, restored.search(query), strict=True):
        np.testing.assert_array_equal(a, b)
    assert restored.remove(high) == 256 and restored.remove(high) == 0
    assert restored.ntotal == 256
    assert not np.any(restored.search(query)[1] == high)
    assert restored.remove(0) == 256 and restored.ntotal == 0


def test_external_assignments_and_full_probe_cosine(tmp_path):
    x = sample()
    x[::5] = 0
    ix = FrameIndex(x, lists=8, probes=2)
    ix.save(tmp_path / "empty.faiss")
    other = FrameIndex.load(tmp_path / "empty.faiss")
    assert ix.centroids.shape == (8, 64)
    assignment = np.argmax(x.astype(np.float32) @ ix.centroids.T, axis=1)
    ix.add_assigned(28, x, assignment.astype(np.int32))
    other.add(28, x)
    q = x[1:5]
    for a, b in zip(ix.search(q, 12), other.search(q, 12), strict=True):
        np.testing.assert_array_equal(a, b)
    ix.probes = 100
    assert ix.probes == ix.lists
    scores, files, positions = ix.search(q, ix.ntotal)
    assert (files == 28).all()
    expected = x[positions].astype(np.float32)
    expected /= np.linalg.norm(expected, axis=2, keepdims=True)
    queries = q.astype(np.float32)
    queries /= np.linalg.norm(queries, axis=1, keepdims=True)
    np.testing.assert_allclose(scores, (expected * queries[:, None]).sum(-1), atol=0.015)


def test_bounded_sample_and_rejected_inputs(tmp_path, monkeypatch):
    monkeypatch.setattr(ann, "_MAX_SAMPLE", 64)
    x = sample()
    ix = FrameIndex(x, lists=32)
    assert ix.lists == 4
    for invalid in (x[:, :63], x.astype(np.float32), x[0]):
        with pytest.raises(ValueError):
            ix.add(3, invalid)
    for file_id in (-1, 1 << 31):
        with pytest.raises(ValueError):
            ix.remove(file_id)
    for assignments in ([0], [0.0, 1.0], [2, -1], [0, ix.lists]):
        with pytest.raises(ValueError):
            ix.add_assigned(20, x[:2], np.asarray(assignments))
    assert ix.ntotal == 0
    with pytest.raises(ValueError):
        ix.search(x, -1)
    with pytest.raises(ValueError):
        ix.probes = 0
    path = tmp_path / "wrong.faiss"
    faiss.write_index(faiss.IndexFlatIP(64), str(path))
    with pytest.raises(ValueError):
        FrameIndex.load(path)


def test_file_scope_filters_before_top_k_and_preserves_unsigned_offsets():
    x = sample(40)
    ix = FrameIndex(x, lists=1)
    high = (1 << 31) - 1
    for fid in (0, 1, 2, 4, 5, high):
        ix.add(fid, x[fid % 5 : fid % 5 + 1])
    # There are more perfect matches outside the scope than k.
    ix.add(7, np.repeat(x[0:1], 10, axis=0))
    scores, files, positions = ix.search(x[0:1], k=5, file_ids={1, 2, 4, high})
    assert set(files[0]) == {1, 2, 4, high, -1}
    assert np.all(positions[0, :4] == 0)
    assert np.isneginf(scores[0, -1]) and positions[0, -1] == -1
    assert ix.search(x[0:1], k=1, file_ids={0})[1].item() == 0
    assert ix.search(x[0:1], k=1, file_ids={high})[1].item() == high
    for empty in (set(), {20}):
        scores, files, positions = ix.search(x[:5], 7, file_ids=empty)
        assert np.isneginf(scores).all()
        assert (files == -1).all() and (positions == -1).all()
    assert ix.search(x[7:8], k=20)[1].shape == (1, 20)
    assert 7 in ix.search(x[0:1], k=3)[1]


def test_scoped_index_limits_ranges_after_merging_and_preserves_probe_count(monkeypatch):
    x = sample()
    ix = FrameIndex(x, lists=8, probes=8)
    ix.add(10, x[:128])
    ix.add(20, x[128:])
    monkeypatch.setattr(ann, "_MAX_RANGES", 2)
    scope = set(range(1, 15)) | set(range(20, 100))
    scores, files, _ = ix.search(x[:2], k=len(x), file_ids=scope)
    assert (files == 10).sum() == 256 and (files == 20).sum() == 512
    assert np.isfinite(scores).all()
    with pytest.raises(ann.FragmentedScope):
        ix.search(x[:2], file_ids=scope | {102})
    with pytest.raises(ValueError):
        ix.search(x[:2], file_ids={-1})


def test_scoped_temporal_lookup_uses_only_requested_recordings():
    from audiogrep import acoustic

    x = sample()
    ix = FrameIndex(x, lists=8, probes=8)
    ix.add(1, x)
    ix.add(2, x)
    hits = acoustic.lookup(x[30:40], ix, {1: x, 2: x}, min_score=0.95, file_ids={2})
    assert len(hits) == 1
    assert hits[0] == pytest.approx((2, 2.4, 3.2, 1))
