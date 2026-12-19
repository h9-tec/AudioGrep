"""The core tests are offline. An optional integration check uses a local checkpoint."""

import os
from pathlib import Path

import numpy as np
import pytest

from audiogrep import acoustic
from audiogrep.cohere import CohereModel


def random_frames(n):
    return np.random.default_rng(7).integers(-90, 91, size=(n, 64), dtype=np.int8)


def test_projection_is_portable(tmp_path):
    x = np.random.default_rng(21).normal(size=(150, 100)).astype(np.float32)
    model = acoustic.Projection.fit(x)
    target = tmp_path / "model.npz"
    model.save(target)
    result = acoustic.Projection.load(target).transform(x[7:25])
    assert result.dtype == np.int8
    assert result.shape == (18, 64)
    np.testing.assert_array_equal(result, model.transform(x)[7:25])
    assert np.isfinite(model.transform(np.zeros((10, 100)))).all()


def test_repeat_hits_are_localized_without_near_duplicates(tmp_path):
    x = random_frames(300)
    query = x[30:48].copy()
    x[120:138] = query
    np.save(tmp_path / "features.npy", x)
    data = np.load(tmp_path / "features.npy", mmap_mode="r")
    result = acoustic.search(query, {1: data}, min_score=0.90)
    assert len(result) == 2
    assert sorted(item[1] for item in result) == pytest.approx([2.4, 9.6])
    assert sorted(item[2] for item in result) == pytest.approx([3.84, 11.04])
    assert all(item[0] == 1 and 0.99 < item[3] <= 1 for item in result)
    assert result == acoustic.search(query, {1: data}, min_score=0.90)
    assert acoustic.search(query, {1: data}, limit=1) == result[:1]


def test_short_clip_silence_and_file_boundaries():
    x = random_frames(90)
    # A strong match formed by concatenating unrelated files is not valid.
    assert acoustic.search(x[30:50], {1: x[:40], 2: x[40:]}, min_score=0.9) == []
    assert acoustic.search(x[:7], {}) == []
    assert acoustic.search(np.zeros((8, 64)), {1: x}) == []
    assert acoustic.search(x[:7], {1: np.zeros_like(x)}) == []
    assert acoustic.search(x[:7], {1: x[:3]}) == []
    assert acoustic.search(x[:7], {1: x}, limit=0) == []
    hits = acoustic.search(x[-5:], {1: x[:0], 2: x})
    assert hits[0][:3] == pytest.approx((2, 6.8, 7.2))


def test_stretch_tolerance_and_trimmed_query():
    x = random_frames(130)
    # Query has leading and trailing silence and a slower pronunciation.
    query = np.repeat(x[50:62], 2, axis=0)
    padded = np.pad(query, ((4, 6), (0, 0)))
    hit = acoustic.search(padded, {1: x})[0]
    assert hit[:3] == pytest.approx((1, 4.0, 4.96))
    assert hit[3] > 0.90


def test_shards_retain_absolute_times_and_spanning_matches(monkeypatch):
    x = random_frames(350)
    query = x[93:110].copy()
    x[284:301] = query
    files = {1: x, 2: x[:50], 3: x[60:125]}
    expected = acoustic.search(query, files, min_score=0.97)
    monkeypatch.setattr(acoustic, "SHARD_FRAMES", 100)
    assert len(expected) == 3
    actual = acoustic.search(query, files, min_score=0.97)
    # BLAS may use different reduction order for a short final shard.
    np.testing.assert_allclose(sorted(actual), sorted(expected), atol=1e-6, rtol=0)


def test_model_version_invalidates_old_layers(monkeypatch, tmp_path):
    monkeypatch.delenv("AUDIOGREP_PCA", raising=False)
    monkeypatch.setenv("AUDIOGREP_MODEL", str(tmp_path))
    monkeypatch.setenv("AUDIOGREP_LAYER", "18")
    model = CohereModel()
    assert not model.available
    assert model.projection.components.shape == (768, 64)
    assert "seed42" not in model.version
    monkeypatch.setenv("AUDIOGREP_LAYER", "4")
    assert CohereModel().version != model.version
    monkeypatch.setenv("AUDIOGREP_LAYER", "24")
    with pytest.raises(ValueError):
        CohereModel()


@pytest.mark.skipif(
    not os.getenv("AUDIOGREP_TEST_WAV"), reason="set AUDIOGREP_TEST_WAV for inference"
)
def test_local_cohere_model():
    import soundfile as sf

    model = CohereModel()
    assert model.available
    path = Path(os.environ["AUDIOGREP_TEST_WAV"])
    pcm, sampling_rate = sf.read(path, dtype="float32")
    assert sampling_rate == 16000
    words, frames, ids, scores = model.encode(pcm)
    assert words and 0 <= words[0][1] < words[-1][2] <= len(pcm) / 16000
    assert frames.shape == ((len(pcm) + 1279) // 1280, 64)
    assert frames.dtype == np.int8
    assert ids.shape == (len(frames), 8)
    assert scores.shape == (len(frames), 9)
    assert model.tokens("satellite") and model.tokens("السلام")
    query_words, query, _, _ = model.encode(pcm, transcribe=False)
    assert not query_words
    np.testing.assert_array_equal(query, frames)
    variants, spoken = model.encode_query(pcm[: 8 * sampling_rate])
    assert len(variants) == 3 and any(variants)
    assert spoken.shape == (min(100, len(frames)), 64)
    assert spoken.dtype == np.int8
    assert acoustic.search(query, {42: frames})[0][0] == 42
    _, silence, _, _ = model.encode(np.zeros(16001, dtype=np.float32))
    assert len(silence) == 13
    assert acoustic.search(silence, {42: frames}) == []
