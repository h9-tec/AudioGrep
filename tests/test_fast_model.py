"""Acoustic-only inference must produce the same index as transcription."""

import os
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np
import pytest
import soundfile as sf

from audiogrep.cohere import HOP, RATE, CohereModel


def test_empty_and_invalid_inputs_are_checked_before_loading():
    model = CohereModel()
    assert model.encode_fast([]) == []
    for bad in (np.empty(0), np.zeros(30 * RATE + 1), np.ones((2, 100)), np.array([np.nan])):
        with pytest.raises(ValueError):
            model.encode_fast([bad])
    assert model._model is None


@pytest.fixture(scope="module")
def local_model():
    model = CohereModel()
    if not os.environ.get("AUDIOGREP_TEST_WAV") or not model.available:
        pytest.skip("set AUDIOGREP_TEST_WAV and cache the Nano checkpoint to run real inference")
    return model


def _speech():
    pcm, rate = sf.read(Path(os.environ["AUDIOGREP_TEST_WAV"]), dtype="float32")
    assert rate == RATE and pcm.ndim == 1 and pcm.size
    return pcm


def test_real_fast_features_skip_late_blocks_and_heads(local_model):
    model = local_model
    audio = _speech()
    batch = [audio[: 4 * RATE], audio[: RATE + 97], np.zeros(181, dtype=np.float32)]
    original = model.encode_batch(batch)
    encoder = model._model.model.encoder
    calls = []

    def record(module, *_):
        calls.append(module)

    layers = list(encoder.layers)
    watched = [*layers, encoder.out_norm, model._model.alignment_head, model._model.model.decoder]
    hooks = [layer.register_forward_pre_hook(record) for layer in watched]
    try:
        fast = model.encode_fast(batch)
    finally:
        for hook in hooks:
            hook.remove()
    assert calls == layers[: model.layer + 1]
    for pcm, (_, full, _, _), subset in zip(batch, original, fast, strict=True):
        assert subset.shape == ((len(pcm) + HOP - 1) // HOP, 64)
        assert subset.dtype == np.int8
        np.testing.assert_array_equal(subset, full)
    assert not fast[-1].any()


@pytest.mark.skipif(not os.getenv("AUDIOGREP_FAST_BENCH"), reason="opt-in 8x30 s timing")
def test_real_batch_speed(local_model):
    """Time the full and acoustic-only passes with identical PCM and warmed weights."""
    model = local_model
    pcm = _speech()
    n = 30 * RATE
    batch = list(np.resize(pcm, (8, n)))
    model.encode_fast(batch[:1])
    model.encode_batch(batch[:1])
    times = {"fast": [], "full": []}
    for _ in range(3):
        start = perf_counter()
        fast = model.encode_fast(batch)
        times["fast"].append(perf_counter() - start)
        start = perf_counter()
        full = model.encode_batch(batch)
        times["full"].append(perf_counter() - start)
        for x, (_, y, _, _) in zip(fast, full, strict=True):
            np.testing.assert_array_equal(x, y)
    quick, baseline = median(times["fast"]), median(times["full"])
    print(
        f"{model.device} 8 x 30 s median, fast {quick:.3f}s, full {baseline:.3f}s, "
        f"{baseline / quick:.2f}x speedup, {240 / quick:.1f}x realtime without IO"
    )
