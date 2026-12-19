"""The early-exit projection is deployable without a model or network access."""

import numpy as np
import pytest

from audiogrep import acoustic, student
from benchmarks.distill import fit


def test_bundled_linear_head_is_framewise_and_compatible():
    head = student.load()
    assert head.weight.shape == (1, 768, 64)
    x = np.random.default_rng(13).standard_normal((57, 768), dtype=np.float32)
    original = x.copy()
    output = head.transform(x)
    assert output.shape == (57, 64)
    assert output.dtype == np.int8
    assert output.min() >= -127
    assert np.all(np.linalg.norm(output.astype(float), axis=1) > 120)
    assert np.unique(output, axis=0).shape[0] == len(output)
    np.testing.assert_array_equal(x, original)
    np.testing.assert_array_equal(head.transform(x * 2), output)
    np.testing.assert_allclose(head.transform(x[11:25]), output[11:25], atol=1)
    assert head.transform(x[:0]).shape == (0, 64)
    assert acoustic.search(output[11:25], {7: output}, min_score=0.99)[0][:3] == pytest.approx(
        (7, 11 * acoustic.STEP, 25 * acoustic.STEP)
    )


def test_distillation_fits_normalized_coordinates_before_rounding():
    rng = np.random.default_rng(20)
    # Small-rank synthetic speech so the held-out examples are identifiable.
    basis = rng.standard_normal((12, 768), dtype=np.float32)
    vectors = rng.standard_normal((100, 12), dtype=np.float32)
    x = acoustic._normalize(vectors) @ basis
    y = acoustic._normalize(vectors @ rng.standard_normal((12, 64), dtype=np.float32))
    head = fit([x[:45], x[45:85]], y[:85])
    predicted = acoustic._normalize(head.transform(x[85:]))
    assert np.mean(np.sum(predicted * y[85:], axis=1)) > 0.98


def test_three_tap_projection_uses_same_recording_at_edges():
    weights = np.zeros((3, 768, 64), np.float32)
    weights[0, :64] = np.eye(64)
    weights[1, :64] = np.eye(64) * 2
    weights[2, :64] = np.eye(64) * 3
    head = student.ExitHead(weights, np.zeros(64, np.float32))
    x = np.random.default_rng(10).standard_normal((4, 768), dtype=np.float32)
    normalized = acoustic._normalize(x)[:, :64]
    for n in (1, 4):
        pad = np.pad(normalized[:n], ((1, 1), (0, 0)), mode="edge")
        expected = acoustic._normalize(pad[:-2] + 2 * pad[1:-1] + 3 * pad[2:])
        np.testing.assert_array_equal(
            head.transform(x[:n]), np.clip(np.rint(expected * 256), -127, 127).astype(np.int8)
        )


def test_incompatible_head_and_hidden_width_are_rejected(tmp_path):
    with pytest.raises(ValueError, match="states"):
        student.load().transform(np.zeros((10, 64), np.float32))
    for weight in (np.zeros((1, 512, 64)), np.full((1, 768, 64), np.nan)):
        path = tmp_path / "invalid.npz"
        np.savez(path, weight=weight, bias=np.zeros(64))
        with pytest.raises(ValueError, match="projection"):
            student.load(path)
