import numpy as np
import pytest

from audiogrep import ctc


def synthetic_logits(labels):
    result = np.full((len(labels), 14), -12, dtype=np.float32)
    result[np.arange(len(labels)), labels] = 8
    return result


def test_compact_blank_preservation():
    logits = synthetic_logits([-1, 1, 12, 0, 11, -1])
    ids, scores = ctc.compress(logits)
    assert ids.dtype == np.uint16 and ids.shape == (6, 8)
    assert scores.dtype == np.uint8 and scores.shape == (6, 9)
    assert ids.max() < 13
    assert scores[0, -1] == 0
    assert scores[1, -1] > scores[1, 0]
    assert ids[:, 0].tolist()[1:-1] == [1, 12, 0, 11]
    with pytest.raises(ValueError):
        ctc.compress(np.ones((6, 8)))


def test_dense_and_packed_agree():
    logits = synthetic_logits([-1, 1, 2, 3, -1, 4, -1, 1, 2, 3, 4])
    dense = ctc.search_dense([1, 2, 3], {1: logits})
    sparse = ctc.search([1, 2, 3], {1: ctc.compress(logits)})
    assert len(dense) == len(sparse) == 2
    for i, (a, b) in enumerate(zip(dense, sparse, strict=True)):
        assert a == pytest.approx(b)
        assert a[:3] == pytest.approx((1, 0.08 + i * 0.48, 0.32 + i * 0.48))
        assert 0.9 < a[3] <= 1
    assert ctc.search_dense([5, 6], {1: logits}) == []
    assert ctc.search([5, 6], {1: ctc.compress(logits)}) == []
    assert ctc.search([], {1: ctc.compress(logits)}) == []
    assert ctc.search_dense([1], {1: logits}, limit=0) == []


def test_repeated_class_requires_blank():
    short = synthetic_logits([3, 3, 3])
    valid = synthetic_logits([3, -1, 3])
    assert ctc.search_dense([3, 3], {0: short}) == []
    assert ctc.search([3, 3], {0: ctc.compress(short)}) == []
    assert ctc.search_dense([3, 3], {0: valid})[0][:3] == pytest.approx((0, 0, 0.24))
    assert ctc.search([3, 3], {0: ctc.compress(valid)})[0][:3] == pytest.approx((0, 0, 0.24))
