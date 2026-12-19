import numpy as np
import pytest

from audiogrep import acoustic
from benchmarks import ann_scale as scale


def test_seeded_background_has_independent_unit_directions():
    rng = np.random.default_rng(42)
    first = scale.background(rng, 1000)
    assert first.shape == (1000, 64) and first.dtype == np.int8
    assert np.all(np.abs(np.linalg.norm(first.astype(float), axis=1) - 256) < 2)
    assert len(np.unique(first, axis=0)) == 1000
    assert np.array_equal(first, scale.background(np.random.default_rng(42), 1000))
    assert not np.array_equal(first, scale.background(rng, 1000))


def test_ann_scale_indexes_every_frame_and_recovers_planted_spans(monkeypatch):
    monkeypatch.setattr(scale, "PER_HOUR", 1200)
    data = scale.background(np.random.default_rng(1), 100)
    data[10] = 0  # Silence in real context must not reduce the synthetic frame count.
    probe = scale.Probe(
        "example",
        "en_us",
        np.zeros(1),
        data[20:30],
        [dict(file=3, start=20 * scale.STEP, end=30 * scale.STEP)],
    )
    index, archive, targets, exact, span, stats = scale.build(
        2, 8, 4, 15, False, {3: data}, [probe]
    )
    assert index.ntotal == 2400
    assert stats["archive_bytes"] == 2400 * 64
    assert targets[0][0]["file"] == span["file"] == 2
    assert not np.array_equal(archive[1], archive[2])
    assert scale.matched_ranks([span], acoustic.lookup(exact, index, archive)) == [1]
    true_hits = acoustic.lookup(probe.vectors, index, archive)
    assert scale.matched_ranks(targets[0], true_hits) == [1]
    assert scale.frame_search(index, [probe], targets, 2)["queries_with_any_target_frame"] == 1


def test_metrics_ignore_warmups_and_count_each_occurrence_once():
    probes = [scale.Probe(str(i), "en_us", np.zeros(1), np.zeros((8, 64)), []) for i in range(4)]
    targets = [[dict(file=5, start=1, end=2)] for _ in probes]
    calls = []

    def lookup(probe):
        calls.append(probe.term)
        return [(8, 1, 2, 0.9), (5, 1, 2, 0.8), (5, 1.1, 1.9, 0.7)]

    result = scale.evaluate(probes, targets, lookup, 1234)
    assert calls[:2] == ["0", "1"]
    assert sorted(calls[2:]) == ["0", "1", "2", "3"]
    assert result["queries"] == result["targets"] == result["matched"] == 4
    assert result["top1_queries"] == 0
    assert result["recall_at_20"] == 1
    assert result["precision_at_20"] == pytest.approx(1 / 3)
    assert result["p50_ms"] <= result["p95_ms"] <= result["max_ms"]
