"""Regressions for persisted ANN, direct scans, and conditional-depth inference."""

import os
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from audiogrep import acoustic, media, retrieval
from audiogrep.cascade import Cascade
from audiogrep.cohere import CohereModel
from audiogrep.engine import FRAME
from audiogrep.scan import scan_media


def test_persistent_candidates_and_incremental_replacement(tmp_path, monkeypatch):
    rng = np.random.default_rng(1)
    monkeypatch.setattr(retrieval, "MIN_SECONDS", 0)
    rows = {}

    def add(fid, name):
        x = rng.integers(-90, 90, (450, 64), dtype=np.int8)
        frames = np.zeros(len(x), dtype=FRAME)
        frames["embedding"] = x
        frames.tofile(tmp_path / name)
        rows[fid] = dict(duration=36, storage=name)
        return x

    x = add(10, "a.bin")
    add(20, "b.bin")
    store = retrieval.Retrieval(tmp_path, FRAME)
    assert store.prepare(rows)
    needle = x[190:200]
    hits = store.search(rows, needle, 10, 0.95)
    assert len(hits) == 1
    assert hits[0][:3] == pytest.approx((10, 15.2, 16.0))
    # A second process can reopen without training or scanning the source media.
    second = retrieval.Retrieval(tmp_path, FRAME)
    original = retrieval._sample
    monkeypatch.setattr(retrieval, "_sample", lambda _: pytest.fail("Unexpected retrain"))
    assert second.prepare(rows)
    assert second.search(rows, needle, 10, 0.95) == hits
    add(10, "changed.bin")
    assert second.prepare(rows)
    assert not second.search(rows, needle, 10, 0.95)
    assert second.index.ntotal == 900
    monkeypatch.setattr(retrieval, "_sample", original)
    second.path.write_bytes(b"interrupted write")
    third = retrieval.Retrieval(tmp_path, FRAME)
    assert third.prepare(rows) and third.index.ntotal == 900
    third.clear()
    assert not third.meta.exists() and not third.path.exists()


def test_scan_cli_does_not_create_a_library(tmp_path, monkeypatch, capsys):
    from audiogrep import cli

    wav = tmp_path / "interview.wav"
    sf.write(wav, np.zeros(48000), 16000)
    wav.with_suffix(".srt").write_text("1\n00:00:00,500 --> 00:00:01,500\nأهلا Tamara\n")
    monkeypatch.setenv("AUDIOGREP_HOME", str(tmp_path / "database"))
    monkeypatch.setattr(
        "sys.argv", ["audiogrep-studio", "scan", str(tmp_path), "اهلا tamara", "--json"]
    )
    assert cli.main() == 0
    line = capsys.readouterr().out
    assert "captions" in line and "interview.wav" in line
    assert not (tmp_path / "database").exists()


def test_direct_transcript_stream_skips_later_batches(monkeypatch, tmp_path):
    f = tmp_path / "example.wav"
    sf.write(f, np.ones(16000 * 95) * 0.2, 16000)
    calls = []

    def transcribe(model, batch):
        calls.append(len(batch))
        return [[("مرحبا", 1.1, 1.45), ("هناك", 1.5, 2)]] * len(batch)

    monkeypatch.setattr(CohereModel, "transcribe_batch", transcribe)
    monkeypatch.setattr(CohereModel, "device", "cpu")
    hits = scan_media(f, "مرحبا")
    assert next(hits)["start"] == 1.1
    hits.close()
    assert calls == [1]


def test_vote_keeps_file_and_time_separate():
    files = np.array([[7, 3, 1, -1]] * 6)
    positions = np.column_stack(
        [np.arange(6) + 50, np.arange(6) + 25, [8, 100, 221, 72, 4, 8], [-1] * 6]
    )
    scores = np.array([[0.91, 0.7, 0.8, -np.inf]] * 6)
    votes = list(acoustic._vote(scores, files, positions, 10))
    # One candidate per staggered grid can tie, one frame apart. DTW
    # locates the exact start within the selected region.
    assert votes[0][0] == 7 and abs(votes[0][1] - 50) <= 1
    assert any(fid == 3 and abs(pos - 25) <= 1 for fid, pos in votes[:4])
    assert all(fid > 0 for fid, _ in votes)


def test_gate_never_suppresses_long_examples_or_short_tails():
    class Model:
        layer = 18
        device = "cpu"

        def encode_fast(self, batch, gate):
            gate.select([np.ones((15, 64), np.int8)])
            return [np.ones((15, 64), np.int8)]

    gate = Cascade(Model(), np.zeros(19000))
    assert gate.select([np.zeros((30, 64), np.int8)]) == [0]
    gate.query = np.ones((8, 64), np.float32)
    assert gate.select([np.zeros((12, 64), np.int8), np.zeros((100, 64), np.int8)]) == [0]


@pytest.mark.skipif(not os.getenv("AUDIOGREP_TEST_WAV"), reason="requires cached model")
def test_gate_slices_encoder_and_preserves_kept_rows():
    model = CohereModel()
    x = sf.read(Path(os.environ["AUDIOGREP_TEST_WAV"]), dtype="float32")[0]
    batch = [x[:64000], x[:30000], x[:40000]]
    baseline = model.encode_fast(batch)
    gate = Cascade(model, x[:11000])
    gate.select = lambda batch: [0, 2]
    actual = model.encode_fast(batch, gate=gate)
    assert not actual[1].any()
    for i in [0, 2]:
        assert np.mean(np.abs(actual[i].astype(float) - baseline[i])) < 1.0
    assert len(media.query_samples(Path("examples/Queries/satellite.flac"))) > 0


def test_native_query_bypasses_decoder_and_checks_limits(tmp_path, monkeypatch):
    monkeypatch.setattr(media, "_run", lambda *a, **kw: pytest.fail("Unexpected FFmpeg"))
    for ext in ("wav", "flac"):
        path = tmp_path / ("clip." + ext)
        sf.write(path, np.full(16000, 0.25), 16000, subtype="PCM_16")
        np.testing.assert_array_equal(media.query_samples(path), np.full(16000, 0.25))
        sf.write(path, np.full(16000 * 9, 0.25), 16000, subtype="PCM_16")
        with pytest.raises(ValueError, match="between"):
            media.query_samples(path)


def test_spoken_expansion_bounds_transcript_reads(tmp_path, monkeypatch):
    from audiogrep.engine import Engine

    engine = Engine(tmp_path)
    rows = {fid: {"id": fid} for fid in range(1, 10001)}
    monkeypatch.setattr("audiogrep.text.candidates", lambda db, query: set(rows))
    read = []

    def load(row):
        read.append(row["id"])
        return [("common", 1, 2)]

    monkeypatch.setattr(engine, "_load_words", load)
    hits = [(10000, 1, 2, 0.82)]
    found = engine._spoken_phrases(["common"], hits, rows, {}, limit=3)
    assert [h[0] for h in found] == [1, 2, 3, 10000]
    assert read == [10000, 1, 2, 3]
