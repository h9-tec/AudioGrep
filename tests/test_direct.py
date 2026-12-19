"""Direct searching must preserve global times, including at overlap boundaries."""

from contextlib import contextmanager
from pathlib import Path

import numpy as np
import pytest

from audiogrep import acoustic, direct, media
from audiogrep.cohere import HOP


class FakeModel:
    def __init__(self, frames, device):
        self.frames = frames
        self.device = device
        self.batches = []

    def encode_fast(self, batch):
        self.batches.append(len(batch))
        return [
            self.frames[int(samples[0]) - 1 : int(samples[0]) - 1 + (len(samples) + HOP - 1) // HOP]
            for samples in batch
        ]


def fixture(monkeypatch, device="cpu", silence=False, n=1000):
    frames = np.random.default_rng(2).integers(-100, 100, (n, 64), dtype=np.int8)
    query = frames[156:170].copy()
    frames[356:370] = query
    frames[707:721] = query
    frames[-14:] = query

    @contextmanager
    def decoded(_):
        def chunks():
            for offset in range(0, n * HOP, media.STEP):
                length = min(n * HOP - offset, media.WINDOW)
                # Encode the frame offset in the waveform for the fake model.
                data = np.full(length, 0 if silence else (offset // HOP) + 1, dtype=np.float32)
                last = offset + length == n * HOP
                yield offset, data, last
                if last:
                    break

        yield chunks()

    monkeypatch.setattr(media, "decoded", decoded)
    monkeypatch.setenv("AUDIOGREP_BATCH", "8")
    return FakeModel(frames, device), query


def flatten(batches):
    return sorted((start, end) for _, hits in batches for start, end, _ in hits)


@pytest.mark.parametrize("device,counts", [("cpu", [1, 1, 1]), ("cuda", [1, 2])])
def test_seams_cache_and_absolute_hits(monkeypatch, tmp_path, device, counts):
    model, query = fixture(monkeypatch, device)
    cache = tmp_path / "audio.bin"
    stream = direct.spoken(model, Path("unused"), query, 0.95, lambda: False, cache=cache)
    first = next(stream)
    assert first[0] == pytest.approx(29.04)
    assert model.batches == [1] and not cache.exists()
    batches = [first, *stream]
    assert model.batches == counts
    assert batches[-1][0] == pytest.approx(80)
    expected = np.array([[156, 170], [356, 370], [707, 721], [986, 1000]]) * acoustic.STEP
    np.testing.assert_allclose(flatten(batches), expected)
    assert cache.read_bytes() == model.frames.tobytes()

    # Reuse a raw frame cache while the original file and model are unavailable.
    monkeypatch.setattr(acoustic, "SHARD_FRAMES", 363)
    monkeypatch.setattr(media, "decoded", lambda _: pytest.fail("unexpected decode"))
    cached = list(direct.spoken(None, Path("unused"), query, 0.95, lambda: False, cache=cache))
    np.testing.assert_allclose(flatten(cached), expected)


def test_cancel_does_not_publish_partial_cache(monkeypatch, tmp_path):
    model, query = fixture(monkeypatch)
    cache = tmp_path / "temporary.bin"
    stopped = False
    stream = direct.spoken(model, Path("unused"), query, 0.9, lambda: stopped, cache=cache)
    next(stream)
    stopped = True
    assert list(stream) == []
    assert not list(tmp_path.iterdir())
    assert model.batches == [1]


def test_silence_skips_encoding(monkeypatch, tmp_path):
    model, query = fixture(monkeypatch, silence=True)
    cache = tmp_path / "silent.bin"
    result = list(direct.spoken(model, Path("unused"), query, 0.5, lambda: False, cache=cache))
    assert result[-1][0] == pytest.approx(80)
    assert not flatten(result)
    assert not model.batches
    assert cache.read_bytes() == bytes(1000 * 64)


def test_cache_replaces_partial_and_never_commits_on_close(monkeypatch, tmp_path):
    model, query = fixture(monkeypatch)
    cache = tmp_path / "bad.bin"
    cache.write_bytes(b"incomplete")
    stream = direct.spoken(model, Path("unused"), query, 0.95, lambda: False, cache=cache)
    next(stream)
    stream.close()
    assert cache.read_bytes() == b"incomplete"
    assert list(tmp_path.iterdir()) == [cache]
    list(direct.spoken(model, Path("unused"), query, 0.95, lambda: False, cache=cache))
    assert cache.read_bytes() == model.frames.tobytes()
