"""Exercise live searches at deterministic points inside a real FFmpeg import."""

import threading
import time

import numpy as np
import pytest
import soundfile as sf
from fastapi.testclient import TestClient

from audiogrep.api import create_app
from audiogrep.engine import Engine


class GateModel:
    """Hold the worker inside a batch until the test has inspected its earlier work."""

    device = "cpu"
    version = "stream-test"
    available = True

    def __init__(self, pause=2):
        self.count = self.fast_count = 0
        self.entered = threading.Event()
        self.release = threading.Event()
        self.pause = pause

    def encode_fast(self, batch):
        self.fast_count += 1
        return [
            np.random.default_rng(73).integers(
                -64, 65, ((len(x) + 1279) // 1280, 64), dtype=np.int8
            )
            for x in batch
        ]

    def encode(self, x, **kwargs):
        self.count += 1
        if self.count == self.pause:
            self.entered.set()
            assert self.release.wait(15)
        return [("copper", 0.18, 0.6)], self.encode_fast([x])[0], None, None


def tone(path, seconds):
    sf.write(path, 0.25 * np.sin(np.arange(16000 * seconds) * 0.1), 16000)


def until(client, url, condition):
    deadline = time.monotonic() + 10
    while time.monotonic() < deadline:
        response = client.get(url)
        assert response.status_code == 200, response.text
        reply = response.json()
        assert not reply.get("error"), reply
        if condition(reply):
            return reply
        time.sleep(0.01)
    pytest.fail(f"Timeout on {url}: {reply}")


@pytest.fixture
def harness(tmp_path):
    folder = tmp_path / "Recordings"
    folder.mkdir()
    tone(folder / "first.wav", 90)
    tone(folder / "last.wav", 2)
    model = GateModel()
    engine = Engine(tmp_path / "db", model)
    with TestClient(create_app(engine), base_url="http://127.0.0.1") as client:
        try:
            yield client, folder, engine, model
        finally:
            model.release.set()


def start(client, folder):
    job = client.post("/api/library/import", json={"path": str(folder)}).json()
    assert job["folder_id"] == 1
    return "/api/jobs/" + job["id"]


def typed(client, query, **scope):
    r = client.post("/api/search/text", json={"query": query, **scope}).json()
    assert r["results"] == []
    return "/api/search/live/" + r["live_id"]


def test_live_result_before_first_file_finishes_and_afterwards(harness):
    client, folder, engine, model = harness
    job = start(client, folder)
    url = typed(client, "copper", folder_id=1)
    assert model.entered.wait(5)
    page = until(client, url, lambda r: r["results"])
    assert not page["done"] and page["results"][0]["start"] == 0.18
    assert client.get(job).json()["completed"] == 0
    record = client.get("/api/library").json()["files"][0]
    assert record["status"] == "indexing" and 0 < record["searched_seconds"] < record["duration"]
    assert not engine.search_text("copper")
    assert client.get("/api/media/1", headers={"Range": "bytes=0-20"}).status_code == 206
    assert client.post(
        "/api/clips/export", json={"file_id": 1, "start": 0.18, "end": 0.6, "format": "wav"}
    ).content.startswith(b"RIFF")
    model.release.set()
    final = until(client, url, lambda r: r["done"])
    assert final["results"] == engine.search_text("copper")
    assert len(final["results"]) == 5
    assert client.delete(url).status_code == 204
    assert client.get(url).status_code == 404


def test_priority_preempts_long_file_without_reencoding(harness):
    client, folder, engine, model = harness
    job = start(client, folder)
    assert model.entered.wait(5)
    url = typed(client, "copper", file_id=2)
    assert client.post(job + "/priority", json={"file_id": 999}).status_code == 400
    assert client.post(job + "/priority", json={"file_id": 2}).json()["priority_file_id"] == 2
    assert not client.get(url).json()["results"]
    model.release.set()
    assert until(client, url, lambda r: r["done"])["results"][0]["file_id"] == 2
    assert until(client, job, lambda j: j["status"] == "done")["priority_file_id"] is None
    assert model.count == 5
    assert all(f["status"] == "ready" for f in engine.files())


def test_captions_visible_while_loading_and_invalidated(harness):
    client, folder, engine, model = harness
    model.pause = 1
    cap = folder / "last.en.srt"
    cap.write_text("1\n00:00:00,080 --> 00:00:01,800\nhello تمارا\n")
    job = start(client, folder)
    url = typed(client, "تمارا")
    assert model.entered.wait(5)
    hit = until(client, url, lambda r: r["results"])["results"][0]
    assert hit["file_id"] == 2 and hit["matched_by"] == ["captions"]
    assert client.get("/api/library").json()["files"][1]["captions"]
    model.release.set()
    until(client, job, lambda r: r["status"] == "done")
    assert engine.search_text("تمارا")[0]["matched_by"] == ["captions"]
    cap.write_text("1\n00:00:00,080 --> 00:00:01,800\nreplacement\n")
    assert engine.search_text("تمارا") == []
    assert engine.index(folder)["indexed"] == 0
    assert engine.search_text("replacement")
    cap.unlink()
    assert engine.index(folder)["indexed"] == 0
    assert not engine.search_text("replacement")


def test_spoken_direct_cache_while_writer_is_busy(harness, tmp_path):
    client, folder, engine, model = harness
    model.pause = 1
    probe = tmp_path / "query.wav"
    tone(probe, 1)
    job = start(client, folder)
    assert model.entered.wait(5)

    def spoken():
        page = client.post(
            "/api/search/audio",
            files={"audio": ("query.wav", probe.read_bytes())},
            data={"file_id": 2},
        ).json()
        return until(client, "/api/search/live/" + page["live_id"], lambda r: r["done"])

    page = spoken()
    assert page["scanned_files"] == page["total_files"] == 1
    assert page["results"][0]["file"] == "last.wav"
    assert page["results"][0]["matched_by"] == ["acoustic"]
    assert list(engine.data.rglob("*.i8"))
    before = model.fast_count
    assert spoken()["results"] == page["results"]
    assert model.fast_count == before + 1
    model.release.set()
    until(client, job, lambda r: r["status"] == "done")
    assert not list(engine.data.rglob("*.i8"))


def test_release_stale_request_and_cancel(harness):
    client, folder, _, model = harness
    job = start(client, folder)
    assert model.entered.wait(5)
    url = typed(client, "copper")
    assert client.delete(url).status_code == 204
    assert client.get(url).status_code == 404
    later = typed(client, "other")
    client.post(job + "/cancel")
    model.release.set()
    until(client, job, lambda r: r["status"] == "cancelled")
    assert until(client, later, lambda r: r["done"])["results"] == []


def test_explicit_early_exit_is_query_local(harness, tmp_path, monkeypatch):
    client, folder, engine, model = harness
    model.pause = 1
    probe = tmp_path / "query.wav"
    tone(probe, 1)
    start(client, folder)
    assert model.entered.wait(5)
    calls = []

    class Scanner:
        device = "cpu"

        def __init__(self, teacher, samples):
            self.features = teacher.encode_fast([samples])[0]

        def encode_fast(self, batch):
            calls.append(len(batch))
            return model.encode_fast(batch)

    monkeypatch.setattr("audiogrep.cascade.Cascade", Scanner)
    query = client.post(
        "/api/search/audio",
        files={"audio": ("probe.wav", probe.read_bytes())},
        data={"file_id": 2, "cascade": "true"},
    ).json()
    result = until(client, "/api/search/live/" + query["live_id"], lambda r: r["done"])
    assert result["results"] and calls == [1]
    assert not list(engine.data.rglob("*.i8"))


def test_concurrent_cache_retirement_and_writer_progress(tmp_path):
    from audiogrep.live import Feed

    feed = Feed(1, threading.Event())
    cache = tmp_path / "features"
    cache.mkdir()
    with feed.fast_lane():
        feed.resume_at = 0
        with feed.claim(1, lambda: False):
            feed.retire_cache(1, cache)
            assert cache.is_dir()
            writer = threading.Thread(target=feed.checkpoint, args=(1,))
            writer.start()
            writer.join(1)
            assert not writer.is_alive()
        assert not cache.exists()
