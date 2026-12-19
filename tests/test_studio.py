"""End-to-end storage/API/FFmpeg tests. Replace only the model, keep audio real."""

import os
import subprocess
import threading
import time

import numpy as np
import pytest
import soundfile as sf
from fastapi.testclient import TestClient

from audiogrep import media, text
from audiogrep.api import create_app
from audiogrep.engine import FRAME, Cancelled, Engine


class FixtureModel:
    version = "fixture-v1"
    available = True
    device = "cpu"
    count = 0

    def encode(self, samples, *, transcribe=True):
        self.count += 1
        length = (len(samples) + 1279) // 1280
        words = [("أَهْلاً،", 0.04, 0.4), ("Kubernetes", 0.41, 0.89), ("٢٠٢٦", 0.9, 0.99)]
        if len(samples) > 470000:
            words.append(("overlap", 28.9, 29.18))
        rng = np.random.default_rng(4)
        return (
            words if transcribe else [],
            rng.integers(-64, 65, (length, 64), dtype=np.int8),
            None,
            None,
        )


def tone(file, duration=2):
    sf.write(file, 0.3 * np.sin(2 * np.pi * 220 * np.arange(int(duration * 16000)) / 16000), 16000)


@pytest.fixture
def setup(tmp_path):
    root = tmp_path / "recordings"
    root.mkdir()
    tone(root / "hello.wav")
    return Engine(tmp_path / "index", FixtureModel()), root


@pytest.fixture
def client(setup):
    with TestClient(create_app(setup[0]), base_url="http://127.0.0.1") as client:
        yield client


def test_bilingual_search_reload_and_remove(setup):
    e, folder = setup
    assert e.index(folder) == dict(folder_id=1, indexed=1, errors=[])
    assert e.index(folder)["indexed"] == 0
    assert e.model.count == 1
    reloaded = Engine(e.data, FixtureModel())
    match = reloaded.search_text("اهــلا kubernetes 2026")[0]
    assert (match["start"], match["end"]) == (0.04, 0.99)
    assert match["text"] == "أَهْلاً، Kubernetes ٢٠٢٦"
    assert reloaded.search_text("Kubernets") == []
    assert reloaded.search_text("Kubernets", fuzzy=True)[0]["matched_by"] == ["fuzzy"]
    assert reloaded.search_text("satellite") == []
    assert reloaded.search_text("kubernetes", file_id=22) == []
    with pytest.raises(ValueError):
        reloaded.search_text("…")
    assert reloaded.model.count == 0
    e.remove(1)
    assert (folder / "hello.wav").is_file()
    assert not e.folders() and not e.files() and not list(e.data.rglob("*.bin"))
    assert not e.search_text("kubernetes")


def test_index_refresh_invalidation_and_bad_media(setup, tmp_path):
    e, folder = setup
    (folder / "broken.mp3").write_bytes(b"broken")
    tone(tmp_path / "outside.wav")
    (folder / "linked.wav").symlink_to(tmp_path / "outside.wav")
    result = e.index(folder)
    assert len(result["errors"]) == 1 and len(e.files()) == 2
    tone(folder / "hello.wav", 3)
    assert e.files()[1]["status"] == "pending"
    assert not e.search_text("kubernetes")
    e.index(folder)
    assert e.files()[1]["duration"] == 3
    model = FixtureModel()
    model.version = "fixture-v2"
    e = Engine(e.data, model)
    assert not e.search_text("kubernetes")
    assert e.index(folder)["indexed"] == 1
    (folder / "hello.wav").rename(folder / "renamed.wav")
    e.index(folder)
    assert len(e.search_text("2026")) == 1
    assert e.files()[1]["status"] == "missing"
    with pytest.raises(ValueError):
        e.index(folder.parent)


@pytest.mark.parametrize("seconds", [30, 30.005, 58, 58.5, 60.128])
def test_absolute_times_and_overlap(setup, seconds):
    e, folder = setup
    tone(folder / "hello.wav", seconds)
    assert e.index(folder)["errors"] == []
    frames = next(e.data.rglob("*.bin")).stat().st_size // FRAME.itemsize
    assert frames == (int(seconds * 16000) + 1279) // 1280
    assert e.search_text("overlap")[0]["start"] == 28.9


def test_interrupt_then_resume(setup):
    e, folder = setup
    tone(folder / "hello.wav", 61)
    cancel = threading.Event()

    def progress(name, *_):
        if "28 /" in name:
            cancel.set()

    with pytest.raises(Cancelled):
        e.index(folder, cancel=cancel, progress=progress)
    assert e.files()[0]["status"] == "pending"
    assert not e.search_text("2026")
    assert e.index(folder)["indexed"] == 1
    assert e.model.count == 3
    assert not list(e.data.rglob("*.npz"))


def test_silence_and_audio_duration(setup):
    e, root = setup
    sf.write(root / "hello.wav", np.zeros(16000), 16000)
    e.index(root)
    assert e.model.count == 0
    assert not e.search_text("hello")
    with pytest.raises(ValueError, match="audible"):
        e.search_audio(root / "hello.wav")
    tone(root / "hello.wav", 8.4)
    with pytest.raises(ValueError, match="8 seconds"):
        media.query_samples(root / "hello.wav")


def test_strict_local_server(client, setup):
    assert client.get("/api/library", headers={"Host": "unrelated.example"}).status_code == 400
    assert (
        client.post(
            "/api/library/import",
            headers={"Origin": "https://example.org"},
            json={"path": str(setup[1])},
        ).status_code
        == 403
    )
    assert client.get("/api/media/1000").status_code == 404
    assert client.post("/api/search/text", json={"query": "?"}).status_code == 400
    assert client.get("/api/library").json()["files"] == []


def test_spoken_search_requires_evidence_and_preserves_transcript_misses(setup, monkeypatch):
    from audiogrep import acoustic

    e, folder = setup
    e.index(folder)
    file = folder / "hello.wav"
    query = np.ones((6, 64), dtype=np.int8)
    monkeypatch.setattr(
        e.model, "encode_query", lambda _: (["2026", "Kubernetes", ""], query), raising=False
    )
    proposals = [(1, 0.4, 0.88, 0.51), (1, 1.1, 1.6, 0.74), (1, 1.7, 1.9, 0.46)]
    monkeypatch.setattr(acoustic, "search", lambda *a, **k: proposals)
    results = e.search_audio(file)
    assert [h["matched_by"] for h in results] == [["transcript", "acoustic"], ["acoustic"]]
    assert [h["start"] for h in results] == [0.41, 1.1]
    assert len(e.search_audio(file, min_score=0.43)) == 3
    proposals.clear()
    assert not e.search_audio(file)


def test_import_search_and_export_over_http(client, setup, tmp_path):
    e, folder = setup
    job = client.post("/api/library/import", json={"path": str(folder)}).json()
    for _ in range(80):
        status = client.get("/api/jobs/" + job["id"]).json()
        if status["status"] != "running":
            break
        time.sleep(0.05)
    assert status["status"] == "done", status
    f = client.get("/api/library").json()["files"][0]
    assert f["status"] == "ready"
    assert client.post("/api/search/text", json={"query": "كثيرا"}).json() == {"results": []}
    typo = {"query": "Kubernets"}
    assert not client.post("/api/search/text", json=typo).json()["results"]
    fuzzy = client.post("/api/search/text", json={**typo, "broad": True}).json()["results"]
    assert fuzzy[0]["matched_by"] == ["fuzzy"]
    assert (
        client.post("/api/search/text", json={"query": "kubernetes"}).json()["results"][0][
            "file_id"
        ]
        == f["id"]
    )
    assert (
        client.get("/api/media/1", headers={"Range": "bytes=10-29"}).content
        == (folder / "hello.wav").read_bytes()[10:30]
    )
    assert len(client.get("/api/waveform/1").json()["peaks"]) == 200
    clip = tmp_path / "clip.wav"
    tone(clip, 1)
    upload = client.post("/api/search/audio", files={"audio": ("example.webm", clip.read_bytes())})
    assert upload.json()["results"][0]["matched_by"] == ["acoustic"]
    for fmt in ["mp3", "wav"]:
        out = client.post("/api/clips/export", json=dict(file_id=1, start=0.2, end=1.4, format=fmt))
        assert out.status_code == 200
        path = tmp_path / f"clip.{fmt}"
        path.write_bytes(out.content)
        assert media.probe(path)["duration"] == pytest.approx(1.2, abs=0.1)
        assert "attachment" in out.headers["content-disposition"]
    for start, end, fmt in [(0.8, 0.2, "wav"), (0, 2.1, "mp3"), (0, 1, "mp4")]:
        assert (
            client.post(
                "/api/clips/export", json=dict(file_id=1, start=start, end=end, format=fmt)
            ).status_code
            == 400
        )
    assert client.delete("/api/library/1").status_code == 204
    assert client.get("/api/media/1").status_code == 404
    assert os.path.exists(f["path"])


def test_video_export_and_playback_proxy(client, setup, tmp_path):
    engine, folder = setup
    video = folder / "example.mkv"
    subprocess.run(
        [
            "ffmpeg",
            "-nostdin",
            "-loglevel",
            "error",
            "-f",
            "lavfi",
            "-i",
            "color=c=blue:size=160x90:duration=2:rate=25",
            "-i",
            str(folder / "hello.wav"),
            "-c:v",
            "libx264",
            "-c:a",
            "aac",
            str(video),
        ],
        check=True,
    )
    assert engine.index(folder)["errors"] == []
    assert client.get("/api/media/1").headers["content-type"] == "video/mp4"
    reply = client.post(
        "/api/clips/export", json=dict(file_id=1, start=0.32, end=1.04, format="mp4")
    )
    output = tmp_path / "video.mp4"
    assert reply.status_code == 200
    output.write_bytes(reply.content)
    meta = media.probe(output)
    assert meta["duration"] == pytest.approx(0.72, abs=0.045)
    assert meta["audio_codec"] == "aac" and meta["video_codec"] == "h264"


def test_rank_merging():
    channels = {
        "transcript": [(1, 0.4, 0.9, 1.0)],
        "ctc": [(1, 0.39, 1.0, 0.8), (2, 0.1, 1.0, 0.95)],
    }
    hits = list(text.fuse(channels, limit=3))
    assert len(hits) == 2
    assert hits[0]["matched_by"] == ["transcript", "ctc"]


def test_spoken_boundary_discards_long_transcript_pause():
    channels = {
        "transcript": [(1, 10.0, 12.4, 1.0), (2, 10.0, 10.63, 1.0), (3, 10.0, 12.4, 1.0)],
        "acoustic": [(1, 9.96, 10.68, 0.72), (2, 9.96, 10.68, 0.72), (3, 9.96, 10.68, 0.41)],
    }
    hits = {h["file_id"]: h for h in text.fuse(channels, 5)}
    assert (hits[1]["start"], hits[1]["end"]) == (9.96, 10.68)
    assert hits[1]["matched_by"] == ["transcript", "acoustic"]
    assert hits[2]["end"] == 10.63
    assert hits[3]["end"] == 12.4


def test_demo_audio_is_local_and_explicit(client, setup):
    from audiogrep.engine import examples_dir

    engine, folder = setup
    engine.index(folder)
    assert not client.get("/api/library").json()["folders"][0].get("demo")
    clip = client.get("/api/examples/casa-branca")
    assert clip.status_code == 200
    assert clip.content == (examples_dir() / "Queries" / "Casa-Branca.flac").read_bytes()
    assert clip.headers["content-type"] == "audio/flac"
    assert client.get("/api/examples/other").status_code == 404
    with engine.db() as db:
        db.execute("INSERT INTO folders(path) VALUES (?)", (str(examples_dir() / "Recordings"),))
    assert sum(f.get("demo", False) for f in client.get("/api/library").json()["folders"]) == 1


def test_spoken_retry_reuses_only_original_candidates(setup, monkeypatch):
    from audiogrep import acoustic

    e, folder = setup
    e.index(folder)
    lengths = []

    def encode(samples):
        lengths.append(len(samples))
        return (["Kubernetes"] if len(lengths) == 2 else ["noise"]), np.ones((5, 64), np.int8)

    monkeypatch.setattr(e.model, "encode_query", encode, raising=False)
    monkeypatch.setattr(acoustic, "search", lambda *a, **k: [(1, 0.4, 0.88, 0.51)])
    assert e.search_audio(folder / "hello.wav")[0]["matched_by"] == ["transcript", "acoustic"]
    assert lengths == [32000, 30720]
