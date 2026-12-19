from benchmarks.confirmation import select


def test_confirmation_excludes_seen_prompts_and_terms_and_never_reuses_a_source():
    archive = [{"name": "archive.wav", "text": "previous denied california canadian egyptian"}]
    pool = [
        {"name": "1.wav", "prompt": "old", "frames": 16000, "text": "denied"},
        {"name": "2.wav", "prompt": "new", "frames": 16000, "text": "previous"},
        {"name": "3.wav", "prompt": "shared", "frames": 16000, "text": "california canadian"},
        {"name": "short.wav", "prompt": "other", "frames": 3000, "text": "egyptian"},
        {"name": "4.wav", "prompt": "other", "frames": 16000, "text": "egyptian"},
        {"name": "5.wav", "prompt": "negative", "frames": 16000, "text": "californians"},
    ]
    queries = select(archive, pool, {"previous"}, {"old"}, count=2, absent=1)
    assert [q["term"] for q in queries] == ["california", "egyptian", "californians"]
    assert len({q["source"]["prompt"] for q in queries}) == 3
    assert queries[1]["source"]["name"] == "4.wav"
    assert len(queries[-1]["occurrences"]) == 0


def test_confirmation_scores_only_a_temporary_snapshot(tmp_path, monkeypatch):
    import json

    from audiogrep import engine
    from benchmarks import confirmation

    media = tmp_path / "full" / "media"
    media.mkdir(parents=True)
    track = media / "track.wav"
    track.touch()
    folder = tmp_path / "confirmation"
    folder.mkdir()
    (folder / "media").symlink_to(media, target_is_directory=True)
    source = tmp_path / "full-index"
    source.mkdir()
    marker = source / "snapshot-marker"
    marker.write_text("original")
    labels = [{"probe": {"verified": False}, "truth": []}] * 76
    (folder / "labels.json").write_text(json.dumps(labels))

    class FakeEngine:
        def __init__(self, data_dir, model):
            assert data_dir != source
            (data_dir / marker.name).write_text("copy")

        def files(self):
            return [{"path": str(track), "status": "ready", "duration": 36000}]

    monkeypatch.setattr(engine, "Engine", FakeEngine)
    monkeypatch.setattr(confirmation, "make_probes", lambda folder, labels: None)
    monkeypatch.setattr(confirmation, "query_runs", lambda engine, labels: [])
    monkeypatch.setattr(confirmation, "summarize", lambda records, hours: {"overall": {}})
    confirmation.score(tmp_path, tmp_path, False)
    assert marker.read_text() == "original"
    assert json.loads((tmp_path / "confirmation.json").read_text())["duration_h"] == 10
