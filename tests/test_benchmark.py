from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from benchmarks.corpus import PCA_COUNT, RATE, choose_terms, concatenate, split_archive
from benchmarks.labels import locate, make_probes
from benchmarks.metrics import assignments, calibrate, metrics, summarize


def test_split_no_archive_or_pca_leakage():
    rows = [{"name": f"{n}.wav", "frames": RATE * 10} for n in range(2200)]

    def names(split):
        return {r["name"] for r in split_archive(rows, split)}

    pca = {r["name"] for r in rows[:PCA_COUNT]}
    assert not pca.intersection(names("calibration") | names("full"))
    assert not names("calibration").intersection(names("full"))
    assert names("smoke") < names("calibration")
    assert len(names("full")) * 10 >= 18000


def test_negative_and_held_out_terms_are_selected_without_model_output():
    data = [{"text": "لغة الإنترنت والانترنت الإنترنت", "name": "ref", "frames": RATE}]
    queries = [
        {"text": "نتحدث عن الإنترنت", "name": "dev", "frames": RATE},
        {"text": "الكتابات", "name": "dev2", "frames": RATE},
    ]
    present, missing = choose_terms(data, queries, 1, 1)
    assert present["term"] == "الانترنت"
    assert [hit["token"] for hit in present["occurrences"]] == [1, 3]
    assert missing["occurrences"] == []
    with pytest.raises(ValueError):
        choose_terms(data, queries, 1, 1, exclude={"الانترنت"})


def test_locate_disambiguates_repeated_target_and_track_offset():
    row = {"text": "Now Kuwait in Kuwait", "offset": 123.4}
    aligned = [("Kuwait", 1.0, 1.4), ("in", 1.5, 1.8), ("Kuwait", 2.0, 2.4)]
    occurrence = locate("kuwait", row, 3, aligned, "track.wav")
    assert occurrence == {"file": "track.wav", "start": 125.4, "end": 125.8, "verified": False}
    assert locate("kuwait", row, 3, aligned[:2], "track.wav")["start"] is None


def test_assign_once_and_require_local_overlap():
    truth = [{"start": 5.0, "end": 6.0, "file": "a"}]
    hits = [
        {"start": 5.0, "end": 6.0, "file": "b"},
        {"start": 1.0, "end": 10.0, "file": "a"},
        {"start": 5.5, "end": 6.25, "file": "a"},
        {"start": 5.0, "end": 6.0, "file": "a"},
    ]
    assert assignments(truth, hits) == {0: 2}


def test_metrics_count_absent_false_alarms_and_recovered_misses():
    ref = {"start": 0.3, "end": 1.0, "file": "ref"}
    hit = ref | {"score": 0.8}
    wrong = ref | {"score": 0.6, "file": "other"}
    records = [
        {"language": "ar_eg", "truth": [ref], "hits": {"audio": [hit, wrong], "transcript": []}},
        {"language": "en_us", "truth": [], "hits": {"audio": [wrong], "transcript": []}},
    ]
    both = summarize(records, 1.0)
    d = both["overall"]["audio"]
    assert d["precision"] == 1 / 3
    assert d["recall"] == 1
    assert d["false_absent"] == 1
    assert d["transcript_misses"] == d["recovered"] == 1
    assert d["false_alarms_per_query_hour"] == 1.0
    assert both["en_us"]["transcript"]["recall"] is None
    assert calibrate(records, "audio", 1.0) == 0.8
    assert metrics(records, "audio", 1.0, 0.8)["precision"] == 1
    assert calibrate(records, "transcript", 1.0) is None


def test_materialized_probe_uses_real_wave_boundaries_and_refuses_bad_labels(tmp_path: Path):
    rows = [{"name": f"{n}.wav", "frames": RATE} for n in range(2)]
    for r in rows:
        sf.write(tmp_path / ("ar_eg_" + r["name"]), np.ones(RATE), RATE)
    concatenate(tmp_path / "media", "ar_eg", rows, tmp_path)
    assert rows[1]["offset"] == 1.0
    (tmp_path / "sources").mkdir()
    (tmp_path / "ar_eg_0.wav").rename(tmp_path / "sources" / "ar_eg_0.wav")
    q = {
        "probe": {"file": "sources/ar_eg_0.wav", "start": 0.4, "end": 0.5, "verified": False},
        "truth": [],
        "language": "ar_eg",
        "term": "ثقافة",
    }
    make_probes(tmp_path, [q])
    assert sf.info(q["path"]).duration >= 0.3
    q["probe"]["start"] = None
    with pytest.raises(ValueError, match="labels.json"):
        make_probes(tmp_path, [q])


def test_human_review_sheet_escapes_inline_content(tmp_path: Path):
    import json

    from benchmarks.review import render

    payload = [{"term": "</script><b>", "probe": {}, "truth": []}]
    (tmp_path / "labels.json").write_text(json.dumps(payload))
    page = render(tmp_path).read_text()
    assert "__LABELS__" not in page
    assert "</script><b>" not in page
    assert "Download labels" in page


def test_invalid_query_path_cannot_escape_sources(tmp_path: Path):
    from benchmarks.labels import validate_labels

    row = {"term": "مثال", "language": "ar_en", "probe": {"file": "../clip.wav"}, "truth": []}
    with pytest.raises(ValueError, match="media path"):
        validate_labels(tmp_path, [row])
    with pytest.raises(ValueError, match="language or term"):
        validate_labels(tmp_path, [row | {"term": "../../foo"}])


def test_supplemental_mixed_phrase_uses_supplied_labels_without_alignment(tmp_path: Path):
    import json

    from benchmarks.labels import label

    for directory in ("media", "sources"):
        (tmp_path / directory).mkdir()
        sf.write(tmp_path / directory / "example.wav", np.ones(RATE), RATE)
    timing = {"start": 0.2, "end": 0.8, "verified": True}
    submitted = {
        "term": "تحديث Kubernetes",
        "language": "ar_en",
        "probe": {**timing, "file": "sources/example.wav"},
        "truth": [{**timing, "file": "example.wav"}],
    }
    (tmp_path / "labels.json").write_text(json.dumps([submitted]))
    labels = label(tmp_path, model=None)
    assert labels == [submitted]
    make_probes(tmp_path, labels)
    assert sf.info(labels[0]["path"]).duration == pytest.approx(0.68)
    labels[0]["truth"][0]["end"] = 1.5
    with pytest.raises(ValueError, match="manually"):
        make_probes(tmp_path, labels)


def test_production_channels_run_warmup_once_and_omit_transcript_content():
    from benchmarks.run import query_runs

    class Fake:
        calls = []

        def search_text(self, q, *, limit, ctc=False, transcript=True, fuzzy=False):
            self.calls.append((q, ctc, transcript, fuzzy))
            return []

        def search_audio(self, path, *, limit, hybrid=True):
            self.calls.append((path, limit, hybrid))
            return [
                {"file": "track.wav", "start": 0.2, "end": 0.9, "score": 0.7, "text": "private"}
            ]

    engine = Fake()
    source = {"term": "test", "language": "en_us", "path": "query.wav", "truth": []}
    records = query_runs(engine, [source])
    assert (
        engine.calls
        == [
            ("test", False, True, True),
            ("test", False, True, False),
            ("test", True, False, False),
            ("test", True, True, True),
            ("query.wav", 20, False),
            ("query.wav", 20, True),
        ]
        * 2
    )
    assert len(records) == 1 and len(records[0]["ms"]) == 6
    assert "text" not in records[0]["hits"]["audio"][0]


def test_scale_reaches_final_shard(monkeypatch):
    from benchmarks import scale

    monkeypatch.setattr(scale, "STEP", 0.8)
    import audiogrep.acoustic

    monkeypatch.setattr(audiogrep.acoustic, "STEP", 0.8)
    stats = scale.measure(hours=3, shard_hours=2, repeats=1)
    assert stats["embedding_bytes"] == 4500 * 3 * 64
    assert stats["timings_s"][0] > 0
