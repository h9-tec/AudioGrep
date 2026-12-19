import hashlib
import json
import random
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from audiogrep.text import normalize
from benchmarks import realtest


def test_split_groups_all_modalities_and_folded_spellings():
    def fold(s):
        return normalize(s).replace("ة", "ه").replace("ى", "ي")

    for a, b in (("نُقْطَة", "نقطه"), ("MOBILE!", "mobile"), ("على", "علي")):
        bucket = int.from_bytes(hashlib.sha256(fold(a).encode()).digest(), "big") % 100
        assert realtest.split_for(a, fold) == realtest.split_for(b, fold)
        assert realtest.split_for(a, fold) == ("heldout" if bucket < 35 else "dev")


def test_load_original_evaluator_without_writing_into_it(tmp_path):
    (tmp_path / "make_queries.py").write_text("import random\nrandom.seed(42)\nfold=str.lower\n")
    (tmp_path / "evaluate.py").write_text(
        "from make_queries import fold\n"
        "def score(hits, key): return len(key)\n"
        "if __name__ == '__main__': raise AssertionError('main called')\n"
    )
    rng = random.getstate()
    module = sys.modules.get("make_queries")
    source = realtest.load_scorer(tmp_path)
    assert source.fold("Query") == "query"
    assert source.score([], [1]) == 1
    assert rng == random.getstate()
    assert module is sys.modules.get("make_queries")
    assert not (tmp_path / "__pycache__").exists()


def test_voice_uses_frozen_key_and_does_not_expose_private_content():
    calls = []

    def search(path, limit, **opts):
        assert path == Path("private-example.wav")
        assert limit == 20 and opts == {"min_score": 0.59, "hybrid": False}
        return [{"file": "a.wav", "text": "sensitive", "matched_by": ["acoustic"]}]

    def score(hits, key):
        calls.append((len(hits), key))
        return {"targets": len(key)}

    scorer = SimpleNamespace(
        LIMIT=20, score=score, summarize=lambda rows: {"total": sum(r["targets"] for r in rows)}
    )
    q = {
        "query": "private-query",
        "path": "private-example.wav",
        "key": [["b.wav", 3, 4]],
        "kind": "word",
        "source": "B",
    }
    result = realtest.evaluate(
        SimpleNamespace(search_audio=search), scorer, [q], "acoustic", {"a.wav": "A", "b.wav": "B"}
    )
    assert calls == [(1, [("b.wav", 3, 4)]), (1, []), (0, [("b.wav", 3, 4)])]
    assert result["source=B"]["total"] == 1
    assert result["by_archive_source"] == {"A": {"total": 0}, "B": {"total": 1}}
    assert result["hit_channels"] == {"acoustic": 1}
    assert all(s not in json.dumps(result) for s in ("private", "sensitive", ".wav"))


def test_runner_copies_the_index_and_excludes_unrequested_queries(tmp_path, monkeypatch):
    index = tmp_path / "index"
    index.mkdir()
    (index / "library.sqlite").write_bytes(b"original")
    names = [str(i) for i in range(20)]
    queries = [{"query": s, "key": [], "kind": "absent", "source": "-"} for s in names]
    selected = [s for s in names if realtest.split_for(s, str.lower) == "dev"]
    assert 0 < len(selected) < len(names)
    (tmp_path / "queries.json").write_text(json.dumps(queries))
    (tmp_path / "voice.json").write_text("[]")
    (tmp_path / "labels.json").write_text('{"archive": {"sample.wav": {"source": "test"}}}')
    (tmp_path / "make_queries.py").write_text("fold=str.lower\n")
    (tmp_path / "evaluate.py").write_text(
        "from make_queries import fold\nLIMIT=20\nTOL=0.3\n"
        "def score(hits,key): return {}\n"
        "def summarize(rows): return {'queries': len(rows)}\n"
    )
    calls = []

    class FakeEngine:
        model = SimpleNamespace(version="test", device="cpu")

        def __init__(self, data_dir):
            assert data_dir != index
            (data_dir / "library.sqlite").write_bytes(b"updated")

        def files(self):
            return [{"path": "/outside/sample.wav", "status": "ready", "duration": 3.0}]

        def search_text(self, query, limit, fuzzy):
            calls.append(query)
            return []

    monkeypatch.setattr(realtest, "Engine", FakeEngine)
    report = realtest.run(tmp_path, tmp_path, ["text"], "dev")
    assert calls == selected
    assert report["results"]["text"]["all"]["queries"] == len(selected)
    assert (index / "library.sqlite").read_bytes() == b"original"


def test_refuses_to_write_over_normal_inputs(tmp_path, monkeypatch):
    monkeypatch.setattr(sys, "argv", ["runner", "--data", str(tmp_path), "--out", str(tmp_path)])
    with pytest.raises(SystemExit):
        realtest.main()


def test_extra_probes_exclude_earlier_and_ambiguous_words():
    from types import SimpleNamespace

    from benchmarks.realtest_extra import select

    archive = {"track": {"segments": [{"start": 0, "end": 1, "ref": "positive original"}]}}
    held = [{"ref": "positive original absent repeated repeated"}]
    scorer = SimpleNamespace(tokens=str.split)
    items = list(select(scorer, archive, held, {"original"}))
    assert items == [
        ("positive", [["track", 0, 1]], held[0]),
        ("absent", [], held[0]),
    ]


def test_builtin_scorer_first_match_boundary_and_duplicates():
    scorer = realtest.load_scorer()
    key = [("sample.wav", 1.0, 2.0), ("sample.wav", 1.5, 3.0)]
    hits = [
        dict(file="sample.wav", start=0.7, end=0.7),
        dict(file="sample.wav", start=1.0, end=2.5),
        dict(file="other.wav", start=1.0, end=2.5),
    ]
    row = scorer.score(hits, key)
    assert row == dict(hits=3, occ=2, found=1, right=1, wrong=1, dup=1)
    absent = scorer.score(hits[:1], [])
    summary = scorer.summarize([row, absent])
    assert summary == dict(
        queries=2,
        occurrences=2,
        found=1,
        wrong=2,
        precision=33.3,
        recall=50.0,
        absent_with_hits=1,
    )
    assert scorer.summarize([scorer.score([], [])])["precision"] is None
    assert scorer.tokens("NORTH! آلة") == ["north", "اله"]


@pytest.mark.parametrize("extra", [True, False])
def test_local_runner_requires_explicit_data_and_protects_input_directory(
    extra, tmp_path, monkeypatch, capsys
):
    from benchmarks import realtest_extra

    runner = realtest_extra if extra else realtest
    for argv, expected in [
        ([], "--data"),
        (["--data", str(tmp_path), "--out", str(tmp_path)], "outside"),
        (
            ["--data", str(tmp_path), "--evaluator", str(tmp_path), "--out", str(tmp_path)],
            "outside",
        ),
    ]:
        monkeypatch.setattr(sys, "argv", ["runner", *argv])
        with pytest.raises(SystemExit):
            runner.main()
        assert expected in capsys.readouterr().err


def test_explicit_model_path_is_redacted_from_metadata():
    assert realtest.model_tag("revision-123") == "revision-123"
    tag = realtest.model_tag("local:/custom/checkpoint:revision")
    assert tag.startswith("local-sha256:") and "checkpoint" not in tag
