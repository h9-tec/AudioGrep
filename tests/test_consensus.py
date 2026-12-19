"""Short-query agreement across crops must have independent local evidence."""

import sqlite3

import numpy as np
import pytest

from audiogrep import consensus
from audiogrep.engine import Engine


@pytest.fixture
def db():
    conn = sqlite3.connect(":memory:")
    conn.execute("CREATE VIRTUAL TABLE phrases USING fts5(body)")
    conn.execute("INSERT INTO phrases(rowid,body) VALUES(1, 'مدرسة مدرسة'),(2,'hello again')")
    try:
        yield conn
    finally:
        conn.close()


def test_scope_and_forced_mode(db, monkeypatch):
    monkeypatch.delenv("AUDIOGREP_QUERY_LANGUAGE", raising=False)
    assert consensus.arabic_scope(db, {1})
    assert not consensus.arabic_scope(db, {2})
    assert not consensus.arabic_scope(db, {1, 2})
    assert not consensus.arabic_scope(db, {})
    monkeypatch.setenv("AUDIOGREP_QUERY_LANGUAGE", "ar")
    assert consensus.arabic_scope(db, {2})
    monkeypatch.setenv("AUDIOGREP_QUERY_LANGUAGE", "multilingual")
    assert not consensus.arabic_scope(db, {1})


def test_short_crops_have_distinct_edges():
    x = np.arange(8000)
    original, centered, tight, padded, left, right = consensus.crops(x)
    assert original is x
    assert (centered[0], tight[0]) == (640, 960)
    assert left[0] == tight[0] and left[-1] == x[-1]
    assert right[-1] == tight[-1] and right[0] == 0
    assert not padded[:3200].any() and not padded[-3200:].any()


def test_spelling_alone_cannot_trigger_more_results(db):
    rng = np.random.default_rng(23)
    query = rng.integers(-80, 81, (8, 64), dtype=np.int8)
    frames = rng.integers(-80, 81, (80, 64), dtype=np.int8)
    words = [("مدرسة", 0.8, 1.44), ("مدرسة", 3.2, 3.84)]
    views = consensus.Views(["مدرسة", "مدرسه"] * 6, [query] * 6)

    def search():
        return consensus.verify(views, db, {1: None}, {1: frames}, lambda _: words, [], 20)

    assert search() == []
    frames[10:18] = query
    hits = search()
    assert len(hits) == 1 and hits[0][:3] == (1, 0.8, 1.44)
    frames[40:48] = query
    assert len(search()) == 2


def test_unsupported_examples_and_long_phrases_use_multilingual_path(tmp_path, monkeypatch):
    class Model:
        version = "fixture"

        def encode_query(self, samples):
            return "single", None

        def encode_views(self, samples):
            return "multi", None

        def encode_fast(self, batch):
            return [None]

    e = Engine(tmp_path, Model())
    monkeypatch.setenv("AUDIOGREP_QUERY_LANGUAGE", "ar")
    assert e.prepare_audio(np.zeros(8000))[0] == "multi"
    assert e.prepare_audio(np.zeros(24000))[0] == "single"
    assert e.prepare_audio(np.zeros(8000), hybrid=False)[0] is None
    monkeypatch.setenv("AUDIOGREP_QUERY_LANGUAGE", "multilingual")
    assert e.prepare_audio(np.zeros(8000))[0] == "single"
