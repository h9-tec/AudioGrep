"""Word-final Arabic spelling variants are a typed-search option only."""

import sqlite3

import pytest

from audiogrep import text


@pytest.fixture
def db():
    connection = sqlite3.connect(":memory:")
    connection.executescript(
        """
        CREATE VIRTUAL TABLE phrases USING fts5(body);
        CREATE VIRTUAL TABLE vocab USING fts5vocab(phrases,'row');
        """
    )
    try:
        yield connection
    finally:
        connection.close()


def index(db, body, fid=1):
    words = [(word, i, i + 0.5) for i, word in enumerate(body.split())]
    db.execute("INSERT INTO phrases(rowid, body) VALUES (?, ?)", (fid, text.normalized_file(words)))
    return words


@pytest.mark.parametrize("fuzzy", [False, True])
def test_spelling_variants_in_transcripts_and_captions(db, fuzzy):
    words = index(db, "مُباراة المصري اليوم، مباراة المصري")
    captions = index(db, "مباراه المصرى", -2)
    options = dict(orthography=True, fuzzy=fuzzy)
    assert text.candidates(db, "مباراه المصرى", **options) == {1, -2}
    assert list(text.phrase_hits("مباراه المصرى", words, **options)) == [
        (0, 1.5, 1.0),
        (3, 4.5, 1.0),
    ]
    assert list(text.phrase_hits("مباراة المصري", captions, **options)) == [(0, 1.5, 1.0)]
    assert words[0][0] == "مُباراة"


def test_exact_unless_opted_in(db):
    words = index(db, "مدرسة مصطفى")
    assert text.normalize("مَدرسة مُصطفى") == "مدرسة مصطفى"
    assert text.normalized_file(words) == "مدرسة مصطفى"
    assert text.candidates(db, "مدرسه مصطفي") == set()
    assert list(text.phrase_hits("مدرسه مصطفي", words)) == []
    assert text.candidates(db, "مدرسه مصطفي", orthography=True) == {1}
    assert list(text.phrase_hits("مدرسه مصطفي", words, orthography=True)) == [(0, 1.5, 1.0)]


@pytest.mark.parametrize(
    "query,body",
    [
        ("على", "علي"),
        ("وعلى", "وعلي"),
        ("كتابة", "كتابه"),
        ("وجهة", "وجهه"),
        ("منى", "مني"),
        ("رقم١ه", "رقم١ة"),
        ("مدرسه", "المدرسة"),
        ("مباراه", "مباراته"),
        ("قاهر", "قاةر"),
        ("طريق", "طرىق"),
        ("abcه", "abcة"),
    ],
)
def test_distinct_words_are_preserved(db, query, body):
    words = index(db, body)
    query = text.normalize(query)
    assert not text.candidates(db, query, orthography=True)
    assert not list(text.phrase_hits(query, words, orthography=True))


def test_long_phrase_bounds_expansion_and_verifies_order(db):
    query = " ".join(["مدرسة مدرسه المصرى العربية"] * 8)
    words = index(db, " ".join(["مدرسه مدرسه المصري العربيه"] * 8))
    wrong_order = index(db, " ".join(["مدرسه المصري مدرسه العربيه"] * 8), -7)
    statement = text._orthographic_phrase(query)
    assert len(statement) < 6 * len(query)
    assert 1 in text.candidates(db, query, orthography=True)
    assert list(text.phrase_hits(query, words, orthography=True)) == [(0, 31.5, 1.0)]
    assert not list(text.phrase_hits(query, wrong_order, orthography=True))


def test_phrase_timing_and_mixed_language_boundaries(db):
    words = index(db, "Studio العربيه")
    words[1] = ("العربيه", 20, 21)
    assert text.candidates(db, "studio العربية", orthography=True) == {1}
    assert not list(text.phrase_hits("studio العربية", words, orthography=True))
