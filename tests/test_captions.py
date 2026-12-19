import os

import pytest

from audiogrep import captions, text


def test_find_sidecar_is_literal_and_tracks_directory_changes(tmp_path):
    media = tmp_path / "session.[7].mp4"
    media.touch()
    (tmp_path / "session.7.srt").write_text("other recording")
    (tmp_path / "session.[7].notes.vtt").write_text("unrelated")
    assert captions.find(media) is None
    tagged = tmp_path / "session.[7].en-US.sdh.VTT"
    tagged.write_text("English")
    assert captions.find(media) == tagged
    arabic = tmp_path / "session.[7].ar.srt"
    arabic.write_text("العربية")
    assert captions.find(media) == arabic
    exact = media.with_suffix(".vtt")
    exact.write_text("Original")
    assert captions.find(media) == exact
    srt = media.with_suffix(".SRT")
    srt.write_text("Original")
    assert captions.find(media) == srt
    srt.unlink()
    assert captions.find(media) == exact


def test_sidecars_cannot_be_symlinks_pipes_or_oversize(tmp_path, monkeypatch):
    media = tmp_path / "film.mov"
    media.touch()
    source = tmp_path / "other.srt"
    source.write_text("00:00:02,000 --> 00:00:03,000\ntest\n")
    candidate = media.with_suffix(".srt")
    candidate.symlink_to(source)
    assert captions.find(media) is None
    assert captions.read(candidate) == []
    candidate.unlink()
    os.mkfifo(candidate)
    assert captions.find(media) is None
    assert captions.read(candidate) == []
    candidate.unlink()
    candidate.write_text(source.read_text())
    linked = tmp_path / "alias"
    linked.symlink_to(tmp_path, target_is_directory=True)
    assert captions.find(linked / media.name) is None
    assert captions.read(linked / candidate.name) == []
    monkeypatch.setattr(captions, "_MAX_BYTES", 10)
    assert captions.find(media) is None
    assert captions.read(candidate) == []


@pytest.mark.parametrize("encoding", ["utf-8-sig", "utf-16"])
def test_srt_tags_entities_arabic_and_cross_cue_phrase(tmp_path, encoding):
    path = tmp_path / "clip.srt"
    contents = (
        "1\r\n00:00:01,000 --> 00:00:03,000\r\n"
        "{\\an8}<i>أهلاً</i>&nbsp;بكم،\r\n\r\n"
        "2\r\n00:00:03,000 --> 00:00:05,000\r\n"
        "<font color='yellow'>Cohe<b>re</b></font><br/>Studio\r\n"
    )
    path.write_bytes(contents.encode(encoding))
    words = captions.read(path)
    assert words == [
        ["أهلاً", 1.0, 2.0],
        ["بكم،", 2.0, 3.0],
        ["Cohere", 3.0, 4.0],
        ["Studio", 4.0, 5.0],
    ]
    assert list(text.phrase_hits("بكم cohere", words)) == [(2, 4, 1.0)]
    assert text.normalized_file(words) == "اهلا بكم cohere studio"


def test_vtt_settings_comments_inline_tags_and_rolling_overlap(tmp_path):
    path = tmp_path / "clip.vtt"
    path.write_text(
        "WEBVTT\nKind: captions\n\n"
        "NOTE hidden\n00:00.000 --> 00:01.000\nnot speech\n\n"
        "STYLE\n::cue { color: lime; }\n\n"
        "speaker-1\n00:01.000 --> 00:03.000 align:start position:0%\n"
        "<v Layla>Welcome\n<00:02.000><c.yellow>home.</c>\n\n"
        "00:02.000 --> 00:04.000\nhome again!\n\n"
        "00:04.000 --> 00:05.000\nhome again today\n\n"
        "00:07.000 --> 00:08.000\nhome again\n"
    )
    words = captions.read(path)
    assert text.normalized_file(words) == "welcome home again today home again"
    assert list(text.phrase_hits("home again", words)) == [(2, 4, 1.0), (7, 8, 1.0)]


def test_invalid_cues_skipped_without_losing_repeated_mentions(tmp_path):
    path = tmp_path / "talk.srt"
    assert captions.read(path) == []
    path.write_bytes(b"\xff\xee")
    assert captions.read(path) == []
    path.write_text(
        "1\n00:00:09,000 --> 00:00:08,000\nnegative\n\n"
        "2\n00:00:61,000 --> 00:00:65,000\ninvalid seconds\n\n"
        "3\n00:00:10,000 --> 00:00:11,000\nyes!\n\n"
        "4\n00:00:09,000 --> 00:00:10,000\nyes\n\n"
        "5\n00:00:14,000 --> 00:00:14,000\nempty\n"
    )
    assert captions.read(path) == [["yes", 9, 10], ["yes!", 10, 11]]
