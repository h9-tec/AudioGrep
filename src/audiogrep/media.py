"""Read-only media decoding and accurate clip rendering."""

from __future__ import annotations

import json
import math
import subprocess
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryFile
from typing import Iterator

import numpy as np
import soundfile as sf

RATE = 16_000
WINDOW = 30 * RATE
OVERLAP = 2 * RATE
STEP = WINDOW - OVERLAP
EXTENSIONS = frozenset(
    ".wav .flac .mp3 .mp4 .m4a .m4v .aac .ogg .opus .webm .mkv .mov .avi .aiff .wma".split()
)
MIME = {"mp3": "audio/mpeg", "mp4": "video/mp4", "wav": "audio/wav"}


def _input(path: Path) -> list[str]:
    # Restrict demuxers and protocols, including for microphone/file uploads.
    return [
        "-protocol_whitelist",
        "file,pipe",
        "-format_whitelist",
        "mov,mp4,m4a,3gp,3g2,mj2,matroska,webm,mp3,wav,flac,aac,ogg,avi,aiff,asf",
        "-i",
        str(path.resolve()),
    ]


def _args(path: Path) -> list[str]:
    return ["ffmpeg", "-nostdin", "-loglevel", "error", "-threads", "2", *_input(path)]


def _run(command: list[str], timeout: float = 120) -> bytes:
    try:
        result = subprocess.run(command, capture_output=True, timeout=timeout)
    except subprocess.TimeoutExpired as exc:
        raise ValueError("Media processing timed out.") from exc
    if result.returncode:
        raise ValueError(result.stderr.decode(errors="replace").strip()[-500:] or "Invalid media.")
    return result.stdout


def _native(path):
    """Open matching 16 kHz PCM inputs without launching an external decoder."""
    if path.suffix.lower() not in {".wav", ".flac"}:
        return None
    try:
        f = sf.SoundFile(path)
    except (OSError, sf.SoundFileError):
        return None
    if (
        f.channels == 1
        and f.samplerate == RATE
        and f.frames > 0
        and f.subtype == "PCM_16"
        and f.format in {"WAV", "FLAC"}
    ):
        return f
    f.close()
    return None


def probe(path: Path) -> dict:
    if native := _native(path):
        with native:
            return dict(
                duration=native.frames / RATE,
                video=False,
                audio_codec="flac" if native.format == "FLAC" else "pcm_s16le",
                video_codec="",
            )
    info = json.loads(
        _run(
            [
                "ffprobe",
                "-v",
                "error",
                "-show_streams",
                "-show_format",
                "-of",
                "json",
                *_input(path),
            ],
            timeout=30,
        )
    )
    audio = next((s for s in info["streams"] if s["codec_type"] == "audio"), None)
    if audio is None:
        raise ValueError("No audio track in this file.")
    video = next(
        (
            s
            for s in info["streams"]
            if s["codec_type"] == "video" and not s.get("disposition", {}).get("attached_pic")
        ),
        None,
    )
    duration = float(info["format"].get("duration") or audio.get("duration") or 0)
    if not math.isfinite(duration) or duration < 0:
        raise ValueError("Invalid media duration.")
    return dict(
        duration=duration,
        video=bool(video),
        audio_codec=audio["codec_name"],
        video_codec=video["codec_name"] if video else "",
    )


def _decode(path: Path) -> list[str]:
    return [*_args(path), "-map", "0:a:0", "-ac", "1", "-ar", str(RATE), "-f", "f32le"]


def query_samples(path: Path) -> np.ndarray:
    if native := _native(path):
        try:
            with native:
                values = native.read(round(8.2 * RATE), dtype="float32")
        except sf.SoundFileError as exc:
            raise ValueError("Unable to decode example.") from exc
    else:
        raw = _run([*_decode(path), "-t", "8.2", "pipe:1"], timeout=20)
        values = np.frombuffer(raw, dtype="<f4").copy()
    if not 0.3 * RATE <= len(values) <= 8 * RATE:
        raise ValueError("Choose an example between 0.3 and 8 seconds.")
    if not np.isfinite(values).all() or np.max(np.abs(values)) < 0.001:
        raise ValueError("No audible speech detected. Record a clearer example.")
    # Ignore long leading/trailing microphone silence, retaining quiet consonants.
    active = np.flatnonzero(np.abs(values) > np.max(np.abs(values)) * 0.02)
    return values[max(0, active[0] - 800) : active[-1] + 801]


@contextmanager
def decoded(path: Path) -> Iterator[Iterator[tuple[int, np.ndarray, bool]]]:
    """Yield sample offset, context window and final-window marker. Memory is bounded."""
    if native := _native(path):
        with native:

            def blocks():
                for offset in range(0, native.frames, STEP):
                    native.seek(offset)
                    data = native.read(WINDOW, dtype="float32")
                    if len(data) != min(WINDOW, native.frames - offset):
                        raise ValueError("Incomplete PCM recording.")
                    last = offset + len(data) == native.frames
                    yield offset, data, last
                    if last:
                        break

            try:
                yield blocks()
            except sf.SoundFileError as exc:
                raise ValueError("Unable to decode recording.") from exc
        return
    with (
        TemporaryFile() as err,
        subprocess.Popen([*_decode(path), "pipe:1"], stdout=subprocess.PIPE, stderr=err) as proc,
    ):
        assert proc.stdout is not None

        def chunks():
            offset, data = 0, b""
            while True:
                # Reading one extra sample distinguishes an exact-length last chunk.
                data += proc.stdout.read((WINDOW + 1) * 4 - len(data))
                last = len(data) <= WINDOW * 4
                if last:
                    if proc.wait() or offset == 0 and not data:
                        err.seek(0)
                        raise ValueError(
                            err.read(500).decode(errors="replace") or "No audio samples."
                        )
                if not data:
                    return
                yield offset, np.frombuffer(data[: WINDOW * 4], dtype="<f4").copy(), last
                if last:
                    return
                offset += STEP
                data = data[STEP * 4 :]

        try:
            yield chunks()
        finally:
            if proc.poll() is None:
                proc.kill()


def waveform(path: Path, duration: float) -> list[float]:
    # 100 peaks/s for short clips, capped for very long episodes.
    step = max(160, math.ceil(duration * RATE / 100_000))
    peaks, tail = [], np.array([], dtype=np.float32)
    with decoded(path) as chunks:
        for _, data, last in chunks:
            data = np.concatenate([tail, data if last else data[:STEP]])
            n = len(data) // step * step
            if n:
                peaks.extend(np.abs(data[:n].reshape(-1, step)).max(axis=1).tolist())
            tail = data[n:]
    if len(tail):
        peaks.append(float(np.abs(tail).max()))
    scale = max(max(peaks, default=0), 1e-8)
    return [round(min(1, p / scale), 4) for p in peaks]


def render(path: Path, target: Path, start: float, end: float, fmt: str) -> None:
    if fmt not in MIME or not 0 <= start < end or not math.isfinite(end):
        raise ValueError("Invalid export format or time range.")
    codecs = {
        "mp4": [
            "-map",
            "0:V:0",
            "-map",
            "0:a:0",
            "-c:v",
            "libx264",
            "-threads",
            "4",
            "-preset",
            "veryfast",
            "-crf",
            "18",
            "-vf",
            "pad=ceil(iw/2)*2:ceil(ih/2)*2",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-b:a",
            "192k",
            "-movflags",
            "+faststart",
        ],
        "wav": ["-map", "0:a:0", "-vn", "-c:a", "pcm_s16le"],
        "mp3": ["-map", "0:a:0", "-vn", "-c:a", "libmp3lame", "-q:a", "2"],
    }
    # Re-encode so the cut does not move to the previous video keyframe.
    _run(
        [
            "ffmpeg",
            "-nostdin",
            "-v",
            "error",
            "-n",
            "-ss",
            f"{start:.6f}",
            *_input(path),
            "-t",
            f"{end - start:.6f}",
            "-map_metadata",
            "-1",
            *codecs[fmt],
            str(target),
        ],
        timeout=max(120, (end - start) * 4),
    )


def playback(path: Path, cache: Path, duration: float) -> Path:
    """Leave browser-readable originals untouched. Cache conversions for other codecs."""
    if cache.exists():
        return cache
    info = probe(path)
    ext = path.suffix.lower()
    if (
        not info["video"] and ext in {".mp3", ".wav", ".ogg", ".flac", ".m4a", ".opus", ".webm"}
    ) or (
        ext in {".mp4", ".m4v", ".webm"}
        and info["video_codec"] in {"h264", "vp8", "vp9", "av1"}
        and info["audio_codec"] in {"aac", "mp3", "opus", "vorbis"}
    ):
        return path
    from tempfile import TemporaryDirectory

    with TemporaryDirectory(dir=cache.parent) as tmp:
        temp = Path(tmp) / cache.name
        render(path, temp, 0, duration, cache.suffix[1:])
        temp.replace(cache)
    return cache
