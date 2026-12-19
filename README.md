<div align="center">

# AudioGrep

**Search your Arabic and English recordings by typing a phrase or saying it. Jump to the exact second and export the clip.**

[![CI](https://github.com/h9-tec/AudioGrep/actions/workflows/ci.yml/badge.svg)](https://github.com/h9-tec/AudioGrep/actions/workflows/ci.yml)
[![License](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE)
![Python](https://img.shields.io/badge/python-3.12-blue.svg)
![Platform](https://img.shields.io/badge/platform-Linux-lightgrey.svg)
![Runs locally](https://img.shields.io/badge/runs-100%25%20local-success.svg)

[Quick start](#quick-start) · [Features](#features) · [Accuracy](#accuracy) · [How it works](#how-it-works) · [Documentation](#documentation)

<img src="docs/assets/screenshot.png" alt="AudioGrep finding the spoken name Casa Branca in an Arabic recording and selecting the matching clip on the waveform" width="900">

<sub>A spoken example of "Casa Branca" finds the name in an Arabic recording. The transcript misspelled it, so a typed search would have missed it.</sub>

</div>

## Features

- **Search by text or by voice.** Type a word or phrase, or record or upload a 0.3–8 second example of someone saying it.
- **Finds what the transcript got wrong.** Voice search compares speech sounds as well as text, so it can match names and terms the transcript misspelled.
- **Arabic and English.** Searches ignore diacritics and treat letter variants as the same, including alef forms, ة/ه and ى/ي.
- **Cut clips in the browser.** Drag the clip edges on the waveform, loop the selection, and export WAV, MP3 or MP4.
- **Private by design.** Recordings, transcripts and the index stay on your computer, and the server only accepts connections from it. Nothing is uploaded.
- **Command line and HTTP API.** Index, search and scan folders from scripts, with JSON output.

## Quick start

**Requirements:** Linux, Python 3.12, [uv](https://docs.astral.sh/uv/), Node.js 22.12+ with npm, and FFmpeg with FFprobe.

```sh
git clone https://github.com/h9-tec/AudioGrep.git
cd AudioGrep
./start --demo
```

Then open <http://127.0.0.1:8766> and click **Casa Branca**. The first run installs dependencies, builds the interface and downloads the speech model (about 870 MiB).

To search your own media, click **Add folder**. Run `./start` later to reopen your library. Press <kbd>Ctrl</kbd>+<kbd>C</kbd> to stop the server.

GPU setup, containers and troubleshooting are covered in the [operations guide](docs/operations.md).

## Usage

### In the browser

| Action | How |
| --- | --- |
| Search by text | Type a word or phrase and press <kbd>Enter</kbd> |
| Search by voice | Click the microphone, or upload a short audio file |
| Open a match | Click a result to open it in the waveform editor |
| Adjust the clip | Drag either edge of the highlighted region |
| Loop the selection | <kbd>L</kbd> |
| Clear the search | <kbd>Esc</kbd> |

### From the command line

```sh
# Index a folder once, then search it as often as you like
.venv/bin/audiogrep-studio index ~/Recordings
.venv/bin/audiogrep-studio search 'satellite phone'
.venv/bin/audiogrep-studio search 'واليابانية' --json
.venv/bin/audiogrep-studio search --audio examples/Queries/Casa-Branca.flac

# One-off search without building an index
.venv/bin/audiogrep-studio scan ~/Recordings 'satellite' --limit 1
```

Add `--data-dir PATH` before the command to keep separate libraries. The full reference is in the [CLI section of the operations guide](docs/operations.md#cli-reference), and the browser endpoints are in the [HTTP API reference](docs/api.md).

## Accuracy

We measured AudioGrep on **2 hours of real Arabic speech** that it had not seen before. The recordings were rebuilt from public corpora: Al Jazeera broadcasts (MGB-2), Saudi TV (SADA), YouTube (MASC) and a mix of dialects (Casablanca). Human transcripts serve as the answer key. A hit is correct when it lands in a segment whose transcript contains the search term.

| Search mode | Precision | Recall | Notes |
| --- | ---: | ---: | --- |
| Text, exact (default) | **93%** | **78%** | No hits on 39 of 40 words absent from the recordings |
| Voice, default | **84%** | **57%** | Spoken by speakers who are not in the archive |
| Text, "similar spellings" | 23% | 89% | Use only to rescue a miss |
| Voice, "weaker matches" | 10% | 71% | Use only to rescue a miss |

Results vary by speech type:

| Source | Text (precision / recall) | Voice (precision / recall) |
| --- | --- | --- |
| Broadcast news, Modern Standard Arabic | 96 / 85 | 94 / 66 |
| YouTube, clean | 91 / 92 | 100 / 86 |
| YouTube, noisy | 95 / 88 | 56 / 50 |
| Saudi dialect | 95 / 75 | 82 / 52 |
| Maghrebi and mixed dialects | 94 / 46 | 80 / 24 |

**What this means in practice:** exact text search is reliable for Modern Standard Arabic and works reasonably well on Gulf dialects. Heavily dialectal speech is where most misses happen. Voice search is most useful for names and terms that the transcript spells differently from what you would type. Always listen to a clip before exporting it.

English results on read speech are in the [benchmark report](benchmarks/REPORT.md). Accuracy on spontaneous English and mixed Arabic–English speech has not been measured yet.

## How it works

```mermaid
flowchart LR
    M["Your media"] --> F["FFmpeg<br/>16 kHz mono"]
    F --> E["Speech encoder<br/>Cohere Transcribe 2 Nano"]
    E --> T["Timed transcript"]
    E --> A["Compact acoustic features<br/>64-D INT8, every 80 ms"]
    T --> I[("Local index<br/>SQLite FTS5 + FAISS")]
    A --> I
    Q["Typed or spoken query"] --> I
    I --> R["Timestamped matches"]
    R --> C["Clip export"]
```

1. **Indexing.** FFmpeg decodes each file. A single encoder pass produces both word-level timestamps and a compact acoustic fingerprint. One hour of audio takes about 4 MB of index space.
2. **Text search.** Normalized whole-word and phrase matching runs in SQLite FTS5 and typically returns in milliseconds.
3. **Voice search.** The spoken example is matched against the acoustic features using FAISS nearest neighbours, time-offset voting and dynamic time warping. Its decoded text is accepted only where the acoustic evidence supports it.

The speech model runs locally with frozen weights. Details: [system architecture](docs/system-architecture.md) and [model architecture](docs/model-architecture.md).

## Documentation

| Guide | Contents |
| --- | --- |
| [Operations](docs/operations.md) | CPU and CUDA installation, configuration, CLI reference, container, troubleshooting |
| [HTTP API](docs/api.md) | Search, live progress, waveforms and clip export |
| [System architecture](docs/system-architecture.md) | Import pipeline, concurrency, storage and ranking |
| [Model architecture](docs/model-architecture.md) | Encoder layers, retrieval features and training |
| [Benchmarks](benchmarks/README.md) | Evaluation protocol and how to reproduce results |

## Privacy and security

AudioGrep binds to `127.0.0.1` and has no user accounts. Use it on a computer you trust. Your library (`~/.local/share/audiogrep-studio`, or the path in `AUDIOGREP_HOME`) contains file paths, transcripts and audio features and is not encrypted. After the first model download, set `HF_HUB_OFFLINE=1` to run fully offline. To report a vulnerability, see [SECURITY.md](SECURITY.md).

## Development

```sh
make setup     # install Python and web dependencies
make check     # lint, type-check and run all tests
make package   # build the UI, wheel and source archive
```

See [CONTRIBUTING.md](CONTRIBUTING.md) to get started.

## License

The code is released under the [Apache License 2.0](LICENSE).

The demo recordings and two fitted projections derive from [Google FLEURS](https://huggingface.co/datasets/google/fleurs) ([Conneau et al., 2022](https://arxiv.org/abs/2205.12446)) and are licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The [Cohere Transcribe 2 Nano](https://huggingface.co/CohereLabs/cohere-transcribe-2.0-nano) model (Apache 2.0) is downloaded separately. See [NOTICE](NOTICE) and the [audio credits](examples/README.md#audio-credits).
