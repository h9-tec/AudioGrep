<div align="center">

# AudioGrep

**Search your Arabic and English recordings by typing a phrase or saying it. Jump to the exact second and export the clip.**

[![CI](https://github.com/h9-tec/AudioGrep/actions/workflows/ci.yml/badge.svg)](https://github.com/h9-tec/AudioGrep/actions/workflows/ci.yml)
[![License](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE)
![Python](https://img.shields.io/badge/python-3.12-blue.svg)
![Platform](https://img.shields.io/badge/platform-Linux-lightgrey.svg)
![Runs locally](https://img.shields.io/badge/runs-100%25%20local-success.svg)

[Quick start](#quick-start) · [Features](#features) · [Architecture](#what-changed-in-the-architecture) · [Measurements](#measurements-and-limits) · [Documentation](#documentation)

<img src="docs/assets/screenshot.png" alt="AudioGrep finding the spoken name Casa Branca in an Arabic recording and selecting the matching clip on the waveform" width="900">

<sub>A spoken example of "Casa Branca" finds the name in an Arabic recording. The transcript misspelled it, so a typed search would have missed it.</sub>

</div>

## Features

- **Search by text or by voice.** Type a word or phrase, or record or upload a 0.3–8 second example of someone saying it.
- **Finds what the transcript got wrong.** Voice search compares speech sounds as well as text, so it can match names and terms the transcript misspelled.
- **Arabic and English.** Searches ignore diacritics and treat letter variants as the same, including alef forms, ة/ه and ى/ي.
- **Cut clips in the browser.** Drag the clip edges on the waveform, loop the selection, and export WAV, MP3 or MP4.
- **Private by design.** Recordings, transcripts and the index stay on your computer, and the server only accepts connections from it. Nothing is uploaded.
- **Modified speech model.** The frozen Cohere Transcribe 2 Nano backbone gets a learned block-8 projection, a 64-D INT8 retrieval space at block 18, early exit for spoken scans and an optional learned gate (`--cascade`).
- **Live search during import.** Matches arrive from captions, finished files and partial processing while the archive is still being read.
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

## Choose a search path

| Goal | How it works | Tradeoff |
| --- | --- | --- |
| Find a phrase once | `scan` reads matching SRT/VTT captions or transcribes audio in order. With `--audio` it compares speech features directly. | No library required. Each new scan reads the necessary files again. |
| Work during import | The browser returns live matches from captions, finished files and partial processing. | Coverage grows over time. Matches can change as the import finishes. |
| Search a library repeatedly | `index` stores aligned words and acoustic features. `search` combines local text and acoustic evidence. | Fast queries require an initial pass and local storage. |
| Recover a miss | Try speaking the name, enabling similar spellings, or including weaker acoustic matches. | Broader searches can produce many more false positives. |

**First use and repeat use have different costs.** No search can reliably rule out a phrase in an unseen archive without reading the recordings or usable metadata. A live search can return its first hit before the rest of the archive is processed.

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
.venv/bin/audiogrep-studio scan ~/Recordings \
  --audio examples/Queries/Casa-Branca.flac --cascade --limit 1
```

Add `--data-dir PATH` before the command to keep separate libraries. The full reference is in the [CLI section of the operations guide](docs/operations.md#cli-reference), and the browser endpoints are in the [HTTP API reference](docs/api.md).

## What changed in the architecture

AudioGrep keeps the **Cohere Transcribe 2 Nano backbone frozen**. It adds a learned projection at block 8, a compact retrieval representation at block 18 and separate inference paths for import, direct scanning and verification. Blocks are numbered from zero.

```mermaid
flowchart LR
    A["Recording"] --> B["Nano blocks 0–8"]
    B -->|Import or regular scan| C["Blocks 9–18"]
    B -->|Experimental spoken scan| G{"Learned gate"}
    G -->|Keep| C
    G -->|Skip| S["Advance timeline"]
    C --> P["64-D INT8 features"]
    C -->|Import| D["Blocks 19–23 and decoder"]
    D --> W["Timed transcript"]
    P --> R["Search and verify intervals"]
    W --> R
    Q["Text or spoken example"] --> R
    R --> H["Timestamped clips"]
```

- **Fast acoustic inference** stops after block 18 for direct spoken matching. It skips the final five blocks, transcript decoding and alignment heads.
- **Conditional inference** uses a 49,216-parameter head fitted on 100 public speech clips. The optional gate screens short spoken queries at block 8 and continues selected windows from their existing hidden states. Its decisions are specific to the query. Enable it with `--cascade` or **Use early exit for spoken scans** during import.
- **Arabic verification** compares six versions of a short spoken query with slightly different boundaries. Automatic and Arabic decoder prompts share the encoder outputs. Each proposed interval needs local acoustic evidence. This path uses indexed words and activates by default for short examples in predominantly Arabic libraries.
- **Retrieval** uses SQLite FTS5 for text, FAISS for frame candidates, time-offset voting and dynamic time warping for final alignment. At two hours of ready media, AudioGrep builds a persistent candidate index.

[Explore the model layers, tensor shapes and training procedure](docs/model-architecture.md) or [trace import, concurrency, storage and ranking](docs/system-architecture.md).

## Measurements and limits

On a 10-hour Arabic and English FLEURS archive, a warmed NVIDIA RTX 5080 Laptop GPU run measured **42 ms median** and **75 ms p95** for 76 hybrid spoken queries. This includes WAV input and model inference and excludes startup, HTTP and browser work. The experiment predates the short-query Arabic verifier. FLEURS contains read speech and its time labels were aligned by the model under test.

In a separate experiment, the block-8 gate skipped deeper work on **59.6%** of query-window pairs and kept the windows containing all 195 labeled midpoints. A retained window can still fail final matching. The measured speedup for one full raw scan was about 6%.

These measurements do not establish accuracy on noisy conversations or latency on 2,000 hours of unprocessed recordings. Read the [measurement report](benchmarks/REPORT.md) and [evaluation protocol](benchmarks/README.md) before comparing systems. Use a human-labeled archive in the target language and report precision, recall and absent-query errors together.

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

## Future work

AudioGrep currently searches by wording and pronunciation. The following research ideas are outside the current release.

- [ ] **Semantic search.** Find paraphrases across Arabic and English. First, collect independent judgments of which passages answer each query.
- [ ] **Perceived frustration.** Find turns that listeners describe as sounding frustrated. Collect ratings from multiple listeners, including cases where they disagree.
- [ ] **Changes in tone.** Find where the same speaker starts sounding frustrated. This requires continuous conversations with speaker labels and timestamps for each change.

The [research roadmap](docs/meaning-and-tone-plan.md) explains which Tahqiq references we can reuse and how we could compare transcript search with a model that searches speech directly.

## License

The code is released under the [Apache License 2.0](LICENSE).

The demo recordings and two fitted projections derive from [Google FLEURS](https://huggingface.co/datasets/google/fleurs) ([Conneau et al., 2022](https://arxiv.org/abs/2205.12446)) and are licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The [Cohere Transcribe 2 Nano](https://huggingface.co/CohereLabs/cohere-transcribe-2.0-nano) model (Apache 2.0) is downloaded separately. See [NOTICE](NOTICE) and the [audio credits](examples/README.md#audio-credits).
