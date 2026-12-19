# AudioGrep Studio

Find a phrase in local Arabic and English recordings, listen at the matching timestamp and export a clip. Search by spelling or give AudioGrep a short recording of the word.

[Quick start](#quick-start) · [System architecture](docs/system-architecture.md) · [Model architecture](docs/model-architecture.md) · [HTTP API](docs/api.md) · [Evaluation](benchmarks/REPORT.md) · [Future work](#future-work)

**Try the pronunciation search.** In the bundled example the transcript spells Casa Branca as `كذابرانكا`. Typing `كازا برانكا` misses it. Searching with a separate reading of the name finds `History.flac` at **5.60–6.80 seconds** in the reference run. [Listen to the query](examples/Queries/Casa-Branca.flac) and [compare the recording](examples/Recordings/History.flac).

AudioGrep is a single-user Linux application under active development. Your recordings stay on the machine running the app. The first model-backed operation needs the model weights. Speech matches can be wrong, especially on short words, dialects and overlapping speech.

## Quick start

Use Linux, Python 3.12, [uv](https://docs.astral.sh/uv/), Node.js 22.12 or later in the 22.x series, npm, FFmpeg and FFprobe. The media tools need MP3 and H.264 encoders for those exports. Zenity is optional for the desktop folder picker.

```sh
./start --demo
```

1. Open [the local workspace](http://127.0.0.1:8766) and choose **Casa Branca**. The first launch installs dependencies, builds the UI and downloads about 870 MiB of weights if needed.
2. Open the **History.flac** match. Drag the waveform edges to adjust the cut, press **L** to loop and export a WAV or MP3. Video sources also support MP4.
3. Use **Add folder** to search your recordings. Type a phrase before importing or upload a 0.3–8 second spoken example. Choose **Search first** on a queued recording to prioritize it.

Press Ctrl+C to stop the server. Run `./start` to reopen the library, or `./start --no-browser --port 8770` for another port. Removing a folder clears its generated library data and preserves the source files. See [installation, CUDA and troubleshooting](docs/operations.md).

## Choose a search path

| Goal | How it works | Tradeoff |
| --- | --- | --- |
| Find a phrase once | `scan` reads matching SRT/VTT captions or transcribes audio in order. With `--audio` it compares speech features directly. | No library required. Each new scan reads the necessary files again. |
| Work during import | The browser returns live matches from captions, finished files and partial processing. | Coverage grows over time. Matches can change as the import finishes. |
| Search a library repeatedly | `index` stores aligned words and acoustic features. `search` combines local text and acoustic evidence. | Fast queries require an initial pass and local storage. |
| Recover a miss | Try speaking the name, enabling similar spellings, or including weaker acoustic matches. | Broader searches can produce many more false positives. |

**First use and repeat use have different costs.** No search can reliably rule out a phrase in an unseen archive without reading the recordings or usable metadata. A live search can return its first hit before the rest of the archive is processed.

### Command line

These commands run from the checkout. A first spoken scan may download the model. Stop at the first match with `--limit 1` or add `--json` to stream results as newline-delimited JSON.

```sh
uv sync --locked
.venv/bin/audiogrep-studio scan examples/Recordings satellite --limit 1
.venv/bin/audiogrep-studio scan examples/Recordings \
  --audio examples/Queries/Casa-Branca.flac --cascade --limit 1
```

For a reusable library, run the following commands with the server idle. Use the same environment and data directory for indexing and search.

```sh
.venv/bin/audiogrep-studio index examples/Recordings
.venv/bin/audiogrep-studio search 'satellite phone'
.venv/bin/audiogrep-studio search 'واليابانية' --json
.venv/bin/audiogrep-studio search --audio examples/Queries/Casa-Branca.flac
```

See [more examples](examples/README.md) for the seven public clips. Use `--data-dir PATH` before the command to keep libraries separate. The [HTTP API](docs/api.md) exposes browser search, live progress, waveform previews and clip export.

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

## Development

```sh
make setup
make check
make package
```

`make check` validates dependencies, asset checksums, Python lint and formatting, TypeScript and both test suites. `make package` builds the UI, source archive and Python wheel and tests the installed wheel. The [contributor guide](CONTRIBUTING.md) covers the development server and optional real-model tests.

Current priorities are better recall on spontaneous Arabic, independent word-boundary evaluation, and measuring the first-pass cost on large real archives. The [security guide](SECURITY.md) explains the loopback boundary, sensitive files and safe bug reports.

## Future work

AudioGrep currently searches by wording and pronunciation. The following research ideas are outside the current release.

- [ ] **Semantic search.** Find paraphrases across Arabic and English. First, collect independent judgments of which passages answer each query.
- [ ] **Perceived frustration.** Find turns that listeners describe as sounding frustrated. Collect ratings from multiple listeners, including cases where they disagree.
- [ ] **Changes in tone.** Find where the same speaker starts sounding frustrated. This requires continuous conversations with speaker labels and timestamps for each change.

The [research roadmap](docs/meaning-and-tone-plan.md) explains which Tahqiq references we can reuse and how we could compare transcript search with a model that searches speech directly.

## License and credits

Original code is licensed under [Apache-2.0](LICENSE). The demo audio and two fitted projections derive from [Google FLEURS](https://huggingface.co/datasets/google/fleurs) by [Conneau and colleagues](https://arxiv.org/abs/2205.12446) and are distributed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). See [audio credits](examples/README.md#audio-credits) and [NOTICE](NOTICE). [Cohere Transcribe 2 Nano](https://huggingface.co/CohereLabs/cohere-transcribe-2.0-nano) is obtained separately. The web build includes third-party dependency and font notices.
