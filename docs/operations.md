# Install and operate AudioGrep

[Quick start](../README.md#quick-start) · [API](api.md) · [System architecture](system-architecture.md) · [Model architecture](model-architecture.md)

## Local CPU installation

Use a Linux machine with Python 3.12, [uv](https://docs.astral.sh/uv/), Node.js 22.12+ in the 22.x series, npm, Make, FFmpeg and FFprobe. SQLite must support FTS5. The writer uses Linux file locking. The CPU lockfile points at the CPU PyTorch index on Linux. On Debian or Ubuntu the OS dependencies can be installed with the following command.

```bash
sudo apt-get install -y ffmpeg libsndfile1 make
```

From the checkout, run `./start --demo` for automatic setup or use the explicit sequence below. The explicit sequence also installs test tooling.

```bash
make setup
make web
.venv/bin/audiogrep-studio serve --demo --no-browser
```

Open [127.0.0.1:8766](http://127.0.0.1:8766). A first demo import obtains the model before serving the UI. The regular `serve` command opens an empty or existing workspace without requiring a demo import.

## CUDA installation

The desktop launcher prefers `.venv-cuda` when its executable and a working `nvidia-smi` are available. The following separate environment matches the tested CUDA 13 setup. Use a compatible driver. The regular `.venv` stays on CPU.

```bash
UV_PROJECT_ENVIRONMENT=.venv-cuda uv sync --frozen
uv pip install --python .venv-cuda/bin/python \
  --index https://download.pytorch.org/whl/cu130 \
  torch==2.11.0+cu130 torchaudio==2.11.0+cu130
.venv-cuda/bin/python -c 'import torch; print(torch.cuda.is_available())'
./start --demo
```

Run GPU commands with `.venv-cuda/bin/audiogrep-studio` or `.venv-cuda/bin/python`. A fresh CPU sync into the CUDA environment can replace the CUDA packages. Repeat the GPU install step after such a sync. For low memory, try `AUDIOGREP_BATCH=1 ./start`.

## Configure a library

The server reads media paths on its own machine. Choose a folder that does not overlap another library root. Media, transcripts and audio examples are never sent to a hosted transcription service. Model downloads and dependency setup can use the network. The library is unencrypted. See [SECURITY.md](../SECURITY.md).

| Setting | Default and effect |
| --- | --- |
| `AUDIOGREP_HOME` | `~/.local/share/audiogrep-studio`. The CLI option `--data-dir` takes precedence. |
| `AUDIOGREP_MODEL` | Path to a complete local Nano checkpoint. Otherwise AudioGrep checks its revision-specific cache and the Hugging Face cache before downloading. |
| `HF_HUB_OFFLINE=1` | Require already cached model files. Does not install other dependencies. |
| `AUDIOGREP_PRELOAD=0` | Disable background model and candidate-index warm-up on server startup. |
| `AUDIOGREP_BATCH` | CUDA windows per batch, default 8, clamped to 1–16. CPU processing uses one window. |
| `AUDIOGREP_QUERY_LANGUAGE` | `auto` samples ready transcripts. `ar` forces Arabic verification for short indexed voice queries. `multilingual` uses the general decoder path. |
| `AUDIOGREP_CASCADE=1` | Preselect experimental early exit during import. For a CLI scan use `--cascade`. |
| `AUDIOGREP_EXACT=1` | Skip approximate frame lookup and use bounded flat searches. Candidate budgets still apply. |
| `AUDIOGREP_CTC=1` | Enable the experimental CTC channel for API text searches. The CLI switch is `search --ctc`. |
| `AUDIOGREP_LAYER`, `AUDIOGREP_PCA` | Research overrides. Default block 18 and the bundled projection. Uncalibrated layers use a deterministic random projection. The learned gate requires the default feature space. |

The launcher sets `OPENBLAS_NUM_THREADS=1` and defaults `OMP_NUM_THREADS` to 4. The pinned model revision, frame sizes and training inputs are described in the [model guide](model-architecture.md).

Use a separate library for research overrides. A different checkpoint path, encoder block or projection can invalidate existing features. Refresh the source folder to rebuild or resume. Back up an idle data directory together with the original media paths if preserving a library matters. A media file replaced in place with identical size and modification time can evade change detection.

## CLI reference

Run `audiogrep-studio --help` and `audiogrep-studio COMMAND --help` inside an activated environment.

| Command | Purpose |
| --- | --- |
| `serve [--port 8766] [--no-browser] [--demo]` | Start the loopback workspace. This is the default action. |
| `index DIR` | Import, refresh or resume a folder. Progress goes to stderr. JSON results go to stdout. |
| `list` | Print local file metadata and status. The output can contain absolute paths. |
| `search QUERY` or `search --audio CLIP` | Search the existing library. Use `--fuzzy` or `--ctc` for text. Spoken queries accept `--broad` or `--acoustic-only`. |
| `scan PATH QUERY` or `scan PATH --audio CLIP` | Scan a file or folder once. `--captions-only` skips media without usable captions. `--cascade` enables conditional inference for voice. |

Both search commands default to 20 results. `search --json` emits an array. `scan --json` emits one object per match as the scan advances. An empty one-off scan returns exit status 1, including when files were skipped. Inspect stderr for media errors. The index command also returns 1 for per-file errors. The [API guide](api.md) covers live search, priority, cancellation and export.

## CPU container

The [Dockerfile](../Dockerfile) builds a CPU-only wheel with the frontend, FFmpeg and the locked runtime dependencies. The image runs as UID 10001. Model weights download separately. A named volume keeps the library and model cache across commands. Make sure the container user can read the mounted directory.

```bash
docker build -t audiogrep-studio:local .
docker run --rm audiogrep-studio:local --help
docker run --rm -v audiogrep-home:/home/audiogrep \
  -v "$PWD/examples/Recordings:/media:ro" audiogrep-studio:local index /media
docker run --rm -v audiogrep-home:/home/audiogrep \
  -v "$PWD/examples/Recordings:/media:ro" audiogrep-studio:local search satellite
```

Use the same absolute container paths each time. For offline inference, set `CHECKPOINT` to a readable directory containing the model files, including `alignment_tokenizer/`. Mount it separately so the container user's own cache stays writable.

```bash
docker run --rm --network=none -e HF_HUB_OFFLINE=1 -e AUDIOGREP_MODEL=/model \
  -v "${CHECKPOINT:?Set CHECKPOINT to the Nano model directory}:/model:ro" \
  -v "$PWD/examples:/demo:ro" audiogrep-studio:local \
  scan /demo/Recordings/History.flac --audio /demo/Queries/Casa-Branca.flac --cascade --limit 1 --json
```

For the web app on Linux, prefer the desktop launcher. The server binds to loopback inside the container. A published bridge port alone will not reach it. Linux host networking can share loopback with the host but also shares its network namespace.

## Troubleshooting

| Symptom | Check |
| --- | --- |
| Demo startup appears idle | The model is about 870 MiB. Check download connectivity, disk space and any offline settings. |
| Empty results after moving a folder | Reconnect the original location or add the new folder. A changed or missing source is excluded until refreshed. |
| First spoken search takes longer | Check model warm-up, Numba compilation and candidate-index availability. Cold start, raw scanning and warm lookup have separate timings. |
| No folder chooser | Paste an absolute path. Zenity requires a desktop session. |
| Old UI after pulling code | Stop the server, run `make setup` and `make web`, then restart it. The launcher only builds missing assets. |
