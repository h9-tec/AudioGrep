# Contributing to AudioGrep

Start with the [Linux requirements](docs/operations.md#local-cpu-installation) and run these commands from the project root.

```sh
make setup
make check
make package
```

The checks use the locked CPU environment. They run without downloading model weights. The package step builds the React UI, creates a source archive and a wheel under `dist/`, checks their contents, and exercises the installed CLI and API in a temporary directory.

## Work on a change

1. Read the [system guide](docs/system-architecture.md) for the import and search paths or the [model guide](docs/model-architecture.md) for layer selection and training.
2. Reproduce the problem on [public examples](examples/README.md) or synthetic audio. Use a separate library, for example `export AUDIOGREP_HOME="$(mktemp -d)"`.
3. Add a regression test in `tests/` or `web/src/`. Run Python tests with `.venv/bin/python -m pytest -q` and web tests with `npm --prefix web test`.
4. Update the relevant guide when changing a command, API, file format, model path or evaluation method. Describe any reindexing requirements.
5. Run the checks above and review the files in your diff. Include the commands you ran and describe any skipped checks in the pull request.

For UI development, run `./start --no-browser` in one terminal and `npm --prefix web run dev` in another. Open the local Vite URL. It proxies `/api` to the server on port 8766. Rebuild the bundled UI with `make web`.

## Test inference

After `./start --demo` has cached the checkpoint, stop the server and run the optional model checks.

```sh
HF_HUB_OFFLINE=1 AUDIOGREP_TEST_WAV=examples/Recordings/History.flac \
  OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 .venv/bin/python -m pytest -q
```

For a [CUDA installation](docs/operations.md#cuda-installation), use `.venv-cuda/bin/python`. Add `AUDIOGREP_FAST_BENCH=1` to include the eight-window timing experiment. Compare accuracy changes with the [evaluation protocol](benchmarks/README.md). Report the dataset split, device, query count, false positives and misses. Give separate times for startup, indexing, first hit and warm lookup.

## Keep contributions reproducible

- Use `uv lock` for intentional Python dependency changes and update the npm lockfile with changes to `web/package.json`.
- Keep private audio, transcripts, credentials, model downloads and local benchmark results outside Git. See [security and reporting](SECURITY.md).
- Changes to bundled audio or projections need source attribution, permission to redistribute, reproducible preparation steps and updated `assets.sha256` entries. Check the package and container file lists when adding an asset.

Code contributions are made under the project's [Apache-2.0 license](LICENSE). See [NOTICE](NOTICE) for separately licensed assets.
