# Security and private recordings

Run AudioGrep on a trusted, single-user machine. The server listens on loopback and has no login. Anyone able to make local requests can operate the library, import paths accessible to the process, play files and export clips.

## Protect the workspace

- Keep the server on loopback. Host and browser origin checks reduce cross-site access. They do not authenticate local processes. Avoid public tunnels and shared proxies.
- Run as an unprivileged user. Only open trusted recordings, model files, indexes and benchmark inputs. The optional benchmark evaluator loads Python code with your account's permissions.
- Keep the library, model cache and export directory private. Use read-only media mounts when possible and keep FFmpeg and dependencies up to date.

## Data handling

AudioGrep performs inference locally. Installation and model downloads use the network. Set `HF_HUB_OFFLINE=1` with a cached model for offline inference. See the [operations guide](docs/operations.md#configure-a-library) for paths and overrides.

The library under `AUDIOGREP_HOME` stores unencrypted file paths, transcripts, timestamps, acoustic features, indexes and playback previews. Uploaded search clips are processed using temporary storage. Export files are created in a temporary directory for download. An interrupted process can leave temporary files behind.

Removing a folder clears its library data and preserves original media. This does not securely erase storage, backups or downloaded clips. Logs, CLI results, error messages, screenshots and evaluation reports can also identify speakers or reveal text and paths.

## Report a vulnerability privately

Use the repository's **Security → Report a vulnerability** option if available, or contact the maintainer through a private channel. Include the affected version or commit, operating system, impact and minimal reproduction with synthetic data. Keep exploit details, recordings, transcripts, local paths and credentials out of public issues.
