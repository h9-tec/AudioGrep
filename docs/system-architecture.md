# AudioGrep Studio system architecture

[Project overview](../README.md) · [Model architecture](model-architecture.md) · [API guide](api.md) · [Benchmark report](../benchmarks/REPORT.md)

AudioGrep turns a folder of recordings into a local, searchable timeline. Every match refers to a file and a time interval in seconds. The browser uses those coordinates to play the recording and export a clip from the original media.

The system has two ways to reach those coordinates. A **library search** reuses timed words and acoustic vectors from an earlier import. A **direct scan** reads the source in order and can return a match before the rest of the file has been decoded. During import, a single search can use both paths.

## Runtime and trust boundary

```mermaid
flowchart TD
    UI["React workspace"] -->|HTTP on loopback| API["FastAPI and Jobs"]
    CLI["audiogrep-studio"] -->|serve| API
    CLI -->|index, list, search| Engine["Engine"]
    CLI -->|scan| Scan["One-off scanner"]
    API --> Engine
    API --> Live["Feed and LiveSearch"]
    Live --> Engine
    Live --> Direct["Direct spoken scan"]
    Scan --> Direct
    Scan --> Media["Local media and captions"]
    Direct --> Media
    Engine --> Media
    Engine --> Model["Local Cohere Nano"]
    Scan --> Model
    Direct --> Model
    Engine --> DB["SQLite and FTS5"]
    Engine --> Files["Timed frame files"]
    Engine --> ANN["Resident FAISS index"]
```

| Entry point | Responsibilities |
| --- | --- |
| [Launcher](../start) and [CLI](../src/audiogrep/cli.py) | Select a Python environment, run a command, or start Uvicorn on `127.0.0.1:8766` by default. The launcher builds missing web assets. The [wheel build](../hatch_build.py) bundles the built UI. |
| [Workspace](../web/src/App.tsx), [API client](../web/src/api.ts) and [editor](../web/src/Editor.tsx) | Select the scope, submit a phrase or audio clip, poll jobs and searches, audition hits and adjust clip boundaries. |
| [HTTP service](../src/audiogrep/api.py) | Serve the UI, validate inputs, run one import job at a time, manage live sessions and deliver previews and downloads. |
| [Engine](../src/audiogrep/engine.py) | Own library state, coordinate indexing, select current recordings and combine search channels. CLI commands call this code directly. |
| [One-off scanner](../src/audiogrep/scan.py) | Walk media in scan order without opening a library. Typed scans prefer usable captions and otherwise transcribe. Spoken scans use acoustic features. The CLI can stop at its hit limit. |

The browser and service run on the same trusted computer. Folder paths are resolved by the service. Host and origin checks limit browser access, but the service has **no user authentication**. Keep it on loopback. The index, transcripts, file paths and preview copies are unencrypted. Use a private data directory and load only trusted local FAISS files.

The [model loader](../src/audiogrep/cohere.py) can fetch the pinned checkpoint on first use. Inference runs locally. A cached checkpoint or `AUDIOGREP_MODEL` supports offline operation after setup. Server startup can warm a cached GPU model and prepare the spoken index in the background. Set `AUDIOGREP_PRELOAD=0` to skip that work.

## From folder to searchable recording

1. **Discover.** `Engine.index` takes a process-local lock and an advisory `writer.lock`. The scanner rejects overlapping library roots, skips hidden entries and symlinked media, and compares each path with the existing database row. Ready files with matching fingerprints, versions and structurally valid frame files skip inference.
2. **Publish captions.** [Sidecar discovery](../src/audiogrep/captions.py) prefers a matching SRT, then VTT, then a language-tagged sibling. Up to four workers read sidecars before the transcription queue. Caption words inherit estimated times from cues. They can produce early hits even while automatic transcription is pending.
3. **Decode.** [Media handling](../src/audiogrep/media.py) reads mono 16 kHz PCM16 WAV and FLAC directly with libsndfile. Other supported inputs use FFprobe and FFmpeg. The first audio stream becomes mono 16 kHz float samples. Each 30-second window advances by 28 seconds.
4. **Encode and merge.** Nano produces timed words, acoustic vectors and compressed alignment scores. Silent windows skip inference and preserve their place on the timeline. The two-second overlap contains 25 frames. The preceding window supplies 13 and the next supplies 12. Word merging favors the side with more context and suppresses competing overlaps.
5. **Commit.** The writer checkpoints completed windows of long files, writes a staged frame file and rechecks the source fingerprint. It renames the frame file before committing the timed transcript, positive FTS row and `ready` status together in SQLite. The writer then retires checkpoints and temporary acoustic caches.
6. **Prepare lookup.** Once the queue finishes, the engine updates the optional spoken index across ready recordings. A failed file gets its own error and the queue continues.

A priority request can interrupt a recording at a batch boundary and put it back in the queue. Cancellation leaves unfinished work resumable. A rescan still reads the recording to assemble its timeline, but can reuse completed inference checkpoints. The overlapping windows provide progressive results from an offline model. A later batch may revise words near a seam.

## Search while work is in progress

[Jobs](../src/audiogrep/api.py) owns the import thread. Its [Feed](../src/audiogrep/live.py) tracks pending IDs, changed recordings, partial words, coverage and priority. Each live search has a worker and a snapshot. Polling reads the snapshot without rerunning the search.

```mermaid
sequenceDiagram
    participant UI as Browser
    participant API as Jobs
    participant W as Import worker
    participant F as Feed
    participant S as LiveSearch
    UI->>API: Import folder
    API->>W: Start indexing
    API-->>UI: Job ID
    W->>F: Publish queue and caption changes
    UI->>API: Search active scope
    API->>S: Start search worker
    API-->>UI: Live search ID
    loop While the search is active
        W->>F: Publish batch or completed file
        F-->>S: Notify readers
        S->>S: Update bounded results
        UI->>API: Poll live search ID
        API->>S: Read snapshot
        S-->>API: Hits, progress and completion
        API-->>UI: Current snapshot
    end
    UI->>API: Release live search ID
```

- **Typed sessions** combine indexed hits with in-memory partial words. A change event refreshes the affected files. A normal completion runs the final durable search. Partial words never enter FTS.
- **Spoken sessions** first query ready files covered by the resident index. Remaining ready files are grouped at 256 files or ten hours of accumulated duration. Queued files use [direct matching](../src/audiogrep/direct.py), with a status recheck in case the writer has finished them. A single-window first batch reduces time to the first result. Subsequent batches retain two query lengths of context and assign seam hits by midpoint.
- **Scheduling** gives an active spoken scan up to 1.5 seconds of priority at import checkpoints. Later batches share the model lock. A per-file claim coordinates simultaneous scans. A complete, query-independent cache is published by rename and retired after full indexing, deferring deletion while claimed.
- **Lifetime** is per server process. Large audio searches can also return a live ID while the resident index is unavailable or covers a different scope. The API allows eight active sessions. Clients should release a session when finished. After 90 seconds without polling it expires. Cancelling an import and releasing one search are separate actions.

Live snapshots keep the strongest non-overlapping hits seen so far. A direct acoustic hit may lack transcript context. Repeating the query after the import completes can change the ranking because the hybrid verifier then has timed words for those files.

## Durable and disposable state

The data root defaults to `~/.local/share/audiogrep-studio`. Override it with `AUDIOGREP_HOME` or the CLI's `--data-dir`. Model weights live separately.

| Relative path | Contents and lifetime |
| --- | --- |
| `library.sqlite` | SQLite in WAL mode. Folder and file metadata, status, compressed timed words and subtitle rows. FTS5 stores normalized text under positive file IDs for transcripts and negative IDs for captions. |
| `frames/<id>/<key>.bin` | Authoritative 80 ms records. Each has 64 signed INT8 acoustic values, eight little-endian UINT16 nonblank CTC IDs and nine UINT8 costs including blank. Total 89 bytes per frame. |
| `partial/<id>/<key>/<offset>.npz` | Restartable window output keyed by sample offset. A staged frame file remains separate from the published file. |
| `fast/<id>/<key>.i8` | Temporary acoustic-only vectors from a complete direct scan. Incomplete scans never publish a cache. |
| `spoken.faiss` and `spoken.json` | Rebuildable candidate index, format version, source storage paths and SHA-256 digest. A mismatched pair is ignored on restore. |
| `preview/<id>/` | Cached waveform peaks and playback conversions. [Clip export](../src/audiogrep/media.py) re-encodes the selected range from the original source. |

The key derives from the source size and nanosecond modification time plus the library format and model version. The model version identifies the checkpoint, encoder layer and projection. A changed source or model triggers regeneration on rescan. Caption changes are tracked separately. A file replacement that preserves size and modification time can escape detection. Missing sources are excluded from ready searches. Removing a folder purges its managed files and clears the shared candidate index, leaving original media in place.

The spoken index tracks each file ID's current frame path. New recordings can be appended. Up to eight stale entries are removed individually before replacements are added. More stale entries trigger a rebuild. Multiple queries can share an immutable index. A writer waits for active readers to finish before mutating it. During that mutation a lookup can fall back to the frame files.

## Query execution

```mermaid
flowchart TD
    T["Typed phrase"] --> F["FTS5 candidate files"]
    F --> W["Timed word verification"]
    Q["Spoken example"] --> E["Query encoder"]
    E --> A{"Usable ANN index?"}
    A -->|Yes| I["Filtered IVF search"]
    A -->|No| B["Flat search in bounded shards"]
    I --> V["Time-offset votes"]
    B --> V
    V --> D["Subsequence DTW"]
    E -->|Hybrid| P["Decoded spellings"]
    P --> H["Verify transcript intervals"]
    D --> H
    D --> R["Rank and suppress overlaps"]
    W --> R
    H --> R
    R --> M["File, interval, context and evidence"]
```

### Text and captions

[Text search](../src/audiogrep/text.py) uses Unicode normalization, case folding, Arabic mark removal and selected alef and digit mappings. Typed search expands selected final `ة/ه` and `ى/ي` variants in Arabic words of four or more letters. It preserves original spellings for display. FTS narrows the file set. Timed token matching checks order, whole words and a duration bound.

Fuzzy mode chooses a rare anchor, expands similar vocabulary terms with RapidFuzz and examines windows one token shorter or longer as well as the original length. This costs more and can introduce unrelated results. The [experimental CTC detector](../src/audiogrep/ctc.py) is a separate, disabled-by-default text channel.

### Acoustic candidates and timing

[Retrieval](../src/audiogrep/retrieval.py) enables approximate nearest-neighbor search at two hours of ready media. It samples up to 131,072 frames from at most 256 recordings. [FrameIndex](../src/audiogrep/ann.py) trains up to 4,096 inverted lists and probes up to 16 per query frame. CUDA can accelerate list assignment during construction. Search uses a CPU-resident FAISS index.

Each non-silent frame carries a signed 64-byte direction code and an eight-byte label packing file ID and local frame offset. Search scopes filter labels **before** choosing neighbors. More than 16 disjoint file-ID ranges, incompatible storage signatures, an active index mutation or `AUDIOGREP_EXACT=1` can route matching to a flat search instead. The flat path processes up to 500,000 frames per shard, overlapping splits inside a recording.

[Acoustic search](../src/audiogrep/acoustic.py) takes up to 512 neighbors per query frame. Neighbors vote for a start time by subtracting the query offset. Staggered time buckets reduce boundary effects. Up to 200 regions per lookup or shard receive subsequence dynamic time warping (DTW) against the original vectors. DTW tolerates local speed changes and returns a start, exclusive end and similarity. Even the flat path limits the regions sent to DTW, so it cannot guarantee exhaustive phrase recall.

### Spoken verification and ranking

The service accepts 0.3–8 seconds before silence trimming. Acoustic-only search uses the partial encoder and a default similarity threshold of 0.59. Hybrid search collects candidates down to 0.35, then follows one of two paths.

- **Multilingual.** Automatic, English and Arabic prompts share an encoded example. A decoded phrase needs a timed transcript match overlapping acoustic evidence before it can expand to other occurrences. A failed proposal can trigger a retry with 40 ms removed from each edge.
- **Short Arabic examples.** For 0.2–1.2 seconds after trimming, [consensus verification](../src/audiogrep/consensus.py) can use six crop and padding variants with automatic and Arabic prompts. By default, at least 70% of sampled letters across up to 16 ready transcripts must be Arabic. Agreement and local DTW support individual word intervals. Ambiguity restricts expansion.

Independent acoustic matches at 0.70 or higher can survive default hybrid verification. Broad mode lowers the independent threshold to 0.43. For indexed results, `text.fuse` groups hits overlapping by at least half the shorter interval and sums each channel's weighted reciprocal rank, `weight / (60 + rank)`. Default weight is 1, fuzzy is 0.3 and CTC is 0.6. The displayed score is the strongest channel score. Treat it as a similarity signal. Only the internal fusion rank determines the final indexed order.

## Capacity and failure modes

At 12.5 frames per second, 2,000 hours represent about 90 million frames. The frame files alone use about **8.01 GB**. The candidate index adds up to **6.48 GB** of codes and labels before allocation overhead. Budget separately for transcripts, model weights, previews, checkpoints and temporary index copies. Loading and verifying a multi-gigabyte index has a cold-start cost.

Timing `acoustic.lookup` measures neighbor search, voting and DTW on an encoded example. End-to-end latency also includes query decoding, feature extraction, any hybrid verification, HTTP and UI polling. An unseen recording requires reading the media. The optional [early-exit gate](../src/audiogrep/cascade.py) can reject direct-scan windows at block 8 before block 18, which saves computation at the risk of missed matches. These decisions depend on the query and never populate the reusable cache.

For regressions, start with the [live lifecycle tests](../tests/test_live.py), [direct scan seams](../tests/test_direct.py), [ANN scopes](../tests/test_ann.py), [index recovery](../tests/test_retrieval.py) and [Arabic verifier tests](../tests/test_consensus.py).
