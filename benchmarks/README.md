# AudioGrep retrieval benchmark

Run these commands at the repository root after installing the project. Each script uses a separate benchmark library under `benchmarks/results/`. Audio, provisional labels and indexes stay out of version control.

## Reproduce the evaluation

1. **Check the whole pipeline** with 140 seconds of speech. The first data preparation still needs the upstream training archives, about 2.8 GB including the development recordings. Keep 7 GB free for all profiles, plus room for the Python environment and model.

   ```bash
   uv run python -m benchmarks.corpus --profile smoke
   uv run python -m benchmarks.run --profile smoke
   ```

2. **Calibrate** on 727.72 seconds. This fits one 64-dimensional PCA projection per candidate layer, evaluates compressed and full CTC scores and writes `benchmarks/results/sweep.json`. The dedicated sweep uses unfiltered top-20 candidates and separately reports the most permissive observed score reaching 90% precision per method. A null threshold means no qualifying operating point.

   ```bash
   uv run python -m benchmarks.corpus --profile calibration
   OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4 uv run python -m benchmarks.sweep
   ```

   Reuse an existing set of five projections with `--projections benchmarks/results`. Running a sweep never replaces the application's projection or changes its thresholds.

3. **Prepare the held-out test** with 60 tracks, 36,018 seconds of speech and 76 queries. Regenerating the WAVs changes their modification times and causes reindexing, so run the corpus builder once per profile.

   ```bash
   uv run python -m benchmarks.corpus --profile full
   uv run python -m benchmarks.labels --profile full
   uv run python -m benchmarks.review --profile full
   ```

   Open `benchmarks/data/full/review.html` locally. Check each word with its context, adjust boundaries and verify. Download the reviewed labels to replace the profile's `labels.json`. Regenerate the sheet to resume a partial review. Each query plays a recording from a separate speaker pool. Listen for missing labels as well as bad boundaries and correct the JSON if an occurrence needs adding or removing. The 16 negative queries are absent according to normalized reference text. Check disputed false positives by ear.

4. **Score the frozen engine**. Running without review is possible, and sets `manually_verified` to false. The `--require-cuda` flag fails early on a CPU-only interpreter. On a CUDA installation use its own Python executable in place of `uv run python`.

   ```bash
   OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4 uv run python -m benchmarks.run --profile full
   ```

   Inspect `benchmarks/results/full.json` for the device, model version, label digest, index size, wall time and query results. Indexing resumes after interruption. Use a fresh `--out` directory for cold indexing times. Add `--report-tag rerun` to write `full-rerun.json` while reusing the same index. Keep the default layer and calibration frozen during held-out testing.

## Interpretation

The default task is cross-speaker, single-word search in a bilingual library. [Google FLEURS](https://huggingface.co/datasets/google/fleurs/tree/70bb2e84b976b7e960aa89f1c648e09c59f894dd) provides Arabic (`ar_eg`) and US English read speech under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Credit Google and the [FLEURS authors](https://arxiv.org/abs/2205.12446). The scripts verify pinned archive and TSV checksums, concatenate and convert audio to 16-bit PCM, normalize reference tokens and crop spoken examples. Derived PCA projections use the first 50 lexicographically sorted training recordings in each language.

- FLEURS separates training speakers from development and test speakers. Archive media use training recordings excluding the 100 PCA files. Calibration and full archive files are distinct. The smoke corpus is a calibration subset. The query pool uses development recordings for smoke and calibration, and test recordings for the full run. The full run excludes calibration and smoke query terms.
- Per language, the full run selects 30 words occurring 1–8 times, favoring longer words and non-initial English capitalized words. Eight absent queries favor near-spellings. Selection uses reference transcripts alone. The resulting 60 positive query terms cover 200 occurrences.
- Reference boundaries start as Nano forced alignments against reference text. They share the tested model's timing biases. Treat accuracy and boundary estimates as provisional until independently reviewed. FLEURS does not establish performance on unscripted, noisy or naturally code-switched media.
- The production report compares exact typed search (`typed_exact`), fuzzy transcript search (`transcript`), experimental packed CTC (`ctc`), fuzzy plus CTC (`typed_hybrid`), independent acoustic search (`audio`) and combined spoken search (`spoken_hybrid`). Each method gets one untimed warm-up. Match top-20 results greedily in rank order to distinct occurrences in the same file with temporal intersection-over-union of at least 0.30. Count duplicates and negative-query hits as false positives. Report micro precision and recall, mean average precision over positive queries, median absolute boundary error, false alarms per query-hour and median query latency. Precision is displayed as zero when there are no hits.
- `recovered_fraction` is the share of transcript misses recovered by the method. Report its numerator and denominator. A null fraction means there were no misses. The acoustic milestone requires at least 10% recovery on these misses at 90% overall precision. This is separate from whole-corpus recall. Never select a threshold using the final test.

## Calibration and scaling observations

The initial CPU calibration measured the following provisional scores over 32 probes and 26 target occurrences. Query inputs were cropped from different recordings using reference timing. Each method's threshold was chosen on this same calibration set.

| Zero-based encoder layer | mAP at 20 | True matches at ≥90% precision | False matches |
| --- | ---: | ---: | ---: |
| 4 | 0.799 | 2 | 0 |
| 8 | 0.916 | 8 | 0 |
| 12 | 0.906 | 12 | 1 |
| 18 | 0.902 | 14 | 1 |
| 23 | 0.719 | 3 | 0 |

Layer 18 returned the most true matches at the target precision. At a threshold of 0.59 it recovered 14 of 26, with 1 false match. Neither dense nor top-eight CTC returned a match under the detector's path-cost test. These findings motivated keeping CTC experimental.

Run the optional scale test independently of the speech model.

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4 uv run python -m benchmarks.scale --hours 10 100 1000
```

This test inserts a known 0.8-second sequence into the last hour of seeded random INT8 embeddings. It checks retrieval and sums search time over sequential 10-hour shards, excluding fixture generation, media I/O, query encoding and transcription. Three repetitions on the development CPU gave medians of 0.123 s, 1.23 s and 12.23 s respectively. Peak process RSS was about 421 MiB. The desktop search also groups frames into shards, with additional memory needed for the model, metadata and mapped files. These figures cannot establish accuracy or end-to-end latency on real 1,000-hour collections.

## First 10-hour diagnostic run

The first GPU run used an NVIDIA RTX 5080 Laptop, Cohere Transcribe 2 Nano at revision `d99838e261282b5198596c33d7a106ca66230ff0` and layer 18. It indexed 36,018.25 seconds of speech in 114.86 seconds. The index occupied 41,981,164 bytes, or 4.20 MB per hour. These are local measurements, and performance will vary by hardware.

The following preliminary results cover 200 occurrences and 16 absent queries. The example clips and boundaries used the model’s own forced aligner, and a human reviewer has yet to verify them. The first report preceded the addition of exact and spoken hybrid modes. Further comparisons on these same recordings are exploratory because the initial results informed product changes.

| First-run search | Found | Extra hits | Precision | Recall | Median lookup |
| --- | ---: | ---: | ---: | ---: | ---: |
| Typed with fuzzy matching | 195 | 475 | 29.1% | 97.5% | 14 ms |
| Spoken acoustic only | 99 | 150 | 39.8% | 49.5% | 155 ms |
| CTC only | 0 | 0 | — | 0% | 78 ms |
| Fuzzy plus CTC | 195 | 475 | 29.1% | 97.5% | 137 ms |

One of five fuzzy-transcript misses was recovered by acoustic search. The Arabic probe `واليابانية` returned `ar_eg_1168.wav` at 112.80–113.68 s, where the reference contains the term and the stored transcript has a gap. The 90% precision condition **was not met** for either first-run search path. Treat this one hit as a candidate to audition. The initial report's `labels.json` SHA-256 was `410987c4b51fbdc9f164f252527cda68369d0292f6508edb7b1d97b2f201f3bc`.

## Additional mixed-language recordings

Use the supplemental profile for separately authorized mixed Arabic-English material. Under `benchmarks/data/supplemental/`, put 16 kHz mono WAV tracks in `media/` and separate speakers' examples in `sources/`. Supply `labels.json` in this form, with timestamps in seconds and an empty truth list for negative queries. Include every matching span across all tracks.

```json
[
  {
    "term": "تحديث Kubernetes",
    "language": "ar_en",
    "probe": {"file": "sources/query.wav", "start": 1.1, "end": 2.4, "verified": false},
    "truth": [
      {"file": "interview.wav", "start": 45.2, "end": 46.5, "verified": false}
    ]
  }
]
```

Run `uv run python -m benchmarks.review --profile supplemental` for listening and `uv run python -m benchmarks.run --profile supplemental` for metrics. Report these results separately. No third-party mixed-language recordings are included.

## Confirmatory queries on the frozen archive

After preparing the smoke, calibration and full profiles, keep the full index idle and run the following from the repository root. Pass `--out benchmarks/results/release` to `score` if that directory contains the original `full-index`. Add `--require-cuda` to fail early on a CPU-only environment.

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4 uv run python -m benchmarks.confirmation prepare
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4 uv run python -m benchmarks.confirmation score
```

Preparation keeps the archive fixed through a directory symlink. It uses the same word-selection rules on FLEURS test references, excludes earlier query terms and prompt IDs across both languages, and selects at most one term per new prompt. It also excludes the standalone satellite example. The resulting 76 distinct probes include 30 positive terms and eight absent terms per language, with 195 target occurrences in total. This tests new terms and recordings on a familiar archive. The FLEURS splits cannot establish whether query speakers also read other prompts used in the first test.

One source for `التاشيرة` carried a 33-word reference in just 2.37 seconds and could not be aligned. Before scoring, we applied a ceiling of five reference words per second to all query sources. This selected a 16.26-second reading of the same prompt. All query terms, target occurrences and other sources stayed unchanged. The local `data/confirmation/review.html` page allows independent review.

Scoring copies the idle index to a temporary directory, validates file fingerprints and model version, and runs the same six searches without indexing. The original index remains untouched. The report is written to `confirmation.json` beside the original reports. Keep search settings frozen before inspecting the results. Reference boundaries remain provisional until reviewed.

## GPU benchmark commands

Use the [CUDA environment](../docs/operations.md#cuda-installation) from the repository root. The FLEURS commands below assume the local Nano checkpoint and the prepared calibration, full and confirmation profiles, including query WAVs. Keep the same shell for these commands.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4 AUDIOGREP_BATCH=8
unset AUDIOGREP_EXACT
PY=.venv-cuda/bin/python
OUT=benchmarks/results/release
```

### Indexed search and scale

`ann_quality` needs an idle `full-index/` and frozen exact-search reports `full-final.json` and `confirmation.json` in `$OUT`. Use the original matching snapshots when available. For a **fresh baseline only**, create them with the next two commands. These write reports for the current checkout and would replace existing baselines.

```bash
AUDIOGREP_EXACT=1 "$PY" -m benchmarks.run --profile full --report-tag final --require-cuda --out "$OUT"
AUDIOGREP_EXACT=1 "$PY" -m benchmarks.confirmation score --require-cuda --out "$OUT"
```

With the snapshots in place, run the quality comparison and optional scale benchmark.

```bash
"$PY" -m benchmarks.ann_quality --require-cuda --out "$OUT"
"$PY" -m benchmarks.ann_scale --hours 2000 --cuda --library "$OUT/full-index" --out "$OUT"
```

The quality comparison builds the approximate nearest-neighbor index on a temporary copy and checks the model, label hashes and archive duration. It writes separate `*-ann.json` reports. The scale run needs about 18 GB of available RAM. It indexes 90 million seeded random frames with real FLEURS excerpts inserted in the final hour. CUDA assigns frames to clusters. CPU retrieval and query encoding plus retrieval have separate timings. Use `--hours 1` for a small check. Synthetic background frames cannot establish accuracy on 2,000 hours of speech.

### Live search and early exit

```bash
"$PY" -m benchmarks.first_match --mode text --require-cuda --out "$OUT"
"$PY" -m benchmarks.first_match --mode audio --preload --scan-all --require-cuda --out "$OUT"
"$PY" -m benchmarks.distill --require-cuda
"$PY" -m benchmarks.cascade --profile full --require-cuda
"$PY" -m benchmarks.gate_recall --require-cuda
```

- `first_match` starts an empty library and times from the import request. The default stops at a correct hit or three completed files. `--preload` excludes loading weights, `--scan-all` waits for live search and `--complete` waits for import. Both `first_match` and `cascade` use one deliberately early Arabic target, so latency depends on file order.
- `distill` evaluates the bundled layer-8 head on calibration data. Adding `--train` fits it on the 100 PCA recordings and **overwrites** `src/audiogrep/exit8.npz`. Keep the same weights for subsequent comparisons.
- `cascade` compares two passes over unindexed audio. `gate_recall` checks the confirmation set against the frozen report and counts labeled midpoints retained by the gate. A retained window still requires a successful final match.

## Optional evaluation against human references

These commands use your own trusted, local benchmark bundle. The public FLEURS runs above are independent of this bundle. Keep the archive, labels, query clips, scoring code and generated reports out of version control. Only use recordings you have permission to process.

The current scorer measures word and phrase retrieval. A transcript can verify whether someone said a word. Evaluating paraphrases, perceived frustration and changes in tone requires [additional human annotations](../docs/meaning-and-tone-plan.md#1-extend-the-existing-benchmark). Those evaluations are future work.

### Input contract

Pass the bundle directory with `--data`. It contains an idle `index/` created with the same model and projection, plus three UTF-8 JSON files. The runner uses a temporary copy of the index. Leave the indexed recordings at their original locations and keep recording basenames unique. Query clip paths can be absolute or relative to the bundle.

| File | Required content |
| --- | --- |
| `labels.json` | An object whose `archive` maps each recording basename to an object with a `source` group label. |
| `queries.json` | An array of text queries. Each entry has `query`, `kind`, `source` and `key`. Each key lists all matching human reference segments as `[basename, start_seconds, end_seconds]` triples. Use `[]` for absent queries. |
| `voice.json` | The same query format, with an additional `path` for the spoken example. Use separate query speakers when testing cross-speaker retrieval. |

For example, a single voice entry could look like this.

```json
{"query":"harbor","kind":"word","source":"group-a","path":"clips/probe.wav","key":[["session.wav",5.2,7.8]]}
```

### Development and held-out runs

Set `BUNDLE` to the input directory. Use the same modes on each split. Freeze the engine and thresholds before scoring the holdout.

```sh
uv run python -m benchmarks.realtest --data "$BUNDLE" --split dev --modes text voice acoustic voice-text
uv run python -m benchmarks.realtest --data "$BUNDLE" --split heldout --modes text voice acoustic voice-text
```

The built-in scorer normalizes queries with AudioGrep and folds ة to ه and ى to ي. It assigns a query to the holdout if the SHA-256 integer digest of its folded UTF-8 text modulo 100 is below 35. The fraction is approximate. Matching terms stay together across modalities. The split does not isolate speakers, recordings or words within phrases. `--split all` combines development and holdout for diagnostics.

The scorer credits a top-20 hit when its midpoint falls inside a matching reference segment, allowing 0.3 seconds on either side. The first matching segment in key order gets credit. Repeated hits on that segment are excluded from precision. This coarse rule differs from the overlap criterion used for FLEURS. `voice-text` searches the reference text for each audio example. `fuzzy` and `broad` enable broader text and voice matching.

The report includes input hashes, split counts, model and device metadata, method options, precision and recall percentages, and first, median and p95 latency including the first call. `source=` groups by the query's source label. `by_archive_source` filters hits and keys by recording source for every query. Use anonymous group labels since they appear in reports. The default output directory is `benchmarks/results/`. Choose a separate file or directory with `--out`.

### Additional words and external scoring

For a second vocabulary check, add `segments` to each archive entry with `ref`, `start` and `end` fields, and a top-level `heldout` array of objects with `ref` and `path`. Supply mono 16 kHz audio up to 30 seconds per held-out clip. The runner selects new words using seed 17431, temporarily crops spoken probes by aligning the supplied transcripts and compares multilingual and automatic decoding. This reuses the original recordings. It cannot measure generalization to new speakers.

```sh
uv run python -m benchmarks.realtest_extra --data "$BUNDLE" --positives 20 --negatives 5
uv run python -m benchmarks.realtest_extra --data "$BUNDLE" --positives 20 --negatives 5 --remaining
```

Use the same counts, device and output directory for both passes. `--remaining` checks the first sample's digest, excludes those terms, then scores the remaining eligible positives with a proportional sample of absent words. The default report directory for this pair is `benchmarks/results/release/`.

Both runners support `--require-cuda` and an optional `--evaluator DIR`. **Only pass a trusted directory.** The runner executes its Python files with your local permissions. The directory must provide `make_queries.py` and `evaluate.py`. The latter exports `LIMIT`, `TOL`, `fold(text)`, `score(hits, key)` returning a dictionary and `summarize(rows)` returning JSON-safe aggregate metrics. For additional words supply `evaluate.tokens(text)` and `make_queries.STOP`. The optional `--wer` flag on `realtest` calls `evaluate.transcript_wer(engine, labels)` over the entire archive, even on a query split.
