# AudioGrep Studio evaluation

**Scope.** The public speech figures describe FLEURS read speech. The retrieval model also aligned the written references, so timing agreement can be optimistic. These measurements predate the short-query Arabic verification changes and cannot establish performance on dialect-heavy conversations. For a separate evaluation on your own recordings, use the [human-reference protocol](README.md#optional-evaluation-against-human-references).

## Search speed and model changes

All runs below used an NVIDIA GeForce RTX 5080 Laptop GPU and four OpenMP threads. See the [measurement summaries](search-measurements.json).

| Warm search across 10.005 hours of FLEURS, 76 confirmation probes | Median | 95th percentile | Precision | Recall |
| --- | ---: | ---: | ---: | ---: |
| Hybrid speech, including WAV read and model inference | 42.07 ms | 74.89 ms | 86.5% | 85.6% |
| Acoustic only, including WAV read and model inference | 20.56 ms | 25.95 ms | 58.6% | 48.7% |
| Candidate lookup and temporal scoring on a precomputed query | 3.43 ms | 4.37 ms | — | — |

These measurements exclude browser, HTTP and startup. Hybrid search found 167 of 195 reference occurrences, with 26 extra hits. This equals the result after the earlier timestamp correction. On the first 76 probes on the same archive, the corresponding result was 156 of 200 with 33 extras, 47.65 ms median and 91.90 ms p95. Building and saving the additional candidate index from existing features took 3.98 s. That excludes audio processing.

**Unprocessed audio.** A 49,216-parameter linear head trained on 100 separate Arabic and English FLEURS clips projects block 8 to the 64-dimensional block-18 retrieval space. The backbone stays frozen. A threshold of 0.36 selects which windows continue to block 18. Across 76 confirmation probes the gate skipped 59,281 of 99,408 query-window pairs (59.6%). All 195 reference midpoints survived, including two bypassed by the long-query rule. This only measures pruning. The final matcher can still miss those words.

One preloaded direct scan for an intentionally early Arabic target took 24.44 s for all 10 hours with the gate, versus 26.07 s without it. The first correct hit took 239 ms versus 260 ms. Both returned two correct intervals and one wrong interval, missing one occurrence. The target starts 47.98 s into the first file. A later target takes longer. In separate empty-library API tests with preloading and 50 ms polling, the first correct hit appeared after 341 ms by spoken example and 982 ms by text. These are single observations, not latency guarantees.

**Synthetic scale test.** The index contained 90 million INT8 frames, equivalent to 2,000 hours by frame count. Most frames were random vectors. We inserted real matching excerpts into the final hour and tested 24 independent spoken probes. Precomputed lookup took 15.23 ms median and 24.25 ms p95. From decoded PCM through acoustic results it took 28.55 ms median and 39.27 ms p95. This excludes file input, metadata, transcript verification and network time. The matcher recovered 15 of 24 targets. This is a computational stress test. It cannot establish accuracy or initial processing time on a real 2,000-hour collection.

## Historical baseline on 10 hours of FLEURS

The original spoken search did not meet the target of recovering 10% of fuzzy-transcript misses at 90% overall precision. The number of misses is too small for a reliable estimate of recovery.

These queries were selected before scoring against a copy of the existing index. They use distinct terms and prompts from the first run. Of the 76 clips, 60 have one or more reference occurrences and 16 are distractors. The 60 positive terms have a total of 195 labeled occurrences. The archive contains 60 recordings of Arabic and US English read speech from [Google FLEURS](https://huggingface.co/datasets/google/fleurs). These are two sets of queries against the same archive.

| Method at 20 results | Found | Extra hits | Precision | Recall | Warm median |
| --- | ---: | ---: | ---: | ---: | ---: |
| Exact text | 187 | 7 | 96.4% | 95.9% | 1.60 ms |
| Spoken hybrid | 166 | 27 | 86.0% | 85.1% | 172.75 ms |
| Spoken acoustic only | 95 | 67 | 58.6% | 48.7% | 153.87 ms |
| Fuzzy text | 193 | 556 | 25.8% | 99.0% | 13.46 ms |
| CTC only | 0 | 0 | — | 0% | 65.09 ms |
| Fuzzy text with CTC | 193 | 556 | 25.8% | 99.0% | 141.33 ms |

In the frozen evaluation, spoken hybrid retrieved four of eight occurrences missed by exact text and zero of two missed by fuzzy text. Acoustic-only search retrieved one of those two. English spoken precision and recall were 91.4% and 81.3%. Arabic spoken precision and recall were 82.1% and 88.5%. Neither default method returned any hits on the 16 absent queries.

**Boundary change after evaluation.** One Arabic match for `الاربعاء` contained a long pause in the transcript timestamp. For a strong acoustic match, the application now uses the acoustic interval if the transcript interval is over twice as long. A replay of all 152 spoken queries changed only this span, from 281.50–284.56 s to 281.44–282.24 s. This produced 167/195 correct hits with 26 extra hits (86.5% precision, 85.6% recall). The improved figures include a correction prompted by inspecting this test, so use the frozen table for evaluating generalization.

## Earlier experiments

- On the original 76 queries and 200 labeled occurrences, exact text found 189 with three extras (98.4% precision, 94.5% recall). Spoken hybrid found 156 with 33 extras (82.5% precision, 78.0% recall). Its retry with 40 ms removed at both ends recovered 13 additional hits. On the separate 32-query calibration set, the retry improved 22/26 to 23/26 with zero extra hits.
- The first cold index on an NVIDIA GeForce RTX 5080 Laptop GPU took 114.86 s for 36,018.25 s of audio. The revised index was rebuilt before scoring and occupied 41,981,164 bytes, or 4.20 MB per hour, excluding model weights, recordings and previews. A zero time in a cached rerun measures the unchanged-file scan. Timed searches exclude cold model and compiler startup, browser traffic and playback.
- The Casa Branca demo is a separate illustration of recovery from a spelling error. It uses a second reading of the same sentence and is excluded from the reported tests.

## Limits and reproducibility

Reference targets use normalized **written** words and provisional timings produced by forced alignment with the same model under test. Timing agreement can be optimistic. Some spoken equivalents such as “organisation” and “organization” count as different targets. Review the generated listening sheets before making commercial accuracy claims. Natural Arabic-English code-switching, noisy interviews and large real-world customer archives still need separate evaluation.

See the [protocol and reproduction commands](README.md) and [machine-readable measurements](measurements.json). The local unabridged reports are in `benchmarks/results/release` under `full-final.json` and `confirmation.json`. The timing replay uses `python -m benchmarks.recheck` with these two files, the matching `full-index` and both generated data profiles. It writes separate `*-boundaries.json` reports and leaves the frozen results intact.
