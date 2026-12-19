# Future work on meaning and tone search

**Deferred pending evaluation data.** AudioGrep currently supports text and pronunciation search. The Tahqiq references available for evaluation cover spoken words and segments. We still need passage relevance judgments, listener ratings of frustration and continuous conversations with labeled changes in tone.

All proposed commands, API routes, model changes and performance targets below describe future experiments. The effort estimates cover engineering time only. No release date has been set.

[Current system](system-architecture.md) · [Current model](model-architecture.md) · [Existing benchmark](../benchmarks/README.md) · [Data handling](../SECURITY.md)

## What a user should be able to find

> Find the moment a caller starts sounding frustrated after a delivery delay.

A useful result opens the original recording at the change in tone. It offers a few seconds of earlier context, shows the words about delivery and identifies whose turn changed. The listener can check the evidence. The product makes no claim about the speaker's private feelings or what caused the change.

The first Meaning prototype could reuse Tahqiq's Arabic speech references. The scorer and prototype would take an estimated 6–9 engineering days, plus data review. Measuring how many misses come from transcription would help decide whether to train a direct speech model.

Build this in three independently useful steps.

| User action | Evidence needed | Earliest milestone |
| --- | --- | --- |
| Search for “late delivery” | The passage describes a delivery arriving late, even in another language | 2 |
| Filter for “sounds frustrated” | A listener would hear frustration in the relevant turn | 3 |
| Find “started sounding frustrated after a delay was mentioned” | A time-ordered mention and a change from an earlier, comparable turn by the same speaker | 4 |

The first UI uses a text query and explicit filters. Free-form interpretation of compound requests can follow once the filters work. Customer and agent roles require channel metadata or confirmed role labels. With anonymous speaker separation, show “Speaker A” and “Speaker B”.

## 1. Extend the existing benchmark

**Estimate 2–3 engineering days for the benchmark harness.** Recruiting listeners and labeling recordings take additional time.

Use the [local evaluation bundle](../benchmarks/README.md#optional-evaluation-against-human-references) built from Tahqiq. Keep its word and voice queries unchanged as regression tests. Join segment IDs to the local manifests for source, dialect where known and audio hashes. Keep the audio, manifests, references and per-query evidence private.

| Reuse now | Add for this task |
| --- | --- |
| Arabic reference transcripts, segment IDs and times | Independent paraphrases and judgments of which passages answer each query |
| Existing indexed ASR words | A reference-text run on the same intervals, to isolate transcription errors |
| Source and dialect tags | A separate unknown bucket for missing dialects and independent English and mixed-speech tests |
| Original audio clips | Listener judgments for perceived frustration and uninterrupted speaker turns for changes in tone |

**Start with a 30-query development pilot.** Have a fluent reviewer write 20 Arabic paraphrases about subjects actually present in the original archive, with minimal wording overlap, plus 10 plausible absent requests. Include near misses such as a different person, reversed decision or changed amount. A second reviewer checks all relevant intervals and verifies absences by meaning. Keep these judgments separate from the lexical answer keys. A missing word can still have a matching paraphrase.

**Reserve the second archive for confirmation.** Before tuning, check for repeated audio hashes, source episodes, speakers where known and related query families. Independently label confirmation queries. Distinct hashes alone cannot prove different speakers. Exclude uncertain speaker identities from any speaker-independent claim. Use these benchmark sets only for evaluation. Train the proposed heads on separate, authorized data.

**Respect segment boundaries.** The reconstructed files insert pauses and can place unrelated speakers next to each other. For the first comparison, evaluate one source segment at a time. Use the same time boundaries for reference and ASR text, assigning ASR words by midpoint. Never join shuffled segments into a semantic passage or treat an artificial pause as a change of tone. Evaluate natural pauses and transitions on uninterrupted recordings with reliable speaker labels.

Start with these **invented fixtures**. Use them to test scoring logic. Human listeners must label real audio for quality measurements.

| Query or filter | Test case | Expected behavior |
| --- | --- | --- |
| “delivery delay” | “الشحنة كان المفروض توصل امبارح ولسه ما وصلتش” | Retrieve the relevant interval despite the language change |
| “wants a refund” | “I don't want a refund. Please send a replacement.” | Reject the negated request |
| “sounds frustrated” | A calm speaker quotes an angry customer | Do not infer frustration from the words alone |
| “frustrated about delivery” | The delivery is on time. The speaker sounds frustrated about a duplicate charge later. | Reject the unrelated pair |
| “became frustrated” | One calm speaker followed by a different, frustrated speaker | Reject the transition |

**Expanded evaluation.** After the Arabic pilot, aim for 120 queries across English, Egyptian Arabic, Gulf Arabic and mixed speech, with 30 queries per group. Include 30 verified absent queries across those groups. Start with 300 separately labeled turns for tone, including quiet frustration, excited speech, noise and overlap. Expand the sample before making per-dialect claims.

**Labels.** Record anonymous conversation and speaker IDs, start and end times, topic, relevant query IDs and separate tone labels. Have three fluent listeners independently label each tone example as “sounds frustrated”, “doesn't sound frustrated” or “unclear”. Keep disagreements, measure agreement and report the ambiguous fraction. Label transitions separately with an onset interval. Use audio with surrounding turns, without model suggestions.

**Split.** Separate conversations, speakers and paraphrase families before training. Keep development and final evaluation independent. Use development data to set thresholds. Freeze the model revisions, thresholds and scoring rules before opening the final set. Keep any training corpus separate from both. Store private inputs and evidence outside Git.

**First deliverable.** Add a deterministic scorer under `benchmarks/` with synthetic cases for duplicates, missing results, negation, speaker switches and unknown labels. Save per-query predictions and reference IDs locally so a reviewer can replay every miss. A single aggregate score cannot explain a failed search.

## 2. Ship Meaning as the first usable feature

**Estimate 4–6 engineering days.** Start with typed queries over stored words. No Nano retraining or second audio pass is required for this stage on an already transcribed library.

```text
Timed words or captions → overlapping passages → multilingual E5 → semantic index
Typed query             → multilingual E5      → nearest passages
                                                 ↓
                             verify intent → merge overlaps → play source
```

1. **Build passages.** Read the timed words in [engine.py](../src/audiogrep/engine.py). Start with 12 seconds of speech every six seconds. Snap boundaries to words and split long silences. Prefer the finished transcript. Use timed captions where available while importing, then replace provisional passages. Keep source, file ID, time range and word offsets.
2. **Embed locally.** Pin a revision of [multilingual E5 Small](https://huggingface.co/intfloat/multilingual-e5-small). The model produces 384-dimensional embeddings. Use its `passage: ` and `query: ` prefixes for both languages and normalize vectors. Start with exact FP32 search as the reference. Measure the loss before using INT8 or approximate search.
3. **Retrieve.** Add a separate FAISS index in a proposed `semantic.py`. The [spoken index](../src/audiogrep/ann.py) assumes 64-dimensional acoustic frames. Filter by folder and file before selecting neighbors. Compare semantic-only ranking with a union of semantic and lexical candidates. Keep paraphrases eligible even when they share no keywords.
4. **Verify.** Start with 50 candidates. Compare a local multilingual reranker over the top 20 against retrieval alone. Test negation, quoted speech, changed decisions and wrong amounts. Tune a no-result threshold on development data. Merge overlapping hits and return a playable passage with its actual words. Avoid claiming word-level timing for an idea.
5. **Expose the feature.** Add a Meaning tab in [SearchBar.tsx](../web/src/SearchBar.tsx), a proposed `search --semantic` CLI option and a proposed `POST /api/search/meaning` route. Keep the [existing result fields](api.md), add evidence labels and return coverage. Leave default queries unchanged.

### Search while the archive grows

Backfill existing transcripts in resumable batches. For new media, schedule indexing when a file finishes. For long recordings, consume stable words from [Feed.publish](../src/audiogrep/live.py) so the first passage is searchable before the file finishes. Hold the unsettled overlap back and reconcile provisional results after the final word merge. Prioritize files the user selects.

Keep a versioned SQLite manifest keyed by file fingerprint, timed-text digest, segmentation version and model revision. Publish completed batches through the current writer lock. Hide expired entries immediately on replacement or removal. Rebuild a corrupt index from stored passages. Cancel, restart, deletion and changing caption files all need tests.

Display **searched duration / total duration** and whether results are provisional. An empty partial search means “no matches so far”. New recordings without captions still require an audio pass.

## 3. Test perceived frustration on demand

**Estimate 4–7 engineering days once labeled audio is available.** Start with an optional filter on Meaning results. Only read the highest-ranked passages and nearby context. This bounds the extra work for a first query. It can miss relevant turns outside the shortlist, so evaluate the complete search too.

| Experiment | Input | What it tests |
| --- | --- | --- |
| Words only | Transcript and previous turn | How much complaint language predicts listener labels |
| Voice only | Original audio, pitch, energy, speaking rate and pooled Nano states | Whether vocal delivery adds information |
| Combined | Separate voice and word scores with preceding context | Whether fusion improves precision at the same recall |

Use separate call channels where available. Start with single-speaker turns and skip overlapping or uncertain turns. Compare changes against the same speaker's earlier delivery when possible. Test loud but cheerful speech and calm complaints explicitly. A complaint alone cannot satisfy a vocal-tone filter.

The existing 89-byte [frame record](model-architecture.md#what-gets-stored) stores compressed search features. It does not contain full encoder states or the original waveform. For older libraries, reopen the source for this experiment. For new imports, test pooling features during the regular encoder pass. Cache only versioned interval scores and quality flags locally. Clear them with the recording.

Start with a small linear classifier on statistics pooled per turn from frozen Nano blocks 4, 8, 12 and 18. Train and calibrate using separate training and development speakers. Compare against the simple pitch, energy and rate baseline. [Call-center research](https://arxiv.org/abs/2310.04481) motivates testing speech and transcript features separately. [Arabic speech emotion research](https://peerj.com/articles/cs-4021/) highlights the need for cross-dialect testing.

Show “sounds frustrated” or “uncertain” with replay. Keep pending analysis distinct from a negative result. An archive-wide tone-only search requires its own background pass and coverage indicator. Defer that pass until measured demand and compute cost justify it.

## 4. Locate changes in the same speaker's tone

**Estimate 3–5 engineering days for separated channels.** For mixed mono calls, first measure how reliably speaker diarization can identify who spoke when.

Start by comparing two preceding usable turns with two subsequent turns from the same speaker. Tune the minimum change and persistence on development calls. Use the first sustained change as the proposed onset. Abstain when the baseline, audio quality or speaker identity is unreliable.

For “after delivery delay”, require the delivery mention to precede the change within a configurable window, initially 30 seconds. Show both timestamps. For “frustrated about delivery”, require the relevant speech to be about that issue. Proximity alone is insufficient. Keep these two operators distinct.

## 5. Research direct speech-to-meaning retrieval

**Timebox 1–2 weeks for the first experiment after the transcript baseline.** Run this independently of the tone work.

1. Use the existing [Nano extraction path](../src/audiogrep/cohere.py) to compare hidden states from blocks 8, 12, 18 and 23. Keep Nano frozen. Pool masked speech frames and project each segment to a normalized 384-dimensional vector.
2. Train on authorized speech and aligned reference text. Distill E5 passage embeddings and use a contrastive objective with verified paraphrases and hard negatives. Include opposite intents, similar names and changed numbers. Use E5 to embed typed queries.
3. Compare the same queries against reference-text embeddings, ASR-text embeddings, direct speech embeddings and a combination. Measure failures due to transcription separately. Compare block 18 with block 23 before paying for the last five blocks.
4. Keep the existing block-8 gate limited to pronunciation search. It can discard semantically relevant paraphrases. A direct speech index needs its own validation. Test a decoder-free path for new media and retain the transcript path for users who want words and captions.
5. Use RunPod only for experiments with approved data. Record hardware, runtime, cost per processed hour and model hashes. Keep private recordings local. Stop the job and release the GPU after each run.

The [SONAR research](https://arxiv.org/abs/2308.11466) provides a precedent for teacher–student speech and text alignment. Whether Nano preserves enough information for this task is an open question.

## How to decide what ships

These are **proposed pilot targets**, with no measured results yet. Freeze them before final evaluation. If a target fails, keep the affected feature experimental and inspect the failure cases before changing the model.

| Decision | Proposed test |
| --- | --- |
| Enable Meaning | At least 85% of positive queries have a relevant passage among the first five. At most 5% of absent queries produce any hit. Beat the strongest existing text baseline on paraphrases. |
| Enable frustration filtering | At least 85% precision and 60% recall on independently sampled, clearly labeled turns. Require better precision than words alone at matched recall. Report abstentions and misses. |
| Enable combined search | The top 50 semantic candidates include at least 90% of labeled joint events. Final results reach 85% precision and 60% recall across complete held-out calls. |
| Enable transitions | At least 80% event precision and 60% recall within five seconds of a labeled onset on the correct speaker. No detections on the deterministic speaker-switch fixtures. |
| Adopt a direct speech head | Match the transcript baseline within two percentage points on the top-five metric and preserve the absent-query limit while cutting full first-pass time by at least 20%. Otherwise retain the transcript baseline and evaluate any accuracy gains as a separate hybrid option. |

**Scoring.** Review complete held-out calls before retrieval. Mark minimal supporting passages and acceptable playback boundaries. Count a hit only in the right recording with the requested meaning and speaker where applicable. Require temporal intersection over union of at least 0.30 for passage matches. For transitions use the onset rule above. Match predictions to references one-to-one, count unmatched duplicates as false positives and count abstentions on clear positives as misses. Report ambiguous examples separately. Include event precision, recall, false alarms per audio hour, raw counts and confidence intervals grouped by conversation. Break down English, Arabic varieties, code-switching, noise and unseen speakers. Small pilot groups are insufficient for production claims.

**Latency and scale.** Benchmark on the same hardware at 10 and 100 real hours before testing 2,000 hours. With a six-second stride, 2,000 hours yield roughly 1.2 million passages. At 384 dimensions, vectors alone require about 1.84 GB in FP32 or 461 MB in INT8. Add SQLite, FAISS, model and working memory separately. Use generated vectors for stress tests only.

Target **under 100 ms warm p95** for initial Meaning results on the 10-hour pilot, including query encoding and lookup. Measure verified results separately. Log cold load, time to first correct playable hit, full import time, transcript backfill throughput, time to first tone result, p50/p95 latency and peak memory. Do not extrapolate warm lookup to unprocessed recordings. The 2,000-hour target remains unverified until tested on real media.

**Release process.** Run offline fixture tests with `make check` and package validation with `make package`. Run real-model comparisons separately with pinned versions and held-out inputs. Save a local, versioned JSON report with anonymized IDs, interval scores, decisions, errors, timings and model revisions under the ignored `benchmarks/results/` directory. Keep raw audio and conversation text out of logs. Retain separate feature switches so a failed model update can be disabled without rebuilding Text or Sound.

## Possible first experiment

Read the existing bundle from a local path and use a disposable copy of its idle index. Add the semantic judgments as a separate file keyed by query and source segment ID. Implement a scorer and fixtures. Compare exact text, fuzzy text, E5 on reference text and E5 on ASR text on the same 30 development queries. Inspect cases where the reference run succeeds and ASR fails before deciding to train a speech head. Deliver a replayable table of correct hits, missed paraphrases, contradictions and false alarms, plus a separate backfill timing. Keep the confirmation set closed during this comparison.
