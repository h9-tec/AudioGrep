# AudioGrep model architecture

[Project overview](../README.md) · [System architecture](system-architecture.md) · [Benchmark protocol](../benchmarks/README.md)

AudioGrep uses one **frozen Cohere Transcribe 2 Nano** checkpoint. A normal import runs all 24 encoder blocks to produce timed words and reusable acoustic features. A spoken scan can stop at block 18. An optional learned gate at block 8 decides which windows of unindexed audio need those next ten blocks.

All block numbers below are **zero-based**. Block 8 is the ninth block. In Transformers, hidden state 0 precedes the first block, so the code reads states 9 and 19 for blocks 8 and 18.

| Component | Origin | Role |
| --- | --- | --- |
| Feature extractor, encoder, alignment heads, decoder | Frozen [Nano checkpoint](https://huggingface.co/CohereLabs/cohere-transcribe-2.0-nano/tree/d99838e261282b5198596c33d7a106ca66230ff0) | Extract speech features, transcribe and align words |
| [Block-18 projection](../src/audiogrep/nano-layer18.npz) | Principal component analysis (PCA) fitted on speech | Map 768 features to 64 coordinates for final acoustic matching |
| [Block-8 exit head](../src/audiogrep/exit8.npz) | 49,216 parameters fitted by AudioGrep | Predict the block-18 retrieval representation for early screening |
| [Inference paths](../src/audiogrep/cohere.py) and [gate](../src/audiogrep/cascade.py) | AudioGrep code | Share encoder work, stop at an intermediate block or continue selected rows |

The checkpoint revision is `d99838e261282b5198596c33d7a106ca66230ff0`. AudioGrep loads it in evaluation mode and runs inference with gradients disabled. It uses BF16 on CUDA devices that support it and FP32 otherwise. INT8 quantization applies to retrieval vectors. Nano's backbone weights stay frozen throughout projection fitting and distillation.

## One window through Nano

[Media decoding](../src/audiogrep/media.py) supplies mono 16 kHz PCM in windows of up to 30 seconds with a 28-second stride. Bidirectional attention can see the entire window. Live results arrive as windows finish, without a causal streaming encoder.

```mermaid
flowchart TD
    accTitle: One encoder pass during a library import
    accDescr: Block 8 provides alignment logits. Block 18 supplies boundary refinement and acoustic vectors. The decoder uses the final encoder output. Both alignment heads help time the decoded words.
    mel["128-bin log-mel features · 10 ms hop"] --> front["8× convolutional subsampling"]
    front --> early["Encoder blocks 0–8"]
    early --> mid["Encoder blocks 9–18"]
    mid --> late["Encoder blocks 19–23 and final RMSNorm"]
    early --> ctc["Timestamp head · 80 ms"]
    mid --> boundary["Boundary head · 10 ms"]
    mel -.-> boundary
    late --> decoder["Autoregressive decoder"]
    ctc --> align["Word alignment"]
    boundary --> align
    decoder --> align
    mid --> pca["AudioGrep PCA"]
    pca --> vectors["64 signed bytes per frame"]
    ctc --> pack["25 packed bytes per frame"]
    align --> words["Timed words"]
    classDef stored fill:#163b50,stroke:#5498ba,color:#ffffff
    class vectors,pack,words stored
```

**Reading the diagram.** The final encoder state feeds the decoder. Two intermediate states provide word timing. AudioGrep also stores a projection of block 18 and a compressed version of the block-8 timestamp logits. The model shares one encoder pass across these operations.

### Shapes and timing

Let `B` be batch size, `F` the padded spectrogram length, and `T` the padded encoder length. Each example contributes `ceil(N / 1,280)` valid retrieval frames for `N` original samples. A 30-second window yields 375 frames at 80 ms each.

| Stage | Shape | Detail |
| --- | --- | --- |
| Log-mel features | `[B, F, 128]` | 400-sample window, 160-sample hop, 512-point FFT |
| Subsampler and encoder block outputs | `[B, T, 768]` | Three stride-2 reductions. Each block uses two feed-forward modules, eight-head self-attention and a convolution with kernel width 9 |
| Block-8 timestamp logits | `[B, T, 14965]` | Connectionist temporal classification (CTC), with blank in the last column |
| Block-18 boundary logits | `[B, F, 2]` | The boundary head combines expanded encoder states with mel features to refine word starts and ends |
| Decoder logits | `[B, L, 16384]` | Four decoder layers of width 1,024. `L` denotes the number of decoder positions |
| Retrieval vectors | `[ceil(N / 1280), 64]` | Per example, after dropping batch padding |

[The model wrapper](../src/audiogrep/cohere.py) pads short inputs to at least 200 ms and rounds the sample count up to a 10 ms boundary. It strips excess frames using the original length. The [index writer](../src/audiogrep/engine.py) assigns the first 13 frames of each 25-frame overlap to the earlier window and the last 12 to the later window. Interior windows contribute 350 frames each. Word timestamps are merged separately.

The distinction between two Python entry points matters for benchmarking. `extract(..., transcribe=False)` runs the full encoder and returns timestamp logits alongside the requested intermediate states. `encode_fast` reuses Nano's subsampler, rotary positions, masks and encoder blocks up to the selected layer. It skips final RMSNorm, both alignment heads and the decoder. The [feature parity test](../tests/test_fast_model.py) checks the blocks called and compares the resulting codes with those from full inference.

## What gets stored

The [PCA projection](../src/audiogrep/acoustic.py) reads the block output before the encoder's final RMSNorm. It normalizes each row, subtracts the fitted mean and projects onto 64 principal axes. Each axis is scaled by `max(eigenvalue, 1e-4)^(-1/4)` for partial whitening. The eigenvalues come from the centered matrix product `XᵀX`.

Both the PCA and the exit head use the same final quantizer. Here `unit` divides each row by its L2 norm with a floor of `1e-8`.

```text
teacher = unit((unit(block18) - mean) @ components)
student = unit(unit(block8) @ weight + bias)
code    = int8(clip(round(256 × vector), -127, 127))
```

For each 80 ms PCM block, the wrapper zeros the code if mean-square power falls below `max(1e-9, 1e-5 × peak_block_power)` within the window. The matcher normalizes the stored codes again before computing cosine similarities.

| Field of the [frame record](../src/audiogrep/engine.py) | Type | Bytes per frame |
| --- | --- | ---: |
| Block-18 acoustic code | 64 × INT8 | 64 |
| Highest-scoring nonblank CTC IDs | 8 × UINT16 | 16 |
| Costs for those IDs plus blank | 9 × UINT8 | 9 |
| **Total** | | **89** |

At 45,000 frames per hour, the raw records occupy **4,005,000 bytes per hour** before file rounding, transcripts, metadata and the optional search index. [FAISS candidate lookup](../src/audiogrep/ann.py) stores an additional 64-byte code and 8-byte location per active frame. [Temporal verification](../src/audiogrep/acoustic.py) reads the original codes.

### CTC has two roles

During import, Nano's aligner uses dense timestamp and boundary logits to place the generated words. The [CTC packer](../src/audiogrep/ctc.py) separately stores the top eight nonblank classes and always preserves the blank cost. For a selected logit `zᵢ`, it stores `round(clip(12 × (logsumexp(z) - zᵢ), 0, 255))`. The normalizer includes all classes. On CUDA, packing happens before transfer to the CPU.

Typed lookup normally uses indexed text. The optional `search --ctc` detector uses the alignment tokenizer, permits a free start, and requires a blank between repeated labels. It returned zero hits on the [public confirmation benchmark](../benchmarks/REPORT.md). Alignment of known text and detection of an unknown occurrence are different tasks. The learned exit head uses block-8 hidden states directly and never reads CTC scores.

## How spoken queries share computation

[Query loading](../src/audiogrep/media.py) checks for 0.3–8 seconds of audio before trimming quiet edges. [The engine](../src/audiogrep/engine.py) then chooses the inference path based on the search mode, trimmed length and available transcripts.

| Path | Encoder work | Decoder work |
| --- | --- | --- |
| Direct scan or indexed `--acoustic-only` | Blocks 0–18 by default | None |
| General indexed hybrid | One full pass over the example | Automatic, English and Arabic prompts share the encoder output |
| Short Arabic indexed hybrid | One full batch of six versions of the example | Automatic and Arabic prompts per version, 12 sequences total |

For general hybrid search, a decoded spelling needs an acoustic candidate covering at least half the longer of the two intervals. The candidate must score at least 0.55 for a normalized spelling shorter than four characters or 0.35 otherwise. A single qualifying occurrence can unlock additional text matches for that spelling. If no spelling qualifies, acoustic candidates exist and the sample exceeds half a second, the engine can retry after trimming 40 ms from each edge. It checks the retry against the original acoustic search.

The [Arabic verifier](../src/audiogrep/consensus.py) applies to 0.2–1.2 seconds **after trimming**. By default it samples up to 512 characters from each of up to 16 ready transcripts. It activates when at least 70% of sampled letters fall in the Arabic Unicode block. `AUDIOGREP_QUERY_LANGUAGE=ar` or `multilingual` overrides this routing decision.

- The six versions are the original, two symmetric trims, a silence-padded clip and two one-sided trims. Padding helps decoding only.
- The decoder proposes spellings. Whole phrases receive more weight than fragments. Each candidate occurrence is checked against the five unpadded versions using local dynamic time warping (DTW).
- The verifier rewards agreement across crops and penalizes frequent spellings. If the top two proposal scores differ by less than 0.045, only the strongest occurrence of the winner survives this step.

## Early exit on unindexed audio

`scan --audio CLIP --cascade` and the optional early-exit setting during import enable [Cascade](../src/audiogrep/cascade.py). The query itself always reaches block 18. Its block-8 projection screens incoming audio and its block-18 projection verifies surviving candidates.

```mermaid
flowchart TD
    accTitle: Query-dependent pruning of new recording windows
    accDescr: Each new window runs nine blocks. A short query screens it using the learned projection. Matching or bypassed rows resume at block 9 and continue through block 18 for final search. Other rows become zeros for this query only.
    q["Spoken example"] --> q8["Block-8 query codes"]
    q --> q18["Block-18 query codes"]
    w["Recording window"] --> h["Blocks 0–8"]
    h --> p["Learned projection"]
    p --> gate{"Bypass or DTW ≥ 0.36?"}
    q8 --> gate
    gate -->|No| zero["Zero rows for this query only"]
    gate -->|Yes| keep["Select retained hidden states and masks"]
    h -.-> keep
    keep --> cont["Blocks 9–18 and PCA"]
    cont --> match["Final acoustic search"]
    q18 --> match
    classDef learned fill:#4a3075,stroke:#af90df,color:#ffffff
    class p,q8 learned
```

**Decision rule.** Let `Q` be the number of query frames and `W` the number in a recording window. Keep the window unconditionally when `Q > 12` or `W < 2 × Q`. Otherwise, compare the two block-8 sequences by subsequence DTW. The path allows steps of `(1,1)`, `(2,1)` and `(1,2)`. Keep the window if `1 - path_cost / Q ≥ 0.36`.

[Partial inference](../src/audiogrep/cohere.py) selects retained batch rows and resumes from the existing block-8 states. Rejected rows become zeros to preserve the timeline. [Live search](../src/audiogrep/live.py) disables the reusable feature cache for this path because a window rejected for one query could contain the next one.

| Score | Decision in the default configuration |
| ---: | --- |
| 0.36 | Continue a short spoken scan window through block 18 |
| 0.59 | Return an acoustic-only match in a standard scan or indexed acoustic search |
| 0.35 | Admit candidates for indexed hybrid verification, up to 200 |
| 0.70 | Admit a strong independent acoustic match in standard hybrid search |
| 0.43 | Lower the final acoustic threshold in broad indexed or live search |

These scores rank evidence. They have no probability interpretation. Short ambiguous clips, noisy audio and uncommon pronunciations can cause misses. A mistaken rejection at block 8 loses that window before the final matcher can inspect it.

## How the head was trained

The [corpus builder](../benchmarks/corpus.py) reserves the first 50 sorted FLEURS training recordings from each of Egyptian Arabic and US English for fitting. The [PCA sweep](../benchmarks/sweep.py) fits the block-18 projection on those 100 recordings. The [distillation script](../benchmarks/distill.py) uses the same clips, separate from the calibration archive and probes.

1. Freeze Nano. For each recording, use up to 30 seconds and extract aligned block-8 and block-18 states in a single forward pass.
2. Form `X` from unit-length block-8 rows and `Y` from the block-18 PCA vectors before INT8 rounding. The recorded training run yielded 13,228 paired frames.
3. Center each matrix to obtain `Xc` and `Yc`. Solve `(Xc.T @ Xc + 0.5 I) @ W = Xc.T @ Yc` by ridge regression. Fold the means into `b = mean(Y) - mean(X) @ W`.
4. Store the 768 × 64 matrix and 64 biases as FP32. [The loader](../src/audiogrep/student.py) accepts one or three temporal taps. The bundled head has one tap and 49,216 parameters. The three-tap comparison used adjacent frames and achieved the same top-20 candidate recall on calibration.

### What the evaluation establishes

In the CUDA distillation run on 727.72 seconds of FLEURS, 32 cross-speaker probes covered 26 labeled occurrences. The [scorer](../benchmarks/metrics.py) requires temporal intersection over union of at least 0.30 in the same recording. Both sides of each comparison used the same projection.

| Representation | Mean average precision at 20 | Occurrences retrieved at 20 | True / false hits at 0.59 |
| --- | ---: | ---: | ---: |
| Block 18 PCA | 0.9016 | 25 / 26 | 13 / 1 |
| Block 8 linear head | 0.9338 | 26 / 26 | 8 / 1 |

The block-8 projection ranked candidates well but returned fewer true hits at the final threshold. That is why AudioGrep keeps block 18 for final verification. The [earlier CPU sweep](../benchmarks/README.md) used a separate PCA per layer, including block 8. Its block-8 numbers describe a different projection.

The separate [gate evaluation](../benchmarks/gate_recall.py) used 76 confirmation probes against 10.005 hours of read speech. At the fixed 0.36 threshold the gate skipped 59,281 of 99,408 query-window pairs. All 195 labeled midpoints remained in retained windows, including two covered by the long-query bypass. The [measurement summary](../benchmarks/search-measurements.json) records retention after overlap trimming. The final matcher can still miss a retained target. A 59.6% reduction in windows continuing to block 18 does not imply a 59.6% reduction in runtime.

Reference boundaries came from forced alignment with Nano and remain unverified. These measurements cover read speech. The public hybrid results predate the short Arabic verifier. See the [evaluation report](../benchmarks/REPORT.md) for limitations and latency measurements.

## Reproduce and check the results

Run from the repository root after [installation](../README.md). The corpus command downloads the pinned public FLEURS data. The labels command creates provisional alignments and spoken probes. Keep the default checkpoint, layer 18 and bundled PCA for a comparable evaluation. Changing `AUDIOGREP_MODEL`, `AUDIOGREP_LAYER` or `AUDIOGREP_PCA` can change the feature space. Rebuild affected indexes and revalidate the exit head before using custom projections.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4
uv run python -m benchmarks.corpus --profile calibration
uv run python -m benchmarks.labels --profile calibration
uv run python -m benchmarks.distill
```

To compare PCA layers, run `uv run python -m benchmarks.sweep`. Its projections stay under `benchmarks/results`. To regenerate the learned head, run the next command in a working checkout. **It overwrites [exit8.npz](../src/audiogrep/exit8.npz)** after evaluating the linear and temporal variants.

```sh
uv run python -m benchmarks.distill --train
```

Keep a newly fitted head separate until you have compared its gate recall and false positives against the bundled head. The [asset manifest](../assets.sha256) pins the public release. If you choose to distribute a replacement, document its training inputs and results, update its checksum and repeat `make check` and `make package`.

For CUDA, use the GPU environment's Python in place of `uv run python` and append `--require-cuda` to the distillation command. After preparing the frozen confirmation archive and `benchmarks/results/release/confirmation.json` as described in the [benchmark protocol](../benchmarks/README.md), run `uv run python -m benchmarks.gate_recall` to check the gate separately.

The following tests check the learned projection, CTC packing, crop verification, gating and overlap seams. Setting `AUDIOGREP_TEST_WAV` with a cached checkpoint also enables real-model checks for block selection and feature parity.

```sh
AUDIOGREP_TEST_WAV=examples/Recordings/History.flac uv run python -m pytest -q \
  tests/test_student.py tests/test_ctc.py tests/test_consensus.py \
  tests/test_direct.py tests/test_fast_model.py tests/test_retrieval.py
```
