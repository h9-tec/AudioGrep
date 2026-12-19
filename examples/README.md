# Search three minutes of Arabic and English

Index **only** `examples/Recordings`. The three short clips in `examples/Queries` come from separate recordings. Keeping them outside the library lets you test whether a spoken word finds another person's pronunciation.

From the repository root, follow the [installation guide](../docs/operations.md) and run `make setup` and `make web` to prepare the browser UI. The first index downloads the Nano model if it is missing.

```bash
export AUDIOGREP_HOME="$PWD/benchmarks/results/demo-index"
uv run audiogrep-studio index examples/Recordings
uv run audiogrep-studio search 'كازا برانكا'
uv run audiogrep-studio search --audio examples/Queries/Casa-Branca.flac
uv run audiogrep-studio search satellite
uv run audiogrep-studio search --audio examples/Queries/satellite.flac
uv run audiogrep-studio search 'واليابانية'
uv run audiogrep-studio search --acoustic-only --audio examples/Queries/واليابانية.flac
uv run audiogrep-studio serve
```

**Try Casa Branca first.** In the local test, typing `كازا برانكا` gave no hits. Searching with `Casa-Branca.flac` found the phrase at 5.60–6.80 seconds in `History.flac`. The transcript rendered it as `كذابرانكا`. The query and target are separate readings of the same sentence. The speaker identities for these two development recordings are unverified.

Listen around **1:53 in Arabic.flac**. The speaker finishes a list of cuisines with `واليابانية` (“and Japanese”). Both search methods found this occurrence after the chunk overlap fix. The match sits in the overlap between two model windows, where transcript timings can vary. In `Bilingual.flac`, the Arabic speaker says the same word about six seconds in. A separate English recording starts at 13.08 seconds and mentions a satellite. `English.flac` includes “satellite phone” and “broadband satellite.”

## Audio credits

All seven FLAC files are adaptations of [Google FLEURS](https://huggingface.co/datasets/google/fleurs/tree/70bb2e84b976b7e960aa89f1c648e09c59f894dd/data) by [Conneau and colleagues](https://arxiv.org/abs/2205.12446), distributed here under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Please retain attribution when redistributing. We converted the original mono 16 kHz audio to 16-bit PCM, concatenated complete training utterances in the order below, cropped the three query clips and encoded the results as lossless FLAC. The bilingual recording joins distinct utterances in two languages.

| Output | FLEURS source | Original WAV basenames or extraction interval |
| --- | --- | --- |
| `Arabic.flac` | `ar_eg/train` | First 144.12 seconds of the [benchmark](../benchmarks/README.md) track `ar_eg_1168.wav`. All 16 source IDs are listed below. |
| `English.flac` | `en_us/train` | `1304823363874505151`, `4900329448416352783` |
| `Bilingual.flac` | `ar_eg/train`, `en_us/train` | `7812306125744235419`, `17521857940171010921` |
| `History.flac` | `ar_eg/dev` | `10013199422658976283` |
| `Casa-Branca.flac` | `ar_eg/dev` | `2093029377688640169` at 5.43–6.38 s |
| `satellite.flac` | `en_us/dev` | `10010138729160973689` at 4.88–5.51 s |
| `واليابانية.flac` | `ar_eg/test` | `14959576169405068184` at 12.50–13.21 s |

The Arabic track uses these WAV basenames in reading order.

```text
304244533106985702    307865312839737485    3083648412583267742   3092377811182761670
3094401986920199191   3117757009829004869   3132254058970656730   3143706765870141868
314924375771309652    3182023170795197568   3200197115751958122   3205532444787977009
3215778979527528394   3216010778667532960   3219802779213506304   32285237645116673
```
