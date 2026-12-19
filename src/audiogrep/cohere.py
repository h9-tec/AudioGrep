"""One pass through Transcribe 2 Nano for each 16 kHz mono input chunk."""

from __future__ import annotations

import hashlib
import os
from pathlib import Path
from threading import RLock

import numpy as np

from . import acoustic, ctc

MODEL_ID = "CohereLabs/cohere-transcribe-2.0-nano"
REVISION = "d99838e261282b5198596c33d7a106ca66230ff0"
CACHE = Path.home() / ".cache/audiogrep/models" / REVISION
RATE = 16_000
HOP = 1_280
DEFAULT_LAYER = 18
Word = tuple[str, float, float]


def _model_source() -> tuple[Path | None, str]:
    if path := os.environ.get("AUDIOGREP_MODEL"):
        path = Path(path).expanduser().resolve()
        weights = path / "model.safetensors"
        # Changing an explicit local checkpoint invalidates previous features.
        return path, f"{path}:{weights.stat().st_mtime_ns if weights.is_file() else 'missing'}"
    if (CACHE / "model.safetensors").is_file():
        return CACHE, REVISION
    return None, REVISION


def _snapshot(*, local_only=False) -> Path | None:
    """Only download necessary files on first use, never send audio to the hub."""
    from huggingface_hub import snapshot_download
    from huggingface_hub.errors import LocalEntryNotFoundError

    opts = {
        "repo_id": MODEL_ID,
        "revision": REVISION,
        "allow_patterns": [
            "*.json",
            "alignment_tokenizer/*.json",
            "model.safetensors",
            "chat_template.jinja",
        ],
    }
    try:
        folder = Path(snapshot_download(**opts, local_files_only=True))
        required = (
            "config.json",
            "model.safetensors",
            "processor_config.json",
            "tokenizer.json",
            "alignment_tokenizer/tokenizer.json",
            "chat_template.jinja",
        )
        if all((folder / name).is_file() for name in required):
            return folder
    except LocalEntryNotFoundError:
        pass
    return None if local_only else Path(snapshot_download(**opts))


class CohereModel:
    """The CLI can open a library and search text without importing torch."""

    def __init__(self) -> None:
        self._source, revision = _model_source()
        self._lock = RLock()
        self._model = self._processor = None
        self.layer = int(os.getenv("AUDIOGREP_LAYER", DEFAULT_LAYER))
        if not 0 <= self.layer < 24:
            raise ValueError("AUDIOGREP_LAYER must be between 0 and 23 for Nano")
        pca = os.getenv("AUDIOGREP_PCA")
        path = (
            Path(pca).expanduser()
            if pca
            else Path(__file__).with_name(f"nano-layer{self.layer}.npz")
        )
        if pca or path.exists():
            self.projection = acoustic.Projection.load(path)
            digest = hashlib.sha256(path.read_bytes()).hexdigest()[:16]
        else:
            self.projection = acoustic.Projection.random(768)
            digest = "seed42"
        self.version = f"cohere-v2-nano:{revision}:layer{self.layer}:{digest}:v1"

    @property
    def available(self) -> bool:
        """True if model weights are accessible locally, without fetching anything."""
        if self._model is not None:
            return True
        if self._source is not None:
            return (self._source / "model.safetensors").is_file()
        return _snapshot(local_only=True) is not None

    @property
    def device(self) -> str:
        if self._model is not None:
            return self._model.device.type
        import torch

        return "cuda" if torch.cuda.is_available() else "cpu"

    def _load(self):
        if self._model is not None:
            return
        import torch
        from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor

        source = self._source or _snapshot()
        if not (source / "model.safetensors").is_file():
            raise FileNotFoundError(f"Missing model.safetensors in {source}")
        use_cuda = torch.cuda.is_available()
        if not use_cuda and not os.getenv("OMP_NUM_THREADS"):
            # Tiny autoregressive steps slow down severely with large thread pools.
            torch.set_num_threads(min(4, torch.get_num_threads()))
        dtype = torch.bfloat16 if use_cuda and torch.cuda.is_bf16_supported() else torch.float32
        processor = AutoProcessor.from_pretrained(source, local_files_only=True)
        model = (
            AutoModelForSpeechSeq2Seq.from_pretrained(
                source, local_files_only=True, dtype=dtype, use_safetensors=True
            )
            .to("cuda" if use_cuda else "cpu")
            .eval()
        )
        self._processor, self._model = processor, model

    def tokens(self, text: str) -> list[int]:
        """Use the *alignment* vocabulary and its own normalization, not decoder IDs."""
        with self._lock:
            self._load()
            processor = self._processor
            _, labels, _ = processor._alignment_targets(text, None)
            unknown = processor.alignment_tokenizer.unk_token_id
            return [] if unknown is not None and unknown in labels else labels

    def preload(self):
        """Load an available local model during startup without a network request."""
        if self.available and self.device == "cuda":
            # Warm both GPU inference and the first-use FAISS/Numba kernels.
            # No user audio or external request is needed.
            probe = self.encode_fast([np.zeros(RATE // 2, np.float32)])[0]
            probe[:, 0] = 1
            acoustic.search(probe, {0: probe})

    def transcribe_batch(self, batch):
        """Timed words only. Skip PCA and CTC compression for one-off text scans."""
        return [words for words, _, _ in self._infer(batch, [self.layer], True)]

    def extract(
        self, samples: np.ndarray, *, layers=(4, 8, 12, 18, 23), transcribe=True, reference=None
    ):
        """Return words, float32 zero-based layer features and blank-last CTC logits."""
        words, hidden, logits = self._infer(
            [samples], layers, transcribe or reference is not None, reference
        )[0]
        return words, hidden, logits.float().cpu().numpy()

    @staticmethod
    def _prepare(samples):
        samples = np.asarray(samples, dtype=np.float32)
        if samples.ndim != 1 or not 0 < len(samples) <= RATE * 30 or not np.isfinite(samples).all():
            raise ValueError("Expected up to 30 seconds of finite mono 16 kHz PCM")
        # Reflect padding needs a minimum input length. Keep the final partial
        # 10 ms spectrogram frame instead of losing a partial 80 ms audio frame.
        length = len(samples)
        target = max(RATE // 5, (length + 159) // 160 * 160)
        return np.pad(samples, (0, target - length)) if length < target else samples

    def _infer(self, batch, layers, transcribe, reference=None):
        import torch

        if not layers or not all(0 <= i < 24 for i in layers):
            raise ValueError("Expected at least one zero-based Nano block number in 0..23")
        prepared = [self._prepare(samples) for samples in batch]
        with self._lock, torch.inference_mode():
            self._load()
            p, m = self._processor, self._model
            inp = p.apply_transcription_request(prepared, language=None).to(m.device, dtype=m.dtype)
            mask, features = inp["attention_mask"], inp["input_features"]
            heads = m.config.alignment_head_config
            # Hidden state 0 is pre-block. Retain only the requested tensors.
            include = {heads.word_timestamp_layer, *layers}
            if transcribe:
                include.add(heads.word_boundary_layer)
            enc = m.model.encoder(
                features,
                attention_mask=mask,
                output_hidden_states=sorted(i + 1 for i in include),
            )
            alignment = (
                m.get_alignment_logits(enc, features, mask)
                if transcribe
                else m.get_word_timestamp_logits(enc)
            )
            logits = alignment.word_timestamp_logits
            blank = p.alignment_tokenizer.convert_tokens_to_ids(p.word_start_token)
            if blank != logits.shape[2] - 1:
                raise RuntimeError("The checkpoint's alignment vocabulary is incompatible")
            if transcribe:
                if reference is None:
                    tokens = m.generate(
                        encoder_outputs=enc,
                        attention_mask=mask,
                        decoder_input_ids=inp["decoder_input_ids"],
                        return_dict_in_generate=False,
                    )
                    texts = p.decode(tokens, skip_special_tokens=True)
                else:
                    texts = [reference]
                aligned = p.align_word_timestamps(texts, alignment, mask, language=None)

            # Strip padding independently, including the short tail of a recording.
            results = []
            lengths = enc.attention_mask.sum(-1).tolist()
            states = {i: enc.hidden_states[i + 1].float().cpu().numpy() for i in layers}
            for row, samples in enumerate(batch):
                n = (len(samples) + HOP - 1) // HOP
                if lengths[row] < n:
                    raise RuntimeError("Unexpected encoder frame count")
                hidden = {i: states[i][row, :n] for i in layers}
                words = []
                if transcribe:
                    for item in aligned[row]["chunks"]:
                        start, end = item["timestamp"]
                        end = min(float(end), len(samples) / RATE)
                        if 0 <= start < end:
                            words.append((item["text"], float(start), end))
                results.append((words, hidden, logits[row, :n]))
            return results

    def _embeddings(self, samples: np.ndarray, hidden: np.ndarray, head=None) -> np.ndarray:
        embeddings = (head or self.projection).transform(hidden)
        # Mark quiet frames so padding and pauses cannot match each other as speech.
        pcm = np.asarray(samples, dtype=np.float32)
        blocks = np.pad(pcm, (0, len(embeddings) * HOP - len(pcm))).reshape(-1, HOP)
        power = np.mean(np.square(blocks), axis=1)
        embeddings[power < max(1e-9, power.max(initial=0) * 1e-5)] = 0
        return embeddings

    def encode_query(self, samples: np.ndarray) -> tuple[list[str], np.ndarray]:
        """Share one encoder pass between example matching and three decoder prompts."""
        phrases, vectors = self._query_batch([samples], [None, "en", "ar"], 100)
        return phrases, vectors[0]

    def encode_views(self, samples):
        from .consensus import Views, crops

        phrases, vectors = self._query_batch(crops(samples), [None, "ar"], 30)
        return Views(phrases, vectors), vectors[0]

    def _query_batch(self, clips, prompts, max_length):
        """Batch boundary variants once and share each hidden state across prompts."""
        import torch

        with self._lock, torch.inference_mode():
            self._load()
            p, m = self._processor, self._model
            size = len(clips)
            count = len(prompts)
            languages = [lang for lang in prompts for _ in clips]
            inp = p.apply_transcription_request(
                [self._prepare(clip) for clip in clips] * count, language=languages
            ).to(m.device, dtype=m.dtype)
            state = self.layer + 1
            enc = m.model.encoder(
                inp["input_features"][:size],
                attention_mask=inp["attention_mask"][:size],
                output_hidden_states=[state],
            )
            hidden = enc.hidden_states[state].float().cpu().numpy()
            shared = type(enc)(
                last_hidden_state=enc.last_hidden_state.repeat(count, 1, 1),
                attention_mask=enc.attention_mask.repeat(count, 1),
            )
            tokens = m.generate(
                encoder_outputs=shared,
                attention_mask=inp["attention_mask"],
                decoder_input_ids=inp["decoder_input_ids"],
                max_length=max_length,
                return_dict_in_generate=False,
            )
            phrases = p.decode(tokens, skip_special_tokens=True)
            return phrases, [
                self._embeddings(clip, row[: (len(clip) + HOP - 1) // HOP])
                for clip, row in zip(clips, hidden, strict=True)
            ]

    def encode(self, samples: np.ndarray, *, transcribe=True):
        """Return words, signed INT8 frame embeddings and packed CTC classes/costs."""
        return self.encode_batch([samples], transcribe=transcribe)[0]

    def encode_fast(self, batch: list[np.ndarray], *, gate=None) -> list[np.ndarray]:
        """Return only acoustic vectors, stopping after the selected encoder block.

        Run the same feature extractor, masks and rotary positions as the full
        encoder. The indexed state is the block output *before* final RMSNorm.
        No hooks or edits to the shared model are needed for this partial pass.
        """
        if not batch:
            return []
        prepared = [self._prepare(samples) for samples in batch]
        import torch
        from transformers.masking_utils import create_bidirectional_mask

        with self._lock, torch.inference_mode():
            self._load()
            m = self._model
            encoder = m.model.encoder
            inputs = self._processor.feature_extractor(
                prepared, sampling_rate=RATE, return_attention_mask=True, return_tensors="pt"
            ).to(m.device, dtype=m.dtype)
            x = encoder.subsampler(inputs.input_features, inputs.attention_mask)
            positions = encoder.rotary_emb(x, torch.arange(x.shape[1], device=x.device)[None])
            valid = encoder._get_output_attention_mask(
                inputs.attention_mask, target_length=x.shape[1]
            )
            attention = create_bidirectional_mask(
                config=encoder.config, inputs_embeds=x, attention_mask=valid
            )
            keep = list(range(len(batch)))
            for index, block in enumerate(encoder.layers):
                x = block(
                    x,
                    attention_mask=attention,
                    conv_mask=valid[:, None, None, :],
                    position_embeddings=positions,
                )
                if gate is not None and index == gate.layer:
                    # Reuse the partial encoder state. Only selected windows pay
                    # for blocks 9 through 18. Never pass rejected rows to a
                    # persistent index, as the mask depends on the query.
                    early = [
                        self._embeddings(pcm, row[: (len(pcm) + HOP - 1) // HOP], gate.head)
                        for pcm, row in zip(batch, x.float().cpu().numpy(), strict=True)
                    ]
                    keep = gate.select(early)
                    if not keep:
                        return [np.zeros_like(f) for f in early]
                    if len(keep) != len(batch):
                        selected = torch.tensor(keep, device=x.device)
                        x = x.index_select(0, selected)
                        valid = valid.index_select(0, selected)
                        if attention is not None and attention.shape[0] > 1:
                            attention = attention.index_select(0, selected)
                if index == self.layer:
                    break
            states = x.float().cpu().numpy()
        outputs = [None] * len(batch)
        for index, row in zip(keep, states, strict=True):
            samples = batch[index]
            outputs[index] = self._embeddings(samples, row[: (len(samples) + HOP - 1) // HOP])
        return [
            vec if vec is not None else np.zeros(((len(batch[i]) + HOP - 1) // HOP, 64), np.int8)
            for i, vec in enumerate(outputs)
        ]

    def encode_batch(self, batch: list[np.ndarray], *, transcribe=True):
        """Independently encode each input with one shared GPU generation pass."""
        if not batch:
            return []
        outputs = self._infer(batch, [self.layer], transcribe)
        results = []
        for samples, (words, hidden, logits) in zip(batch, outputs, strict=True):
            embeddings = self._embeddings(samples, hidden[self.layer])
            if logits.is_cuda:
                ids, scores = ctc.compress_cuda(logits)
            else:
                ids, scores = ctc.compress(logits.float().numpy())
            results.append((words, embeddings, ids, scores))
        return results
