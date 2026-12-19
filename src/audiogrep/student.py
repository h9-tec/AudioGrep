"""A small frame projection from Nano block 8 to its block-18 retrieval space."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .acoustic import _normalize

WEIGHTS = Path(__file__).with_name("exit8.npz")
SOURCE_LAYER = 8
TARGET_LAYER = 18


@dataclass(frozen=True)
class ExitHead:
    """A one- or three-tap linear convolution folded into the projection."""

    weight: np.ndarray
    bias: np.ndarray

    def __post_init__(self):
        if self.weight.shape not in {(1, 768, 64), (3, 768, 64)} or self.bias.shape != (64,):
            raise ValueError("Incompatible block-8 projection shape")
        if not all(np.isfinite(x).all() for x in (self.weight, self.bias)):
            raise ValueError("Non-finite block-8 projection weights")

    def transform(self, hidden: np.ndarray) -> np.ndarray:
        """Map one unpadded [frames, 768] sequence to signed INT8 [frames, 64]."""
        if hidden.ndim != 2 or hidden.shape[1] != 768:
            raise ValueError("Expected block-8 states of shape (frames, 768)")
        x = _normalize(hidden)
        middle = len(self.weight) // 2
        output = x @ self.weight[middle]
        # Replicate edges within this recording. Never mix padded batch rows.
        if middle and len(x):
            left, right = x @ self.weight[0], x @ self.weight[2]
            output[1:] += left[:-1]
            output[0] += left[0]
            output[:-1] += right[1:]
            output[-1] += right[-1]
        output += self.bias
        return np.clip(np.rint(_normalize(output) * 256), -127, 127).astype(np.int8)


def load(path: Path = WEIGHTS) -> ExitHead:
    """Load the local deployment weights without starting the teacher or importing torch."""
    with np.load(path, allow_pickle=False) as data:
        return ExitHead(data["weight"].astype(np.float32), data["bias"].astype(np.float32))
