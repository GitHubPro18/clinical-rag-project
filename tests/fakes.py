"""Stand-ins for the embedder and its tokenizer, so tests never download a model."""

from __future__ import annotations

import hashlib
import re

import numpy as np

_WORD = re.compile(r"\S+")


def whitespace_offsets(text: str) -> list[tuple[int, int]]:
    """One token per whitespace-separated word."""
    return [(m.start(), m.end()) for m in _WORD.finditer(text)]


def piece_offsets(text: str, width: int = 3) -> list[tuple[int, int]]:
    """Like a sub-word tokenizer: each word is cut into pieces of `width` characters.

    Windows built from these can start or end in the middle of a word, as real ones do.
    """
    out = []
    for m in _WORD.finditer(text):
        for s in range(m.start(), m.end(), width):
            out.append((s, min(s + width, m.end())))
    return out


class FakeEmbedder:
    """Deterministic unit vectors derived from the text. Same interface as BgeSmallEmbedder."""

    def __init__(self, model: str = "fake/model", dim: int = 384) -> None:
        self._cfg = {"model": model, "dim": dim, "normalize": True, "max_tokens": 512}

    def config(self) -> dict:
        return dict(self._cfg)

    def token_offsets(self, text: str) -> list[tuple[int, int]]:
        return whitespace_offsets(text)

    def token_lengths(self, texts: list[str]) -> list[int]:
        return [len(whitespace_offsets(t)) + 2 for t in texts]  # + [CLS] and [SEP]

    def _vec(self, text: str) -> np.ndarray:
        seed = int.from_bytes(hashlib.sha256(text.encode("utf-8")).digest()[:8], "little")
        v = np.random.default_rng(seed).standard_normal(self._cfg["dim"]).astype(np.float32)
        return v / np.linalg.norm(v)

    def encode(self, texts: list[str]) -> np.ndarray:
        return np.stack([self._vec(t) for t in texts])
