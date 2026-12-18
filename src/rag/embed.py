"""Sentence embeddings with one pinned model, loaded explicitly.

The model name, dimension and token limit are fixed here. If the loaded model does not
match them, loading fails. There is no fallback to another model, so the index can never
mix vectors from two different embedders.
"""

from __future__ import annotations

from typing import Protocol

import numpy as np

MODEL_NAME = "BAAI/bge-small-en-v1.5"
EMBED_DIM = 384
MAX_TOKENS = 512  # the model's maximum sequence length, including [CLS] and [SEP]


class Embedder(Protocol):
    """What the index and the evaluation need from an embedder. Tests use a fake one."""

    def config(self) -> dict: ...
    def token_offsets(self, text: str) -> list[tuple[int, int]]: ...
    def token_lengths(self, texts: list[str]) -> list[int]: ...
    def encode(self, texts: list[str]) -> np.ndarray: ...


class BgeSmallEmbedder:
    """BAAI/bge-small-en-v1.5 via sentence-transformers. Vectors are L2-normalized."""

    def __init__(self, model_name: str = MODEL_NAME) -> None:
        if model_name != MODEL_NAME:
            raise ValueError(f"Only {MODEL_NAME} is pinned for Stage 1, got {model_name}")
        from sentence_transformers import SentenceTransformer

        # No silent fallback: any load error propagates.
        self._model = SentenceTransformer(model_name)
        dim = self._model.get_embedding_dimension()
        if dim != EMBED_DIM:
            raise RuntimeError(f"Expected a {EMBED_DIM}-d model, got {dim}-d")
        if self._model.max_seq_length != MAX_TOKENS:
            raise RuntimeError(
                f"Expected max_seq_length {MAX_TOKENS}, got {self._model.max_seq_length}"
            )

    def config(self) -> dict:
        return {
            "model": MODEL_NAME,
            "dim": EMBED_DIM,
            "normalize": True,
            "max_tokens": MAX_TOKENS,
        }

    def token_offsets(self, text: str) -> list[tuple[int, int]]:
        """(start, end) character offsets of each content token ([CLS]/[SEP] excluded).

        Used by the chunker to cut windows that are exact slices of the source text.
        """
        enc = self._model.tokenizer(
            text,
            add_special_tokens=False,
            return_offsets_mapping=True,
            truncation=False,
            verbose=False,  # a whole document is longer than 512 tokens on purpose
        )
        return [(s, e) for s, e in enc["offset_mapping"]]

    def token_lengths(self, texts: list[str]) -> list[int]:
        """Token count per text as the model sees it (special tokens included, no truncation)."""
        enc = self._model.tokenizer(texts, add_special_tokens=True, truncation=False, verbose=False)
        return [len(ids) for ids in enc["input_ids"]]

    def encode(self, texts: list[str]) -> np.ndarray:
        vecs = self._model.encode(
            texts,
            batch_size=32,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        return np.asarray(vecs, dtype=np.float32)
