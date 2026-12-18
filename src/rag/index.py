"""Chroma index of chunk embeddings, with a guard against mixing embedders.

The index stores the embedder's name, dimension and settings, and the chunk size and overlap
(both in embedder tokens), in the collection metadata. Opening the index with a different embedder
or chunking raises an error, so vectors from two setups can never be compared by accident.
Vectors are always passed in explicitly, so Chroma never runs its own default embedding model.
Chunks longer than the model's token limit are refused instead of being truncated silently.
"""

from __future__ import annotations

from pathlib import Path

import chromadb
import numpy as np

from rag import config as C
from rag.chunking import DEFAULT_OVERLAP, DEFAULT_SIZE
from rag.embed import Embedder
from rag.ingest import Chunk

INDEX_DIR = C.PROCESSED / "index" / "chroma"
COLLECTION = "clinical_chunks"
_NORM_TOL = 1e-3


class IndexMismatchError(RuntimeError):
    """The index was built with a different embedder or chunking than the one given."""


class ChunkTooLongError(ValueError):
    """A chunk is longer than the embedder's token limit (the model would truncate it)."""


def _collection_metadata(cfg: dict, chunk_size_tokens: int, chunk_overlap_tokens: int) -> dict:
    return {
        "hnsw:space": "cosine",
        "embedder_model": cfg["model"],
        "embedder_dim": int(cfg["dim"]),
        "embedder_normalize": bool(cfg["normalize"]),
        "embedder_max_tokens": int(cfg["max_tokens"]),
        "chunk_unit": "embedder_tokens",
        "chunk_size_tokens": int(chunk_size_tokens),
        "chunk_overlap_tokens": int(chunk_overlap_tokens),
    }


def _client(path: Path) -> chromadb.ClientAPI:
    return chromadb.PersistentClient(path=str(path))


def build_index(
    chunks: list[Chunk],
    embedder: Embedder,
    *,
    chunk_size_tokens: int,
    chunk_overlap_tokens: int,
    path: Path = INDEX_DIR,
    batch_size: int = 256,
) -> int:
    """Rebuild the collection from scratch. Returns the number of stored chunks.

    chunk_size_tokens / chunk_overlap_tokens are the settings the chunks were cut with. They are
    recorded in the index metadata and checked again by open_index.
    """
    cfg = embedder.config()

    # Refuse before touching the index: the token count includes [CLS] and [SEP].
    lengths = embedder.token_lengths([c.text for c in chunks])
    too_long = [(c.chunk_id, n) for c, n in zip(chunks, lengths) if n > cfg["max_tokens"]]
    if too_long:
        raise ChunkTooLongError(
            f"{len(too_long)} chunks exceed {cfg['max_tokens']} tokens, e.g. {too_long[:3]}"
        )

    client = _client(path)
    if COLLECTION in [c.name for c in client.list_collections()]:
        client.delete_collection(COLLECTION)
    col = client.create_collection(
        name=COLLECTION,
        metadata=_collection_metadata(cfg, chunk_size_tokens, chunk_overlap_tokens),
        embedding_function=None,
    )

    for start in range(0, len(chunks), batch_size):
        batch = chunks[start : start + batch_size]
        vecs = embedder.encode([c.text for c in batch])
        if vecs.ndim != 2 or vecs.shape != (len(batch), cfg["dim"]):
            raise ValueError(f"Expected ({len(batch)}, {cfg['dim']}), got {vecs.shape}")
        norms = np.linalg.norm(vecs, axis=1)
        if np.any(np.abs(norms - 1.0) > _NORM_TOL):
            raise ValueError("Embeddings are not unit length; expected normalized vectors")
        col.add(
            ids=[c.chunk_id for c in batch],
            embeddings=vecs.tolist(),
            documents=[c.text for c in batch],
            metadatas=[
                {
                    "doc_id": c.doc_id,
                    "section": c.section,
                    "chunk_idx": c.chunk_idx,
                    "start": c.start,
                    "end": c.end,
                }
                for c in batch
            ],
        )
    return col.count()


def open_index(
    path: Path,
    embedder: Embedder,
    *,
    chunk_size_tokens: int = DEFAULT_SIZE,
    chunk_overlap_tokens: int = DEFAULT_OVERLAP,
):
    """Open the collection, failing if it was built with another embedder or chunking."""
    if not path.exists():
        raise FileNotFoundError(f"No index at {path}. Run scripts/build_index.py first.")
    client = _client(path)
    if COLLECTION not in [c.name for c in client.list_collections()]:
        raise FileNotFoundError(f"Index at {path} has no collection '{COLLECTION}'.")
    col = client.get_collection(name=COLLECTION, embedding_function=None)

    cfg = embedder.config()
    stored = col.metadata or {}
    expected = {
        "embedder_model": cfg["model"],
        "embedder_dim": int(cfg["dim"]),
        "embedder_normalize": bool(cfg["normalize"]),
        "embedder_max_tokens": int(cfg["max_tokens"]),
        "chunk_unit": "embedder_tokens",
        "chunk_size_tokens": int(chunk_size_tokens),
        "chunk_overlap_tokens": int(chunk_overlap_tokens),
    }
    diffs = {k: (stored.get(k), v) for k, v in expected.items() if stored.get(k) != v}
    if diffs:
        raise IndexMismatchError(
            f"Index was built with a different embedder or chunking. "
            f"Mismatch (stored, requested): {diffs}"
        )
    return col
