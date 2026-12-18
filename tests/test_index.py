"""Index tests with a fake embedder, so no model is downloaded."""

from __future__ import annotations

import numpy as np
import pytest
from fakes import FakeEmbedder, whitespace_offsets

from rag.embed import BgeSmallEmbedder
from rag.index import ChunkTooLongError, IndexMismatchError, build_index, open_index
from rag.ingest import chunk_document

TEXT = " ".join(f"word{i}" for i in range(30))
SIZE, OVERLAP = 5, 2


class UnnormalizedEmbedder(FakeEmbedder):
    def encode(self, texts: list[str]) -> np.ndarray:
        return 2.0 * super().encode(texts)


def _chunks():
    return chunk_document("pdf:NCT00000001", TEXT, whitespace_offsets, size=SIZE, overlap=OVERLAP)


def _build(path, emb=None, chunks=None):
    return build_index(
        chunks if chunks is not None else _chunks(),
        emb or FakeEmbedder(),
        path=path,
        chunk_size_tokens=SIZE,
        chunk_overlap_tokens=OVERLAP,
    )


def _open(path, emb=None, **kw):
    kw.setdefault("chunk_size_tokens", SIZE)
    kw.setdefault("chunk_overlap_tokens", OVERLAP)
    return open_index(path, emb or FakeEmbedder(), **kw)


def test_round_trip_keeps_text_metadata_and_vectors(tmp_path):
    emb = FakeEmbedder()
    chunks = _chunks()
    assert _build(tmp_path, emb, chunks) == len(chunks)

    col = _open(tmp_path, emb)
    first = col.get(ids=[chunks[0].chunk_id], include=["documents", "metadatas", "embeddings"])
    assert first["documents"][0] == chunks[0].text
    meta = first["metadatas"][0]
    assert meta["doc_id"] == "pdf:NCT00000001"
    assert meta["section"] == chunks[0].section
    assert meta["chunk_idx"] == 0
    assert meta["start"] == chunks[0].start and meta["end"] == chunks[0].end
    assert np.allclose(first["embeddings"][0], emb.encode([chunks[0].text])[0], atol=1e-6)


def test_stored_metadata_records_embedder_and_chunking_in_tokens(tmp_path):
    _build(tmp_path)
    stored = _open(tmp_path).metadata
    assert stored["embedder_model"] == "fake/model"
    assert stored["embedder_dim"] == 384
    assert stored["embedder_normalize"] is True
    assert stored["embedder_max_tokens"] == 512
    assert stored["chunk_unit"] == "embedder_tokens"
    assert stored["chunk_size_tokens"] == SIZE
    assert stored["chunk_overlap_tokens"] == OVERLAP
    assert stored["hnsw:space"] == "cosine"


def test_nearest_neighbour_of_a_stored_vector_is_itself(tmp_path):
    emb = FakeEmbedder()
    chunks = _chunks()
    _build(tmp_path, emb, chunks)
    col = _open(tmp_path, emb)
    res = col.query(query_embeddings=emb.encode([chunks[3].text]).tolist(), n_results=1)
    assert res["ids"][0][0] == chunks[3].chunk_id


def test_rebuild_replaces_instead_of_appending(tmp_path):
    chunks = _chunks()
    _build(tmp_path, chunks=chunks)
    assert _build(tmp_path, chunks=chunks) == len(chunks)
    assert _open(tmp_path).count() == len(chunks)


def test_open_with_other_model_fails(tmp_path):
    _build(tmp_path, FakeEmbedder(model="fake/model"))
    with pytest.raises(IndexMismatchError, match="embedder_model"):
        _open(tmp_path, FakeEmbedder(model="other/model"))


def test_open_with_other_dimension_fails(tmp_path):
    _build(tmp_path, FakeEmbedder(dim=384))
    with pytest.raises(IndexMismatchError, match="embedder_dim"):
        _open(tmp_path, FakeEmbedder(dim=8))


def test_open_with_other_chunk_size_fails(tmp_path):
    _build(tmp_path)
    with pytest.raises(IndexMismatchError, match="chunk_size_tokens"):
        _open(tmp_path, chunk_size_tokens=SIZE + 1)


def test_open_with_other_overlap_fails(tmp_path):
    _build(tmp_path)
    with pytest.raises(IndexMismatchError, match="chunk_overlap_tokens"):
        _open(tmp_path, chunk_overlap_tokens=OVERLAP + 1)


def test_open_missing_index_fails_clearly(tmp_path):
    with pytest.raises(FileNotFoundError, match="build_index"):
        _open(tmp_path / "absent")


def test_wrong_dimension_vectors_are_rejected(tmp_path):
    class WrongDim(FakeEmbedder):
        def encode(self, texts):
            return np.stack([self._vec(t)[:8] for t in texts])

    with pytest.raises(ValueError, match="Expected"):
        _build(tmp_path, WrongDim())


def test_unnormalized_vectors_are_rejected(tmp_path):
    with pytest.raises(ValueError, match="unit length"):
        _build(tmp_path, UnnormalizedEmbedder())


def test_chunks_over_the_token_limit_are_refused_before_indexing(tmp_path):
    class TooLong(FakeEmbedder):
        def token_lengths(self, texts):
            return [513] * len(texts)  # one over the limit, [CLS]/[SEP] included

    target = tmp_path / "idx"
    with pytest.raises(ChunkTooLongError, match="513"):
        _build(target, TooLong())
    assert not target.exists()  # nothing was written


def test_exactly_the_token_limit_is_allowed(tmp_path):
    class AtLimit(FakeEmbedder):
        def token_lengths(self, texts):
            return [512] * len(texts)

    assert _build(tmp_path, AtLimit()) == len(_chunks())


def test_only_the_pinned_model_name_is_accepted():
    # The name check runs before the model is loaded, so this downloads nothing.
    with pytest.raises(ValueError, match="pinned"):
        BgeSmallEmbedder("BAAI/bge-base-en-v1.5")
