"""Dense top-k retrieval from the Chroma index. Nothing else: no filters, no reranking.

The query is embedded with the same embedder as the chunks and compared by cosine similarity.
There is deliberately no filter on NCT id, so a question that names a trial has to find it by
its text alone, and the with_id / no_id gap in the evaluation means something.
"""

from __future__ import annotations

from dataclasses import dataclass

from rag.embed import Embedder


@dataclass(frozen=True)
class Hit:
    chunk_id: str
    doc_id: str
    section: str
    chunk_idx: int
    start: int
    end: int
    score: float   # cosine similarity: 1 is identical direction
    text: str


def retrieve(col, embedder: Embedder, query: str, k: int, query_prefix: str = "") -> list[Hit]:
    """Top-k chunks for one query, best first.

    query_prefix is prepended to the query text before embedding. The default is none. BGE models
    document an optional instruction for short queries; it is a retrieval setting, not part of
    the index, so it can be compared on the dev set without rebuilding anything.
    """
    if k <= 0:
        raise ValueError("k must be positive")
    vec = embedder.encode([query_prefix + query])
    res = col.query(
        query_embeddings=vec.tolist(),
        n_results=k,
        include=["metadatas", "documents", "distances"],
    )
    hits = []
    for cid, meta, doc, dist in zip(
        res["ids"][0], res["metadatas"][0], res["documents"][0], res["distances"][0]
    ):
        hits.append(
            Hit(
                chunk_id=cid,
                doc_id=meta["doc_id"],
                section=meta["section"],
                chunk_idx=int(meta["chunk_idx"]),
                start=int(meta["start"]),
                end=int(meta["end"]),
                score=1.0 - float(dist),   # the collection uses cosine distance
                text=doc,
            )
        )
    return hits
