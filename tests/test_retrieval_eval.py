"""Retrieval and scoring tests. Fake embedder and fake retrievers: no model, no real index."""

from __future__ import annotations

import pytest
from fakes import FakeEmbedder, whitespace_offsets

from rag.eval.run import aggregate, evaluate, metric_keys, style_gap
from rag.eval.schema import GoldItem, GoldRef, QType, Style
from rag.index import build_index, open_index
from rag.ingest import chunk_document
from rag.retrieve import Hit, retrieve

TEXT = " ".join(f"word{i}" for i in range(60))


def make_index(tmp_path, emb):
    chunks = chunk_document("pdf:NCT00000001", TEXT, whitespace_offsets, size=10, overlap=2)
    build_index(chunks, emb, path=tmp_path, chunk_size_tokens=10, chunk_overlap_tokens=2)
    return chunks, open_index(tmp_path, emb, chunk_size_tokens=10, chunk_overlap_tokens=2)


def hit(doc, section="Results", i=0):
    return Hit(f"{doc}#{i}", doc, section, i, 0, 1, 0.9, "t")


def item(id_, gold, qtype=QType.semantic, style=Style.with_id, pair=None):
    return GoldItem(id=id_, question=f"question {id_}", qtype=qtype, style=style,
                    pair_id=pair, gold=gold, split="dev")


def fixed(ranking):
    """A retriever that always returns the same ranking."""
    return lambda question, k: ranking[:k]


# ---- retrieve ------------------------------------------------------------------------

def test_retrieve_returns_best_first_with_metadata_and_cosine_score(tmp_path):
    emb = FakeEmbedder()
    chunks, col = make_index(tmp_path, emb)
    hits = retrieve(col, emb, chunks[2].text, k=3)
    assert len(hits) == 3
    assert hits[0].chunk_id == chunks[2].chunk_id
    assert hits[0].score == pytest.approx(1.0, abs=1e-4)
    assert hits[0].score >= hits[1].score >= hits[2].score
    top = hits[0]
    assert (top.doc_id, top.section, top.chunk_idx) == ("pdf:NCT00000001", chunks[2].section, 2)
    assert (top.start, top.end, top.text) == (chunks[2].start, chunks[2].end, chunks[2].text)


def test_retrieve_applies_query_prefix_and_validates_k(tmp_path):
    class Recording(FakeEmbedder):
        seen: list[str] = []

        def encode(self, texts):
            Recording.seen += texts
            return super().encode(texts)

    emb = Recording()
    _, col = make_index(tmp_path, emb)
    Recording.seen = []
    retrieve(col, emb, "what is x", k=1, query_prefix="Represent: ")
    assert Recording.seen == ["Represent: what is x"]
    with pytest.raises(ValueError):
        retrieve(col, emb, "q", k=0)


# ---- evaluate ------------------------------------------------------------------------

def test_cutoffs_use_the_same_ranking():
    gold = [GoldRef(doc_id="pdf:A", section="Results")]
    ranking = [hit("pdf:B", i=i) for i in range(6)] + [hit("pdf:A")] + [hit("pdf:C", i=9)] * 3
    (r,) = evaluate([item("q1", gold)], fixed(ranking), ks=(5, 10))
    assert r.scores["hit@5"] == 0.0 and r.scores["hit@10"] == 1.0
    assert r.scores["mrr@5"] == 0.0 and r.scores["mrr@10"] == pytest.approx(1 / 7)
    assert r.scores["recall@10"] == 1.0


def test_section_must_match_and_none_matches_any_section():
    ranking = [hit("pdf:A", "Methods")]
    wrong = item("q1", [GoldRef(doc_id="pdf:A", section="Results")])
    anysec = item("q2", [GoldRef(doc_id="pdf:A", section=None)])
    r1, r2 = evaluate([wrong, anysec], fixed(ranking), ks=(5,))
    assert r1.scores["hit@5"] == 0.0
    assert r2.scores["hit@5"] == 1.0


def test_comparison_recall_needs_both_documents():
    gold = [GoldRef(doc_id="pdf:A", section=None), GoldRef(doc_id="pdf:B", section=None)]
    it = item("q1", gold, qtype=QType.comparison)
    (r,) = evaluate([it], fixed([hit("pdf:A"), hit("pdf:A", i=1)]), ks=(5,))
    assert r.scores["hit@5"] == 1.0 and r.scores["recall@5"] == 0.5


def test_unanswerable_is_retrieved_but_not_scored():
    un = GoldItem(id="u1", question="nothing here", qtype=QType.unanswerable, style=Style.no_id)
    (r,) = evaluate([un], fixed([hit("pdf:A")]), ks=(5,))
    assert r.scores == {} and len(r.hits) == 1
    assert aggregate([r], metric_keys((5,)))["all"]["n"] == 0


def test_retriever_is_asked_for_the_largest_k_once():
    calls = []

    def spy(question, k):
        calls.append(k)
        return []

    evaluate([item("q1", [GoldRef(doc_id="pdf:A")])], spy, ks=(5, 10))
    assert calls == [10]


# ---- aggregate and style gap ---------------------------------------------------------

def _results():
    gold_a = [GoldRef(doc_id="pdf:A", section=None)]
    gold_b = [GoldRef(doc_id="pdf:B", section=None)]
    items = [
        item("q1a", gold_a, style=Style.with_id, pair="p1", qtype=QType.numeric),
        item("q1b", gold_a, style=Style.no_id, pair="p1", qtype=QType.numeric),
        item("q2a", gold_b, style=Style.with_id, pair="p2"),
        item("q2b", gold_b, style=Style.no_id, pair="p2"),
    ]
    # finds A for the with_id question only; always finds B
    def retriever(question, k):
        return [hit("pdf:A")] if question == "question q1a" else [hit("pdf:B")]
    return evaluate(items, retriever, ks=(5,))


def test_aggregate_groups_counts_and_means():
    table = aggregate(_results(), metric_keys((5,)))
    assert set(table) == {"all", "qtype=numeric", "qtype=semantic", "style=no_id", "style=with_id"}
    assert table["all"]["n"] == 4
    mean, lo, hi = table["all"]["hit@5"]
    assert mean == pytest.approx(0.75) and lo <= mean <= hi
    assert table["qtype=numeric"]["hit@5"][0] == pytest.approx(0.5)
    assert table["style=with_id"]["hit@5"][0] == 1.0 and table["style=no_id"]["hit@5"][0] == 0.5


def test_style_gap_is_paired_by_pair_id():
    d, lo, hi, p, n = style_gap(_results(), "hit@5")
    assert n == 2 and d == pytest.approx(0.5)   # pair p1: 1 vs 0, pair p2: 1 vs 1


def test_style_gap_is_none_without_complete_pairs():
    only = [r for r in _results() if r.item.id == "q1a"]
    assert style_gap(only, "hit@5") is None
