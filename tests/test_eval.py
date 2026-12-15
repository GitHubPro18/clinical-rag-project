import pytest

from rag.eval.metrics import (
    bootstrap_ci,
    hit_at_k,
    ndcg_at_k,
    paired_bootstrap,
    recall_at_k,
    reciprocal_rank,
)
from rag.eval.schema import GoldItem, GoldRef, QType, Style
from rag.eval.splits import assign_splits

G = [GoldRef(doc_id="pdf:A", section="Results"), GoldRef(doc_id="fda:x")]


def test_hit_and_recall():
    got = [("pdf:B", "Intro"), ("pdf:A", "results"), ("fda:x", "Warnings")]
    assert hit_at_k(got, G, 1) == 0.0
    assert hit_at_k(got, G, 2) == 1.0
    assert recall_at_k(got, G, 2) == 0.5
    assert recall_at_k(got, G, 3) == 1.0
    assert reciprocal_rank(got, G, 3) == 0.5


def test_no_double_credit():
    got = [("pdf:A", "Results")] * 5  # five chunks from the same gold section
    assert recall_at_k(got, G, 5) == 0.5
    assert 0 < ndcg_at_k(got, G, 5) < 1


def test_section_none_matches_any_section():
    assert hit_at_k([("fda:x", "anything")], [GoldRef(doc_id="fda:x")], 1) == 1.0
    assert hit_at_k([("pdf:A", "Methods")], [GoldRef(doc_id="pdf:A", section="Results")], 1) == 0.0


def test_equivalent_docs_count_once():
    ref = GoldRef(doc_id="pdf:A", also_doc_ids=["pubmed:A_1"])
    assert hit_at_k([("pubmed:A_1", "x")], [ref], 1) == 1.0
    assert recall_at_k([("pdf:A", "x"), ("pubmed:A_1", "x")], [ref], 2) == 1.0


def test_ndcg_perfect():
    assert ndcg_at_k([("pdf:A", "Results"), ("fda:x", None)], G, 2) == pytest.approx(1.0)


def test_bootstrap():
    m, lo, hi = bootstrap_ci([1, 0, 1, 1, 0, 1, 1, 1], n=2000)
    assert lo <= m <= hi
    d, lo, hi, p = paired_bootstrap([1, 1, 1, 1, 0], [0, 0, 1, 0, 0], n=2000)
    assert d > 0 and 0 <= p <= 1


def _item(i, qtype=QType.semantic, pair=None, style=Style.no_id):
    gold = [] if qtype == QType.unanswerable else [GoldRef(doc_id="pdf:A")]
    return GoldItem(id=i, question="q", qtype=qtype, style=style, pair_id=pair, gold=gold)


def test_schema_rules():
    with pytest.raises(ValueError):
        GoldItem(id="u", question="q", qtype=QType.unanswerable, style=Style.no_id, gold=[GoldRef(doc_id="x")])
    with pytest.raises(ValueError):
        GoldItem(id="a", question="q", qtype=QType.semantic, style=Style.no_id, gold=[])
    with pytest.raises(ValueError):
        GoldItem(id="c", question="q", qtype=QType.comparison, style=Style.no_id, gold=[GoldRef(doc_id="x")])


def test_splits_keep_pairs_together_and_are_deterministic():
    items = []
    for n in range(10):
        items.append(_item(f"w{n}", pair=f"p{n}", style=Style.with_id))
        items.append(_item(f"n{n}", pair=f"p{n}"))
    out = assign_splits(items)
    by_pair = {}
    for it in out:
        by_pair.setdefault(it.pair_id, set()).add(it.split)
    assert all(len(s) == 1 for s in by_pair.values())
    assert {it.split for it in out} == {"dev", "test"}
    assert [i.split for i in assign_splits(items)] == [i.split for i in out]


def test_section_list_matches_any_listed_section():
    ref = GoldRef(doc_id="pdf:A", section=["Abstract", "Results"])
    assert hit_at_k([("pdf:A", "results")], [ref], 1) == 1.0
    assert hit_at_k([("pdf:A", "Methods")], [ref], 1) == 0.0


def test_alternative_locations_count_once_as_one_fact():
    ref = GoldRef(doc_id="pdf:A", section="Results",
                  alt_refs=[GoldRef(doc_id="fda:x", section="clinical_studies")])
    assert hit_at_k([("fda:x", "clinical_studies")], [ref], 1) == 1.0
    assert recall_at_k([("fda:x", "clinical_studies"), ("pdf:A", "Results")], [ref], 2) == 1.0


def test_matching_is_maximum_not_greedy():
    # Greedy would give rank 1 to the section=None ref and leave the Results ref unmatched.
    gold = [GoldRef(doc_id="pdf:A"), GoldRef(doc_id="pdf:A", section="Results")]
    got = [("pdf:A", "Results"), ("pdf:A", "Abstract")]
    assert recall_at_k(got, gold, 2) == 1.0
    assert reciprocal_rank(got, gold, 2) == 1.0
    assert hit_at_k(got, gold, 1) == 1.0


def test_also_doc_ids_do_not_relax_section():
    ref = GoldRef(doc_id="primary", section="Results", also_doc_ids=["alt_doc"])
    assert hit_at_k([("alt_doc", "Abstract")], [ref], 1) == 0.0
    equiv = GoldRef(doc_id="primary", section="Results",
                    alt_refs=[GoldRef(doc_id="alt_doc", section="Abstract")])
    assert hit_at_k([("alt_doc", "Abstract")], [equiv], 1) == 1.0

