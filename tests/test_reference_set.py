import re
from collections import defaultdict

from rag.config import REFERENCE_PATH
from rag.eval.schema import load_gold

ITEMS = load_gold(REFERENCE_PATH)
LEAKS = re.compile(r"NCT\d{8}|\btitled\b|LEAP|KEY[A-Z]+|FLAURA|LAURA|ADRIATIC|CANOPY|POD1UM|MK-\d|HLX10|INCMGA", re.I)


def test_every_question_has_both_variants_with_same_target():
    pairs = defaultdict(list)
    for it in ITEMS:
        pairs[it.pair_id].append(it)
    assert len(ITEMS) == 400 and len(pairs) == 200
    for a, b in pairs.values():
        assert {a.style.value, b.style.value} == {"with_id", "no_id"}
        assert (a.gold, a.split, a.qtype, a.nct_id) == (b.gold, b.split, b.qtype, b.nct_id)


def test_rewritten_questions_do_not_name_the_trial():
    rewritten = [i for i in ITEMS if i.style.value == "no_id"]
    assert not [i.id for i in rewritten if LEAKS.search(i.question)]
    assert len({i.question for i in rewritten}) == 200  # still tells the trials apart


def test_no_trial_is_in_both_splits():
    splits = defaultdict(set)
    for it in ITEMS:
        splits[it.nct_id].add(it.split)
    assert all(len(s) == 1 for s in splits.values())
    assert splits["NCT03829332"] == splits["NCT04676412"]


def test_gold_covers_the_trials_own_files():
    for it in ITEMS:
        if it.answerable:
            docs = [it.gold[0].doc_id, *it.gold[0].also_doc_ids]
            assert f"pdf:{it.nct_id}" in docs
            assert any(d.startswith(f"pubmed:{it.nct_id}_") for d in docs)
            assert it.gold[0].section is None
