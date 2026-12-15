"""Retrieval metrics at the (doc_id, section) level, plus bootstrap statistics.

A retrieved item is a (doc_id, section) pair. A gold ref with section=None matches
any section of that document. Every gold ref can be credited at most once, so
returning five chunks from the same gold section does not inflate recall or nDCG.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np

from rag.eval.schema import GoldRef

Retrieved = tuple[str, str | None]  # (doc_id, section)


def _norm(s: str | None) -> str | None:
    return None if s is None else " ".join(s.casefold().split())


def _own_match(item: Retrieved, ref: GoldRef) -> bool:
    if item[0] != ref.doc_id and item[0] not in ref.also_doc_ids:
        return False
    if ref.section is None:
        return True
    wanted = ref.section if isinstance(ref.section, list) else [ref.section]
    return _norm(item[1]) in {_norm(s) for s in wanted}


def matches(item: Retrieved, ref: GoldRef) -> bool:
    return _own_match(item, ref) or any(matches(item, alt) for alt in ref.alt_refs)


def _credit(retrieved: Sequence[Retrieved], gold: Sequence[GoldRef], k: int) -> list[int]:
    """For each rank in top-k, 1 if it is matched to a distinct gold ref.

    Maximum bipartite matching (Kuhn's augmenting paths) between ranks and gold refs.
    Ranks are processed in order, and an earlier rank that is matched is never
    unmatched by a later augmentation, so ties go to earlier ranks. Greedy assignment
    can undercount: a rank may grab a gold ref that a later rank needed exclusively.
    """
    items = list(retrieved[:k])
    adj = [[gi for gi, ref in enumerate(gold) if matches(item, ref)] for item in items]
    gold_owner: dict[int, int] = {}  # gold index -> rank index

    def augment(r: int, seen: set[int]) -> bool:
        for gi in adj[r]:
            if gi in seen:
                continue
            seen.add(gi)
            if gi not in gold_owner or augment(gold_owner[gi], seen):
                gold_owner[gi] = r
                return True
        return False

    out = [0] * len(items)
    for r in range(len(items)):
        if adj[r] and augment(r, set()):
            out[r] = 1
    return out


def hit_at_k(retrieved, gold, k: int) -> float:
    return float(any(_credit(retrieved, gold, k)))


def recall_at_k(retrieved, gold, k: int) -> float:
    return sum(_credit(retrieved, gold, k)) / len(gold) if gold else 0.0


def reciprocal_rank(retrieved, gold, k: int | None = None) -> float:
    k = k or len(retrieved)
    for rank, hit in enumerate(_credit(retrieved, gold, k), start=1):
        if hit:
            return 1.0 / rank
    return 0.0


def ndcg_at_k(retrieved, gold, k: int) -> float:
    rels = _credit(retrieved, gold, k)
    dcg = sum(r / math.log2(i + 2) for i, r in enumerate(rels))
    ideal = sum(1 / math.log2(i + 2) for i in range(min(len(gold), k)))
    return dcg / ideal if ideal else 0.0


def score_query(retrieved, gold, k: int = 5) -> dict[str, float]:
    return {
        f"hit@{k}": hit_at_k(retrieved, gold, k),
        f"recall@{k}": recall_at_k(retrieved, gold, k),
        "mrr": reciprocal_rank(retrieved, gold, k),
        f"ndcg@{k}": ndcg_at_k(retrieved, gold, k),
    }


def bootstrap_ci(values: Sequence[float], n: int = 10_000, alpha: float = 0.05, seed: int = 42):
    """Percentile bootstrap CI for the mean. Returns (mean, lo, hi)."""
    v = np.asarray(values, dtype=float)
    if v.size == 0:
        return (float("nan"),) * 3
    rng = np.random.default_rng(seed)
    means = v[rng.integers(0, v.size, size=(n, v.size))].mean(axis=1)
    return float(v.mean()), float(np.quantile(means, alpha / 2)), float(np.quantile(means, 1 - alpha / 2))


def paired_bootstrap(a: Sequence[float], b: Sequence[float], n: int = 10_000, seed: int = 42):
    """Compare two systems scored on the SAME questions.

    Returns (mean_diff_a_minus_b, lo, hi, p_a_not_better) where p_a_not_better is the
    fraction of resamples in which A's mean is <= B's mean.
    """
    d = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    if d.size == 0:
        return (float("nan"),) * 4
    rng = np.random.default_rng(seed)
    means = d[rng.integers(0, d.size, size=(n, d.size))].mean(axis=1)
    return (
        float(d.mean()),
        float(np.quantile(means, 0.025)),
        float(np.quantile(means, 0.975)),
        float((means <= 0).mean()),
    )
