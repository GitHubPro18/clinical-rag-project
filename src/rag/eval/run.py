"""Score a retriever on the golden set: per query, then aggregated with bootstrap CIs.

Pure functions. The retriever is passed in as a function `(question, k) -> list[Hit]`, so tests
can use a fake one and the same code scores any later pipeline (hybrid, reranked, ...).

Only answerable items are scored. Unanswerable items have no gold, so recall and ranking metrics
are undefined for them; they are retrieved (their scores are useful later for abstention) and
counted, but excluded from the means.
"""

from __future__ import annotations

import time
from collections import defaultdict
from collections.abc import Callable
from dataclasses import dataclass, field

from rag.eval.metrics import bootstrap_ci, paired_bootstrap, score_query
from rag.eval.schema import GoldItem
from rag.retrieve import Hit

Retriever = Callable[[str, int], list[Hit]]
DEFAULT_KS = (5, 10)


@dataclass
class QueryResult:
    item: GoldItem
    hits: list[Hit]
    latency_ms: float
    scores: dict[str, float] = field(default_factory=dict)  # empty for unanswerable items


def metric_keys(ks=DEFAULT_KS) -> list[str]:
    return [f"{m}@{k}" for k in ks for m in ("hit", "recall", "mrr", "ndcg")]


def evaluate(items: list[GoldItem], retriever: Retriever, ks=DEFAULT_KS) -> list[QueryResult]:
    """Retrieve max(ks) chunks per question and score each cutoff on the same ranking."""
    kmax = max(ks)
    out = []
    for item in items:
        t0 = time.perf_counter()
        hits = retriever(item.question, kmax)
        latency = (time.perf_counter() - t0) * 1000
        scores: dict[str, float] = {}
        if item.answerable:
            retrieved = [(h.doc_id, h.section) for h in hits]
            for k in ks:
                s = score_query(retrieved, item.gold, k)
                scores[f"hit@{k}"] = s[f"hit@{k}"]
                scores[f"recall@{k}"] = s[f"recall@{k}"]
                scores[f"mrr@{k}"] = s["mrr"]
                scores[f"ndcg@{k}"] = s[f"ndcg@{k}"]
        out.append(QueryResult(item, hits, latency, scores))
    return out


def group_results(results: list[QueryResult]) -> dict[str, list[QueryResult]]:
    """'all', 'qtype=...', 'style=...' groups over the scored (answerable) results."""
    scored = [r for r in results if r.scores]
    groups: dict[str, list[QueryResult]] = {"all": scored}
    by_q, by_s = defaultdict(list), defaultdict(list)
    for r in scored:
        by_q[r.item.qtype.value].append(r)
        by_s[r.item.style.value].append(r)
    for q in sorted(by_q):
        groups[f"qtype={q}"] = by_q[q]
    for s in sorted(by_s):
        groups[f"style={s}"] = by_s[s]
    return groups


def aggregate(results: list[QueryResult], keys: list[str]) -> dict[str, dict]:
    """{group: {"n": n, key: (mean, lo, hi)}} with 95% bootstrap CIs over questions."""
    table = {}
    for name, rs in group_results(results).items():
        row = {"n": len(rs)}
        for key in keys:
            row[key] = bootstrap_ci([r.scores[key] for r in rs])
        table[name] = row
    return table


def style_gap(results: list[QueryResult], key: str):
    """with_id minus no_id on the same fact, paired by pair_id. None if there are no pairs.

    Returns (mean_diff, lo, hi, p_with_id_not_better, n_pairs).
    """
    by_pair: dict[str, dict[str, float]] = defaultdict(dict)
    for r in results:
        if r.scores and r.item.pair_id:
            by_pair[r.item.pair_id][r.item.style.value] = r.scores[key]
    pairs = [v for v in by_pair.values() if "with_id" in v and "no_id" in v]
    if not pairs:
        return None
    a = [p["with_id"] for p in pairs]
    b = [p["no_id"] for p in pairs]
    return (*paired_bootstrap(a, b), len(pairs))
