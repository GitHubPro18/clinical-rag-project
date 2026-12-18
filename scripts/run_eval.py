"""Score dense retrieval on the golden set.

Usage:
  python scripts/run_eval.py                     # dev split, print only
  python scripts/run_eval.py --log --notes "..." # also append to experiments/results.csv
  python scripts/run_eval.py --split test --confirm-test --log   # the single final test run

Writes one row per question to experiments/runs/stage1_<split>.csv so failing queries can be read.
The test split is for the final report only. It needs --confirm-test, and the script warns if a
test result for the same stage is already logged.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")

from rag import config as C  # noqa: E402
from rag.chunking import DEFAULT_OVERLAP, DEFAULT_SIZE  # noqa: E402
from rag.embed import BgeSmallEmbedder  # noqa: E402
from rag.eval.run import DEFAULT_KS, aggregate, evaluate, metric_keys, style_gap  # noqa: E402
from rag.eval.schema import load_gold  # noqa: E402
from rag.index import INDEX_DIR, open_index  # noqa: E402
from rag.retrieve import retrieve  # noqa: E402
from rag.tracking import log_result  # noqa: E402

STAGE = "stage1"


def fmt(ci) -> str:
    mean, lo, hi = ci
    return f"{mean:.2f} [{lo:.2f},{hi:.2f}]"


def test_already_logged() -> bool:
    if not C.RESULTS_CSV.exists():
        return False
    with open(C.RESULTS_CSV, newline="", encoding="utf-8") as f:
        return any(r["stage"] == STAGE and r["split"] == "test" for r in csv.DictReader(f))


def write_query_csv(path: Path, split: str, results, keys) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = ["id", "split", "qtype", "style", "pair_id", "question", "gold", *keys, "latency_ms", "retrieved"]
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in results:
            row = {
                "id": r.item.id,
                "split": split,
                "qtype": r.item.qtype.value,
                "style": r.item.style.value,
                "pair_id": r.item.pair_id or "",
                "question": r.item.question,
                "gold": "; ".join(f"{g.doc_id}:{g.section}" for g in r.item.gold),
                "latency_ms": round(r.latency_ms, 1),
                "retrieved": " ; ".join(f"{h.doc_id}|{h.section}|{h.score:.3f}" for h in r.hits),
            }
            row.update({k: r.scores.get(k, "") for k in keys})
            w.writerow(row)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["dev", "test"], default="dev")
    ap.add_argument("--ks", type=int, nargs="+", default=list(DEFAULT_KS))
    ap.add_argument("--query-prefix", default="", help="text prepended to every question")
    ap.add_argument("--log", action="store_true", help="append the result to experiments/results.csv")
    ap.add_argument("--notes", default="")
    ap.add_argument("--confirm-test", action="store_true", help="required to score the test split")
    args = ap.parse_args()

    if args.split == "test":
        if not args.confirm_test:
            print("The test split is for the final report. Re-run with --confirm-test to score it.")
            return 2
        if test_already_logged():
            print("WARNING: a stage1 test result is already logged. A second run is not a clean test.")

    items = [i for i in load_gold(C.GOLD_PATH) if i.split == args.split]
    embedder = BgeSmallEmbedder()
    col = open_index(INDEX_DIR, embedder)   # fails if the index was built with another setup
    ks = tuple(args.ks)
    keys = metric_keys(ks)

    results = evaluate(
        items, lambda q, k: retrieve(col, embedder, q, k, args.query_prefix), ks
    )
    n_unans = sum(1 for r in results if not r.scores)
    table = aggregate(results, keys)

    print(f"split={args.split}  questions={len(items)}  scored={table['all']['n']}  "
          f"unanswerable (retrieved, not scored)={n_unans}  chunks indexed={col.count()}")
    cols = [k for k in keys if k.startswith(("hit", "recall", "ndcg", "mrr"))]
    print(f"{'group':20s} {'n':>3s}  " + "  ".join(f"{k:>17s}" for k in cols))
    for name, row in table.items():
        print(f"{name:20s} {row['n']:3d}  " + "  ".join(f"{fmt(row[k]):>17s}" for k in cols))

    print("\nwith_id minus no_id on the same fact (paired by pair_id):")
    for k in ks:
        g = style_gap(results, f"hit@{k}")
        if g:
            d, lo, hi, p, n = g
            print(f"  hit@{k}: {d:+.2f} [{lo:+.2f},{hi:+.2f}]  pairs={n}  P(with_id not better)={p:.2f}")

    lat = sum(r.latency_ms for r in results) / len(results)
    print(f"\nmean latency per question (embed + search): {lat:.0f} ms")

    out = C.ROOT / "experiments" / "runs" / f"{STAGE}_{args.split}.csv"
    write_query_csv(out, args.split, results, keys)
    print(f"per-question results: {out}")

    if args.log:
        metrics = {k: table["all"][k][0] for k in keys}
        for name, row in table.items():
            if name != "all":
                for k in ks:
                    metrics[f"hit@{k}|{name}"] = row[f"hit@{k}"][0]
            metrics[f"n|{name}"] = float(row["n"])
        config = {
            "retrieval": "dense top-k, cosine, no filters",
            "embedder": embedder.config(),
            "chunk_size_tokens": DEFAULT_SIZE,
            "chunk_overlap_tokens": DEFAULT_OVERLAP,
            "query_prefix": args.query_prefix,
            "ks": list(ks),
            "index_metadata": dict(col.metadata),
        }
        log_result(STAGE, config, args.split, table["all"]["n"], metrics, lat, args.notes)
        print(f"logged to {C.RESULTS_CSV}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
