"""Validate eval/golden_set.jsonl, assign dev/test splits, and print a coverage report.

Run after adding questions:  python scripts/make_splits.py
Splits are deterministic (seed 42) and keep paired questions together. Re-running after
adding questions can move items; do your alpha/threshold tuning only on 'dev', and freeze
the file before you report 'test' numbers.
"""

from __future__ import annotations

from collections import Counter

from rag.config import GOLD_PATH
from rag.eval.schema import load_gold, save_gold
from rag.eval.splits import assign_splits


def main() -> None:
    items = load_gold(GOLD_PATH)
    if not items:
        print(f"{GOLD_PATH} is empty. See eval/README.md for how to add questions.")
        return
    items = assign_splits(items)
    save_gold(items, GOLD_PATH)

    print(f"{len(items)} questions")
    print("\nby type x split")
    c = Counter((i.qtype.value, i.split) for i in items)
    for t in sorted({k[0] for k in c}):
        print(f"  {t:14s} dev={c[(t, 'dev')]:3d} test={c[(t, 'test')]:3d}")
    styles = Counter(i.style.value for i in items)
    print("\nstyles:", dict(styles))
    unpaired = [i.id for i in items if i.style.value == "with_id" and not i.pair_id]
    if unpaired:
        print(f"note: {len(unpaired)} with_id questions have no no_id partner (pair_id)")


if __name__ == "__main__":
    main()
