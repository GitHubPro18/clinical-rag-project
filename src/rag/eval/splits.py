"""Dev/test split: stratified by question type, paired questions stay together."""

from __future__ import annotations

import random
from collections import defaultdict

from rag.eval.schema import GoldItem


def assign_splits(items: list[GoldItem], dev_frac: float = 0.6, seed: int = 42) -> list[GoldItem]:
    """Return items with `split` set. Items sharing a pair_id always get the same split,
    so the with_id and no_id version of a fact cannot leak across dev/test."""
    groups: dict[str, list[GoldItem]] = defaultdict(list)
    for it in items:
        groups[it.pair_id or it.id].append(it)

    by_type: dict[str, list[str]] = defaultdict(list)
    for gid, members in groups.items():
        by_type[members[0].qtype.value].append(gid)

    rng = random.Random(seed)
    split_of: dict[str, str] = {}
    for qtype in sorted(by_type):
        gids = sorted(by_type[qtype])
        rng.shuffle(gids)
        n_dev = round(len(gids) * dev_frac)
        if len(gids) >= 2:  # keep at least one group on each side when possible
            n_dev = min(max(n_dev, 1), len(gids) - 1)
        for i, gid in enumerate(gids):
            split_of[gid] = "dev" if i < n_dev else "test"

    return [it.model_copy(update={"split": split_of[it.pair_id or it.id]}) for it in items]
