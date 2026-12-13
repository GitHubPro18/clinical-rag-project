"""Append-only experiment log: one row per (stage, config, split)."""

from __future__ import annotations

import csv
import json
import time
from pathlib import Path

from rag.config import RESULTS_CSV

FIELDS = ["timestamp", "stage", "config", "split", "n_queries", "metrics", "latency_ms", "notes"]


def log_result(
    stage: str,
    config: dict,
    split: str,
    n_queries: int,
    metrics: dict[str, float],
    latency_ms: float | None = None,
    notes: str = "",
    path: Path = RESULTS_CSV,
) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    new = not path.exists()
    with open(path, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        if new:
            w.writeheader()
        w.writerow(
            {
                "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
                "stage": stage,
                "config": json.dumps(config, sort_keys=True),
                "split": split,
                "n_queries": n_queries,
                "metrics": json.dumps({k: round(v, 4) for k, v in metrics.items()}),
                "latency_ms": "" if latency_ms is None else round(latency_ms, 1),
                "notes": notes,
            }
        )
