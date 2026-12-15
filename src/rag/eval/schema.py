"""Golden-set schema. One JSON object per line in eval/golden_set.jsonl.

Gold is expressed as (doc_id, section) references, NOT chunk ids, so it survives
re-chunking and lets flat and hierarchical pipelines be scored on the same target.
"""

from __future__ import annotations

import json
from enum import Enum
from pathlib import Path

from pydantic import BaseModel, Field, model_validator


class QType(str, Enum):
    exact_lookup = "exact_lookup"        # names an NCT id / drug code
    semantic = "semantic"                # paraphrased concept question
    numeric = "numeric"                  # p-value, enrollment, deaths ...
    eligibility = "eligibility"
    safety = "safety"                    # adverse events, FDA label warnings
    comparison = "comparison"            # needs 2+ documents
    unanswerable = "unanswerable"        # corpus does not contain the answer


class Style(str, Enum):
    with_id = "with_id"      # question mentions the NCT id / trial name
    no_id = "no_id"          # same fact asked without naming the trial


class GoldRef(BaseModel):
    doc_id: str                          # e.g. "pdf:NCT03088813", "fda:pembrolizumab"
    section: str | list[str] | None = None  # str, list (any of these counts), or None = any section
    quote: str | None = None             # verbatim evidence snippet (checked by scripts/check_candidates.py)
    also_doc_ids: list[str] = Field(default_factory=list)  # equivalent docs (e.g. the PubMed XML of the same paper)
    alt_refs: list["GoldRef"] = Field(default_factory=list)  # other places that also answer the fact (any one counts)


class GoldItem(BaseModel):
    id: str
    question: str
    qtype: QType
    style: Style
    pair_id: str | None = None           # links the with_id / no_id versions of one fact
    nct_id: str | None = None
    gold: list[GoldRef] = Field(default_factory=list)
    answer: str | None = None            # short reference answer, written by you
    split: str | None = None             # "dev" | "test", assigned by scripts/make_splits.py
    notes: str | None = None

    @model_validator(mode="after")
    def _check(self) -> "GoldItem":
        if self.qtype == QType.unanswerable:
            if self.gold:
                raise ValueError(f"{self.id}: unanswerable items must have empty gold")
        elif not self.gold:
            raise ValueError(f"{self.id}: answerable items need at least one gold ref")
        if self.qtype == QType.comparison and len({g.doc_id for g in self.gold}) < 2:
            raise ValueError(f"{self.id}: comparison items need gold from 2+ documents")
        if self.split not in (None, "dev", "test"):
            raise ValueError(f"{self.id}: split must be dev/test")
        return self

    @property
    def answerable(self) -> bool:
        return self.qtype != QType.unanswerable


def load_gold(path: Path) -> list[GoldItem]:
    items: list[GoldItem] = []
    seen: set[str] = set()
    for n, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
        line = line.strip()
        if not line or line.startswith("//"):
            continue
        try:
            item = GoldItem.model_validate_json(line)
        except Exception as e:  # surface the line number for hand-editing
            raise ValueError(f"{path}:{n}: {e}") from e
        if item.id in seen:
            raise ValueError(f"{path}:{n}: duplicate id {item.id}")
        seen.add(item.id)
        items.append(item)
    return items


def save_gold(items: list[GoldItem], path: Path) -> None:
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        for it in items:
            f.write(json.dumps(it.model_dump(mode="json"), ensure_ascii=False) + "\n")
