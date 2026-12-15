"""Project paths and document-id conventions."""

from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
RAW = DATA / "raw"
PROCESSED = DATA / "processed"
PDF_DIR = RAW / "pdf_studies"
XML_DIR = RAW / "pubmed_semantic_data" / "xml_files"
FDA_DIR = RAW / "fda_labels"
AACT_CSV = RAW / "aact" / "master_ai_trials_dataset.csv"
TEXT_DIR = PROCESSED / "text"
EVAL_DIR = ROOT / "eval"
GOLD_PATH = EVAL_DIR / "golden_set.jsonl"
REFERENCE_PATH = EVAL_DIR / "reference_set.jsonl"
RESULTS_CSV = ROOT / "experiments" / "results.csv"

SEED = 42

_NCT = re.compile(r"(NCT\d{8})", re.I)


def nct_from_name(name: str) -> str | None:
    m = _NCT.search(name)
    return m.group(1).upper() if m else None


def doc_id_for(path: Path) -> str:
    """Stable document id used in the golden set and in retrieval results.

    pdf:NCT03088813 | pubmed:<file stem> | fda:<drug name>
    """
    path = Path(path)
    parent = path.parent.name
    if parent == "pdf_studies":
        return f"pdf:{path.stem}"
    if parent == "xml_files":
        return f"pubmed:{path.stem}"
    if parent == "fda_labels":
        return f"fda:{path.stem.removesuffix('_label')}"
    raise ValueError(f"Unknown source folder for {path}")
