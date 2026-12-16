"""Dump every source document to readable text and build an inventory.

Purpose: help you WRITE GOLD BY HAND. Open data/processed/text/<doc>.txt, find a fact,
note the section, and add a golden-set line. This is intentionally not the RAG parser
(chunking and section detection are stage 2 experiments).

Outputs:
  data/processed/text/<doc_id with ':' -> '__'>.txt
  data/processed/doc_inventory.csv      doc_id, source, nct_id, pages, chars, path
  data/processed/trials_overview.csv    one row per trial from the AACT table (+ which docs exist)

Run:  python scripts/doc_inventory.py
"""

from __future__ import annotations

import csv
import json
import xml.etree.ElementTree as ET
from pathlib import Path

import pandas as pd

from rag import config as C


# Documents removed from the indexed corpus. Keep the reason here so a rebuild does not bring them back.
#   pubmed:NCT03924869_39298144: the PubMed record tagged NCT03924869 is the LUSTRE paper (SBRT vs
#   hypofractionated radiotherapy), not KEYNOTE-867. q013a/b gold points at pdf:NCT03924869 instead.
EXCLUDED_DOC_IDS = {"pubmed:NCT03924869_39298144"}


def _safe(doc_id: str) -> str:
    return doc_id.replace(":", "__").replace("/", "_").replace(" ", "_")


def dump_pdf(path: Path) -> tuple[str, int]:
    import pymupdf  # PyMuPDF

    parts = []
    with pymupdf.open(path) as doc:
        for i, page in enumerate(doc, 1):
            parts.append(f"\n=== PAGE {i} ===\n{page.get_text('text')}")
    return "".join(parts), len(parts)


def dump_xml(path: Path) -> tuple[str, int]:
    root = ET.parse(path).getroot()
    text = "\n".join(t.strip() for t in root.itertext() if t and t.strip())
    return text, 1


def dump_fda(path: Path) -> tuple[str, int]:
    data = json.loads(path.read_text(encoding="utf-8"))
    parts = []
    # openFDA label files look like {"meta": {...}, "results": [ {section: [text, ...], ...} ]}
    if isinstance(data, dict) and data.get("results"):
        data = data["results"][0]
    if isinstance(data, dict):
        for key, val in data.items():
            body = "\n".join(map(str, val)) if isinstance(val, list) else str(val)
            parts.append(f"\n=== SECTION: {key} ===\n{body}")
    else:
        parts.append(json.dumps(data, indent=1))
    return "".join(parts), len(parts)


def main() -> None:
    C.TEXT_DIR.mkdir(parents=True, exist_ok=True)
    rows = []
    sources = [
        ("pdf", sorted(C.PDF_DIR.glob("*.pdf")), dump_pdf),
        ("pubmed", sorted(C.XML_DIR.glob("*.xml")), dump_xml),
        ("fda", sorted(C.FDA_DIR.glob("*.json")), dump_fda),
    ]
    for source, files, fn in sources:
        for p in files:
            doc_id = C.doc_id_for(p)
            if doc_id in EXCLUDED_DOC_IDS:
                print(f"- skipped (excluded): {doc_id}")
                continue
            try:
                text, units = fn(p)
            except Exception as e:  # keep going; report at the end
                print(f"! {doc_id}: {e}")
                continue
            out = C.TEXT_DIR / f"{_safe(doc_id)}.txt"
            out.write_text(text, encoding="utf-8")
            rows.append(
                {
                    "doc_id": doc_id,
                    "source": source,
                    "nct_id": C.nct_from_name(p.name) or "",
                    "units": units,
                    "chars": len(text),
                    "path": str(p.relative_to(C.ROOT)),
                }
            )

    inv = pd.DataFrame(rows)
    inv.to_csv(C.PROCESSED / "doc_inventory.csv", index=False, quoting=csv.QUOTE_MINIMAL)
    print(inv.groupby("source").agg(docs=("doc_id", "count"), chars=("chars", "sum")))

    if C.AACT_CSV.exists():
        trials = pd.read_csv(C.AACT_CSV)
        have = inv[inv.nct_id != ""].groupby("nct_id")["source"].apply(lambda s: ",".join(sorted(set(s))))
        trials["docs_available"] = trials["nct_id"].map(have).fillna("")
        trials.to_csv(C.PROCESSED / "trials_overview.csv", index=False)
        n_docs = (trials["docs_available"] != "").sum()
        print(f"trials in AACT table: {len(trials)} | with at least one document: {n_docs}")
        print("columns:", ", ".join(trials.columns))


if __name__ == "__main__":
    main()
