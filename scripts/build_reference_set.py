"""Build eval/reference_set.jsonl from the reference project's ground_truth_final.json.

Only the QUESTIONS are reused. Their answers and source chunks are ignored (see eval/README.md).
Each of the 200 rows becomes two items with the same pair_id:
  gtNNNa  with_id  their wording, which names the NCT id and official title
  gtNNNb  no_id    same question, the trial replaced by a short description
Gold is trial-level: any section of the trial's PDF or PubMed record counts.

Run:  python scripts/build_reference_set.py
"""

from __future__ import annotations

import json
import random

from rag.config import RAW, REFERENCE_PATH, SEED, XML_DIR
from rag.eval.schema import GoldItem, GoldRef, QType, Style, save_gold

SOURCE = RAW / "reference" / "ground_truth_final.json"

# Written by hand from each trial's official title. No NCT ids or trial acronyms.
DESCRIPTIONS = {
    "NCT04205812": "the phase 3 trial of retifanlimab plus platinum-based chemotherapy as first-line treatment for metastatic non-small cell lung cancer",
    "NCT04194944": "the phase 3 trial of first-line selpercatinib in RET fusion-positive non-small cell lung cancer",
    "NCT03594747": "the phase 3 trial of tislelizumab plus chemotherapy as first-line treatment for advanced squamous non-small cell lung cancer",
    "NCT03663205": "the phase 3 trial of tislelizumab plus pemetrexed and platinum chemotherapy as first-line treatment for advanced non-squamous non-small cell lung cancer",
    "NCT04035486": "the phase 3 trial of first-line osimertinib with or without platinum-pemetrexed chemotherapy in EGFR-mutated advanced non-small cell lung cancer",
    "NCT03703297": "the phase 3 trial of durvalumab, with or without tremelimumab, after concurrent chemoradiotherapy for limited-stage small cell lung cancer",
    "NCT03515837": "the phase 3 trial of pemetrexed-platinum chemotherapy with or without pembrolizumab for EGFR-mutated metastatic non-squamous non-small cell lung cancer resistant to tyrosine kinase inhibitors",
    "NCT03829332": "the global phase 3 trial of first-line pembrolizumab with or without lenvatinib in PD-L1-positive metastatic non-small cell lung cancer",
    "NCT05091567": "the phase 3 trial of maintenance lurbinectedin plus atezolizumab for extensive-stage small cell lung cancer",
    "NCT03425643": "the phase 3 trial of neoadjuvant and adjuvant pembrolizumab with platinum chemotherapy for resectable stage II to IIIB non-small cell lung cancer",
    "NCT03811002": "the phase 3 trial of adding atezolizumab to chemoradiotherapy for limited-stage small cell lung cancer",
    "NCT04676412": "the China extension of the phase 3 trial of first-line pembrolizumab with or without lenvatinib in PD-L1-positive metastatic non-small cell lung cancer",
    "NCT05089734": "the phase 3 trial of sacituzumab govitecan versus docetaxel for previously treated advanced non-small cell lung cancer",
    "NCT04256421": "the phase 3 trial of adding tiragolumab to atezolizumab, carboplatin and etoposide for untreated extensive-stage small cell lung cancer",
    "NCT05226598": "the phase 3 trial of a pembrolizumab-vibostolimab coformulation plus chemotherapy as first-line treatment for metastatic non-small cell lung cancer",
    "NCT03447769": "the phase 3 trial of adjuvant canakinumab for completely resected non-small cell lung cancer",
    "NCT03976375": "the phase 3 trial of lenvatinib plus pembrolizumab versus docetaxel for metastatic non-small cell lung cancer that progressed after chemotherapy and immunotherapy",
    "NCT05740566": "the phase 3 trial of tarlatamab versus chemotherapy for relapsed small cell lung cancer",
    "NCT03521154": "the phase 3 trial of osimertinib after chemoradiotherapy for unresectable stage III EGFR-mutated non-small cell lung cancer",
    "NCT04063163": "the phase 3 trial of serplulimab added to chemotherapy for previously untreated extensive-stage small cell lung cancer",
}

# Trials reported in the same paper: a hit on either trial's files is correct.
SAME_PAPER = [{"NCT03829332", "NCT04676412"}]

# The 10 templates, recognised by their opening words.
QTYPES = {
    "What were the exact inclusion criteria": QType.eligibility,
    "List all exclusion criteria": QType.eligibility,
    "Describe the trial design": QType.semantic,
    "What was the primary endpoint": QType.semantic,
    "What secondary endpoints": QType.semantic,
    "What were the primary endpoint results": QType.numeric,
    "Summarize the key secondary endpoint": QType.numeric,
    "What were the most common adverse events": QType.safety,
    "What statistical methods": QType.semantic,
    "Did this clinical study incorporate any AI": QType.unanswerable,  # no document answers it
}


def paper_group(nct: str) -> set[str]:
    return next((g for g in SAME_PAPER if nct in g), {nct})


def gold_for(nct: str) -> GoldRef:
    docs = []
    for n in [nct, *sorted(paper_group(nct) - {nct})]:
        docs.append(f"pdf:{n}")
        xml = sorted(XML_DIR.glob(f"{n}_*.xml"))
        if not xml:
            raise SystemExit(f"no PubMed XML for {n} in {XML_DIR}")
        docs += [f"pubmed:{p.stem}" for p in xml]
    return GoldRef(doc_id=docs[0], also_doc_ids=docs[1:])


def trial_splits(ncts: list[str], dev_frac: float = 0.6) -> dict[str, str]:
    """Split by trial (not by question), so tuning on dev never sees a test trial's documents as targets."""
    groups = sorted({tuple(sorted(paper_group(n))) for n in ncts})
    random.Random(SEED).shuffle(groups)
    n_dev = round(len(groups) * dev_frac)
    return {n: "dev" if i < n_dev else "test" for i, g in enumerate(groups) for n in g}


def build(rows: list[dict]) -> list[GoldItem]:
    split = trial_splits([r["nct_id"] for r in rows])
    items = []
    for r in rows:
        nct = r["nct_id"]
        template = r["question"].split("': ", 1)[1]
        qtype = next(t for prefix, t in QTYPES.items() if template.startswith(prefix))
        pair = f"gt{r['row_id']:03d}"
        gold = [] if qtype == QType.unanswerable else [gold_for(nct)]
        for suffix, style, question in (
            ("a", Style.with_id, r["question"]),
            ("b", Style.no_id, f"Regarding {DESCRIPTIONS[nct]}: {template}"),
        ):
            items.append(GoldItem(id=pair + suffix, pair_id=pair, style=style, qtype=qtype, nct_id=nct,
                                  question=question, gold=gold, split=split[nct]))
    return items


def main() -> None:
    if not SOURCE.exists():
        raise SystemExit(f"missing {SOURCE}; see eval/README.md")
    items = build(json.loads(SOURCE.read_text(encoding="utf-8")))
    save_gold(items, REFERENCE_PATH)
    scored = sum(i.answerable for i in items)
    print(f"{len(items)} items -> {REFERENCE_PATH.name}: {scored} scored for retrieval, {len(items) - scored} unanswerable")
    for s in ("dev", "test"):
        print(f"  {s}: {len({i.nct_id for i in items if i.split == s})} trials, {sum(i.split == s for i in items)} items")


if __name__ == "__main__":
    main()
