# Golden set: how to write it

`golden_set.jsonl` is the most important file in this project. Every later stage is judged on it.
It starts empty on purpose: **gold must come from you reading the documents, not from running a retriever.**

## Workflow
1. `python scripts/doc_inventory.py` -> readable text in `data/processed/text/`, list in `data/processed/doc_inventory.csv`,
   trial table in `data/processed/trials_overview.csv`.
2. Open a document, find a fact, note the doc and the section/heading it lives under.
3. Add one JSON line to `golden_set.jsonl` (schema in `src/rag/eval/schema.py`).
4. `python scripts/make_splits.py` validates the file and assigns `dev` / `test`.

## Candidates -> gold
`eval/candidates.jsonl` holds drafted questions (21 so far). Each gold ref has a **verbatim quote**, and
`python scripts/check_candidates.py` proves the quote exists in the document, flags section mismatches, and proves that
unanswerable questions name things absent from the corpus. A candidate is NOT gold until you read it, agree, and move
the line into `golden_set.jsonl`. Add more the same way (copy a line, change the fact, run the checker).

Section vocabulary: PDFs use `Abstract | Methods | Results | Discussion`; FDA labels use the openFDA key
(`boxed_warning`, `contraindications`, `warnings_and_cautions`, ...). Use `"section": null` when a fact legitimately lives in
several sections. Use `also_doc_ids` for the same paper in another file (PDF vs PubMed XML) and pick a quote that both contain.

## One line looks like
```json
{"id":"q001a","pair_id":"q001","style":"with_id","qtype":"eligibility","nct_id":"NCT00000000","question":"<question that names the trial>","gold":[{"doc_id":"pdf:NCT00000000","section":"Methods"}],"answer":"<short answer you wrote>"}
{"id":"q001b","pair_id":"q001","style":"no_id","qtype":"eligibility","question":"<same fact, trial not named; describe it by drug/condition>","gold":[{"doc_id":"pdf:NCT00000000","section":"Methods"}]}
```
(Values above are placeholders showing the shape, not real gold.)

## Targets (about 50-60 questions)
| qtype | how many | notes |
|---|---|---|
| exact_lookup | 8 | names an NCT id or drug code (MRTX849, DS-8201a) |
| semantic | 12 | paraphrased concept questions |
| numeric | 8 | p-value, enrollment, deaths; answer also exists in the AACT table |
| eligibility | 6 | inclusion/exclusion criteria |
| safety | 8 | adverse events, FDA label warnings |
| comparison | 6 | gold from 2+ documents |
| unanswerable | 8 | plausible but NOT in the corpus; `gold` must be empty |

Write most answerable facts twice (`with_id` and `no_id`, same `pair_id`). The score gap between the two shows how much
of the reference project's retrieval quality came from the trial ID leaking into the query.

## Rules
- Section is the heading as it appears in the text (`Results`, `Adverse Reactions`, `Eligibility`). Use `null` only if the whole
  document is acceptable evidence.
- Do not look at retriever output while labeling. Do not copy the reference repo's `ground_truth_final.json`.
- Freeze the file before reporting `test` numbers. Tune only on `dev`.
