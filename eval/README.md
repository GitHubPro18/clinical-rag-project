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
- Do not look at retriever output while labeling. Do not copy the reference repo's `ground_truth_final.json` into the golden set.
- Freeze the file before reporting `test` numbers. Tune only on `dev`.

## Second benchmark: `reference_set.jsonl`
The reference project's 200 questions (10 templates x 20 trials), rebuilt by `python scripts/build_reference_set.py`
from their `ground_truth_final.json`. Edit the script, not the `.jsonl`. Questions are theirs (MIT licence,
Copyright (c) 2026 Andres Rogers).

| item | question |
|---|---|
| `gtNNNa` (`with_id`) | their wording, naming the NCT id and official title |
| `gtNNNb` (`no_id`) | same template, the trial replaced by a short description |

- **Gold is trial-level.** Any section of the trial's PDF or PubMed record counts. It tests "found the right study",
  not "found the right passage". The two LEAP-007 trials share one paper, so either one's files count.
- **Their answers and source chunks are not used.** The chunks came from their own retriever, and spot checks found
  wrong answers (rows 6, 27, 137, 172: another trial's numbers, or the wrong kind of rate).
- **40 items are `unanswerable`** (the "AI innovations" template). Leave them out of retrieval metrics
  (`item.answerable`) and use them to test abstention.
- **Split is by trial**, so no trial appears in both `dev` and `test`.
- **Known limits:** an FDA label that repeats a trial's results counts as a miss; some trials' files are conference
  abstract books or overview papers that hold little about the trial, so trial-level hits can be generous or empty
  of the actual answer.
- **Not comparable with their published numbers:** different chunking and a different definition of a hit.

Report it beside the golden set, never instead of it: `with_id` minus `no_id` is how much the trial name was helping.

## Split: fact-aware, not reshuffled
`make_splits.py` keeps `with_id`/`no_id` pairs together, but it does not know which facts questions share. Records were assigned by hand so that no gold fact appears in both `dev` and `test`. `q022` (IMforte vs KRYSTAL-12 HR) and `q030` (KRYSTAL-12 vs EVOKE-01 PFS) are in `test` because they share the KRYSTAL-12 HR 0.58 fact. `q017` (the KRYSTAL-12 HR as a numeric question) was removed for the same reason, since it duplicated that fact in `dev`. Re-running `make_splits.py` reshuffles everything and undoes these assignments, so do not re-run it without re-applying them.
