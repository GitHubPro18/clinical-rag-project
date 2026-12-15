# clinical-rag-lab

Staged, measurable RAG learning project on Phase III clinical-trial documents. Free/open-source, local only.
Plan and rationale: [ROADMAP.md](ROADMAP.md). Golden-set instructions: [eval/README.md](eval/README.md).

## Get the data (not committed)
The source documents come from [andresrogers/ai-clinical-trials-rag](https://github.com/andresrogers/ai-clinical-trials-rag)
and are not redistributed here. From this project's folder:
```powershell
git clone --depth 1 https://github.com/andresrogers/ai-clinical-trials-rag.git ..\ref-repo
New-Item -ItemType Directory -Force data\raw\aact | Out-Null
Copy-Item -Recurse -Force ..\ref-repo\data\raw\pdf_studies, ..\ref-repo\data\raw\fda_labels, ..\ref-repo\data\raw\pubmed_semantic_data data\raw\
Copy-Item -Force ..\ref-repo\data\processed\master_ai_trials_dataset.csv, ..\ref-repo\data\processed\rag_ready_trials.csv, ..\ref-repo\data\processed\dataset_summary.json, ..\ref-repo\data\queries\aact_query.sql data\raw\aact\
New-Item -ItemType Directory -Force data\raw\reference | Out-Null
Copy-Item -Force ..\ref-repo\data\processed\ground_truth_final.json data\raw\reference\
```

## Setup (Windows PowerShell)
```powershell
python -m venv .venv
.venv\Scripts\python -m pip install -e ".[dev]"
.venv\Scripts\python -m pytest
.venv\Scripts\python scripts\doc_inventory.py   # readable text + inventory in data\processed
```
Later stages: `pip install -e ".[embed]"`, `".[sparse]"`, `".[llm]"`, `".[sql]"` (see pyproject.toml).

## Layout
```
data/raw/{pdf_studies,pubmed_semantic_data,fda_labels,aact}   source data (gitignored; see "Get the data")
eval/candidates.jsonl                                        drafted questions awaiting review
data/processed/                                              regenerable artifacts (gitignored)
eval/golden_set.jsonl                                        hand-written gold (empty; stage 0 task)
eval/reference_set.jsonl                                     the reference project's questions, trial-level gold
src/rag/eval/{schema,metrics,splits}.py                      golden-set schema, hit/recall/MRR/nDCG, bootstrap CIs, dev/test split
src/rag/tracking.py                                          experiments/results.csv logger
scripts/{doc_inventory,check_candidates,make_splits,build_reference_set}.py
```

## Stage status
- [x] Stage 0 tooling: data copied, inventory, gold schema, metrics, splits, tests
- [ ] Stage 0: review the 21 candidates, grow to ~50-60 golden questions
- [ ] Stage 1+: see ROADMAP.md
