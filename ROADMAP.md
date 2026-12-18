# Clinical Trials RAG: Learning Roadmap

Goal: rebuild the `ai-clinical-trials-rag` project yourself, changing the design at each stage to exercise a
concept from the AI System Design Guide (`06-retrieval-systems`, `14-evaluation-and-observability`).

Constraints: free / open-source only, runs locally. No agentic RAG, no GraphRAG (for now).

---

## 1. Reference architecture (verified by reading `src/biotech_rag/` and notebooks 02-03)

```
PDFs (pdfplumber, per page) --\
PubMed XML (ElementTree) ------+--> sections --> HybridScientificChunker --> Embedder --> Chroma
FDA label JSON (5 keys) ------/    (heading regex)  (LlamaIndex SentenceSplitter     (Qwen3-8B via OpenRouter,
                                                     750 tok / 150 overlap)            silent fallback MiniLM)

Question template (per NCT ID) --> vector top-5 WITH metadata filter nct_id --> LLM draft (JSON, citations)
   --> "expert review" (an LLM mock in notebook 03 cell 11) --> ground_truth_final.json
Eval: vector / hybrid (LangChain EnsembleRetriever, BM25 0.5/0.5, k=10) / hybrid+CrossEncoder rerank
      metrics = precision@5, recall, MRR on 10 random questions; RAGAS on 10 rows
```

Component facts:
| Area | What the code does | File |
|---|---|---|
| Chunking | Not semantic. `SentenceSplitter(750, 150)` applied to each "section"; fallback is a word-count window | `indexing/chunkers.py` |
| Section detection | Regex (ALL CAPS, `1. Word`, Abstract/Methods/...) run **per page**, so sections that span pages are cut and table lines in caps look like headings. Tables are appended to the end of the page, away from their captions | `data/pdf_processor.py` |
| FDA labels | Only 5 sections kept (indications, dosage, warnings, adverse reactions, clinical studies), else flattened `full_label` | `data/fda_parser.py` |
| Embeddings | Default `qwen/qwen3-embedding-8b` via OpenRouter (4096-d, paid). If the key is missing or the request fails it silently falls back to `all-MiniLM-L6-v2` (384-d) | `indexing/embedders.py` |
| Vector store | Chroma, one collection, metadata `nct_id`, `section_title`, `page`, `drug_name`. IDs are `{source}-{nct|drug|file}-p{page}-idx{n}` | `indexing/vectorstore.py`, notebook 02 |
| Hybrid | LangChain `EnsembleRetriever` over Chroma + `BM25Retriever` (weights 0.5/0.5, fixed, never tuned). BM25 index rebuilt in-memory from `collection.get()` | `retrieval/retrievers.py` |
| Rerank | `cross-encoder/ms-marco-MiniLM-L-6-v2`, **model re-instantiated on every query**; if unavailable falls back to an OpenRouter LLM scorer | `retrieval/retrievers.py` |
| Generation | Extractive JSON answer + citations + confidence + `missing_info`; retries; "N/A" when no evidence | `generation/ground_truth.py` |
| Evaluation | Custom retrieval metrics + RAGAS (context precision/recall, relevancy, faithfulness, factual correctness, semantic similarity) with a 1,679-line runner full of fallbacks for flaky judges | `evaluation/*` |
| Extraction | Per-trial structured field extraction, fuzzy drug-name canonicalization against FDA names, claim verification (NLI/QA) | `extraction/structured_extraction.py`, `evaluation/claim_verification.py` |
| Tests | Mostly 4-6 line stubs | `tests/` |

(I read the retrieval, indexing, parsing, ground-truth, retrieval-eval code and notebooks 02-03 closely; for
`ragas_runner.py`, `claim_verification.py` and `structured_extraction.py` I read outlines and key sections only.)

## 2. Problems we will fix (each becomes an experiment)

1. **Circular ground truth.** Gold answers/`source_chunks` come from the same vector retriever (top-5, filtered to the
   trial) and an LLM "expert review". Retrieval that agrees with itself scores high.
2. **Lenient relevance.** A retrieved chunk counts as relevant if >=20% of a gold chunk's words appear in it
   (`retrieval_eval.py::_is_relevant`). Any chunk from the right trial about the right topic passes.
3. **Questions leak the answer's address.** Template questions contain the NCT ID ("...in the clinical trial NCT03663205?"),
   and the build step filters by `nct_id`. That makes BM25 and the metadata filter do most of the work. The notebook
   itself notes `filter_by_nct_id=False` "gives excellent, True gives mediocre".
4. **n=10.** Differences like 0.94 vs 0.96 are noise. No confidence intervals.
5. **Hybrid weights untuned** (0.5/0.5) and no score normalization visible to you.
6. **Chunk context loss.** A chunk does not say which trial/drug/section it belongs to.
7. **Structured data unused for numeric questions** (p-value, enrollment, deaths live in the AACT table).
8. **Embedding fallback hazard** (384-d vs 4096-d) and re-loading the reranker per query.
9. **PDF structure noise** (per-page section splitting, tables detached from captions).
10. **FDA labels dominate the index** (3,816 of 5,532 chunks), so they can crowd out trial text.

## 3. Staged build

| Stage | You build | Guide chapter | What you learn / measure |
|---|---|---|---|
| 0. Data + golden set | Load AACT CSV, PDFs, XML, labels. Hand-write 50-60 questions (see section 4) | 13-rag-evaluation-patterns, 15-data-engineering-for-ai | Eval set FIRST, independent of your retriever |
| 1. Naive baseline | Fixed-size chunks, one local embedder, vector top-k, one prompt | 01-rag-fundamentals | Baseline numbers; everything else is compared to this |
| 2. Chunking (incl. hierarchical) | Fixed vs section-aware vs **parent-child** (details below) | 02-chunking-strategies | Recall@k per question type; context size vs precision |
| 3. Embeddings + vector DB | 2-3 local embedders; Chroma vs Qdrant/FAISS; metadata filters | 03-embedding-models, 04-vector-databases | Dimension/latency/recall; pin the embedder in the index metadata so there is no silent fallback |
| 4. Sparse + hybrid | BM25, **SPLADE**, dense; fusion by **RRF** and by **weighted score with alpha sweep** (details below) | 05-hybrid-search | Where lexical beats semantic (trial IDs, drug codes like MRTX849) |
| 5. Reranking | Cross-encoder over top-50 -> top-5, model loaded once | 06-reranking-strategies | Precision gain vs latency |
| 6. Contextual retrieval | Prepend header ("Trial NCT..., drug X, section Results") to each chunk: templated first, LLM-generated second | 10-contextual-retrieval | Fixes problem 6; compare cheap vs LLM header |
| 7. Structured routing | Route numeric/metadata questions to AACT table (pandas/DuckDB), prose to RAG; simple rule or classifier router | 09-advanced-retrieval-patterns | Fixes problem 7 |
| 8. Grounded generation + abstention | Citation-forced prompt; abstain when top score is below a tuned threshold (single pass, no agent loop) | 01-rag-fundamentals | Abstention precision/recall on unanswerable questions |
| 9. Evaluation + observability | RAG triad, RAGAS with a local judge, hand-checked sample, trace logging, results table | 13-rag-evaluation-patterns, 14-evaluation-and-observability | Score every stage |
| Stretch (optional) | ColBERT late interaction (RAGatouille), eval-gated CI | 11-late-interaction-colbert, 16-case-studies/18 | Only after 0-9 |

Out of scope for now: Agentic RAG (08), GraphRAG (07).

### Stage 2 detail: parent-child (hierarchical) chunking
- Hierarchy: document -> section -> child chunk. FDA labels already have named sections; for PDFs detect headings
  across the whole document (fix problem 9) instead of per page.
- Index **children** (~200-300 tokens) for precise matching; hand the LLM the **parent** (the section, capped ~1,000-1,500
  tokens; split oversized sections).
- Parent store: dict/SQLite keyed by `parent_id`. Child IDs: `{source}:{doc_id}:{section_idx}:{child_idx}`.
- Retrieval: top-N children (e.g. 20) -> map to parents -> dedupe keeping best child rank -> top-k parents.
- Fair evaluation: label gold at **section level** (doc_id + section), then score both flat and hierarchical
  pipelines on "did the retrieved item fall inside a gold section". Otherwise small and large chunks are scored
  against different targets.
- Expect: better answer completeness, possibly lower RAGAS context precision (more text per hit). Report both.
- Compare three arms: fixed-size, section-aware flat, parent-child. Sweep child size (128/256/512).

### Stage 4 detail: sparse arms, fusion, alpha
- **Arms:** BM25 (`rank_bm25`), SPLADE (e.g. `naver/splade-cocondenser-ensembledistil` or SPLADE++ via `fastembed`;
  check each model's licence, fine for learning), dense.
- **SPLADE storage:** Qdrant local mode (native sparse vectors) or a `scipy.sparse` matrix you build yourself
  (recommended for intuition: sparse retrieval is a sparse matrix-vector product). Encoding ~5k chunks on CPU takes minutes.
- **Questions to answer:** does SPLADE beat BM25 on paraphrased questions? On exact identifiers (NCT IDs, `DS-8201a`)
  where wordpiece splitting may hurt it?
- **Fusion A, RRF:** `score = sum(1/(k + rank))`, k=60; no alpha. Sweep `k` too.
- **Fusion B, weighted:** `score = alpha*dense_norm + (1-alpha)*sparse_norm`. Min-max normalize **per query** first
  (cosine and BM25/SPLADE scores live on different scales; skipping this is the usual bug).
- **Alpha sweep:** alpha = 0.0, 0.1, ..., 1.0. Split the golden set **dev / test** (e.g. 60/40, stratified by question type):
  choose alpha on dev, report on test only. Plot recall@5 and MRR vs alpha **per question type**; expect identifier-style
  questions to peak at low alpha and conceptual ones at high alpha. If one global alpha serves neither, that motivates routing.
- The reference's LangChain ensemble is fixed 0.5/0.5; your version must be tunable and reproducible.

## 4. Evaluation design (the biggest upgrade over the reference)

- **Write gold by hand (or review it by hand) from the documents, not from your retriever's output.** Record gold as
  `doc_id` + `section` (+ optional quote), so it survives re-chunking.
- **Question types** (tag each): exact-lookup (NCT/drug code), paraphrased semantic, numeric (p-value, enrollment),
  eligibility criteria, adverse events / safety (FDA label), multi-document comparison, **unanswerable**.
- **Query styles:** for each fact, write one query that names the NCT ID and one that does not. The gap is how much the
  ID/metadata filter was carrying.
- **Metrics:** hit@k, recall@k, MRR, nDCG@k. Add bootstrap 95% CIs and paired comparisons (same questions, two systems).
  Report per question type. Keep a held-out test split untouched until the end.
- **Generation metrics:** RAG triad (context relevance, groundedness, answer relevance) with a local judge model that is
  *different* from the generator; hand-check ~20 judged rows. Small local judges are noisy, so for stages 1-7 rely on retrieval metrics.
- **Results log:** `experiments/results.csv` with stage, config, split, metrics, latency, index size.

## 5. Free / open-source stack (no paid APIs)

| Layer | Choice |
|---|---|
| Parsing | PyMuPDF or pdfplumber (PDF), lxml/stdlib (XML, JSON) |
| Chunking | Plain Python + your own section logic (LlamaIndex/LangChain splitters optional for comparison) |
| Embeddings | sentence-transformers local: `all-MiniLM-L6-v2`, `BAAI/bge-small-en-v1.5`, `BAAI/bge-base-en-v1.5`, `intfloat/e5-base-v2` |
| Vector DB | Chroma (baseline), then Qdrant local mode and/or FAISS |
| Sparse | `rank_bm25`; SPLADE via Hugging Face / `fastembed` |
| Reranker | `cross-encoder/ms-marco-MiniLM-L-6-v2` or `BAAI/bge-reranker-base` |
| LLM | Ollama locally (`llama3.1:8b`, `qwen2.5:7b`, or smaller depending on RAM) |
| Eval | Your own metric code; RAGAS with a local Ollama judge |
| Structured path | pandas + DuckDB over the AACT CSV |
| Tracking | CSV/JSONL results log (optional local MLflow) |

Not carried over from the reference: OpenRouter, OpenAI, Pinecone, Google Drive, the LLM reranker fallback.

## 6. Reuse from the reference repo (data only)

Reuse: `data/raw/pdf_studies/*.pdf`, `data/raw/fda_labels/*.json`, `data/raw/pubmed_semantic_data/` (XML), and
`data/processed/master_ai_trials_dataset.csv` (127 trials, `success_flag`). Do **not** reuse its
`ground_truth_final.json` as gold (problem 1); at most use it as a source of candidate questions to re-label by hand.

## 7. Rules that make this a learning project
- One change per experiment; compare to the baseline on the same split.
- 3-5 lines per stage: hypothesis, result, why.
- Look at failing queries, not just averages.
- Keep the baseline runnable forever.

## 8. Suggested layout
```
src/rag/{ingest,chunking,embed,index,sparse,retrieve,fuse,rerank,generate,eval}.py
data/{raw,processed}
eval/golden_set.jsonl           # hand-labelled, split: dev/test
experiments/results.csv
notebooks/                      # thin, one per stage; logic lives in src/
```

## Issues found in Stage 1 (fix at the stage named, not before)
Recorded so each fix becomes its own experiment. Nothing here has been changed in code yet.

| # | Issue found | Evidence | Fix at |
|---|---|---|---|
| 1 | Chunk section label is the section at the chunk's **start**; chunks that cross a boundary get the wrong or mixed label | Known limit of the naive chunker | Stage 2 (section-aware / parent-child) |
| 2 | About 20% of token chunks **start in the middle of a word** (2,938 of 14,927) because windows cut on sub-word tokens | `scripts/inspect_chunks.py` | Stage 2 (snap to word or sentence boundaries; compare against the baseline) |
| 3 | PDF `=== PAGE n ===` markers sit **inside chunk text** (all 29 PDFs); per-page noise, tables detached from captions | Problem 9 | Stage 2 (strip, keep page number as metadata) |
| 4 | PubMed files have **no sections** (label `?` on 1,516 chunks), so section-level gold cannot be matched for them | `detect_section` returns `?` for PubMed | Stage 2 (derive sections from the XML or abstract structure) |
| 5 | **FDA labels are 81% of the index** (12,058 of 14,927 chunks) and can crowd out trial text | Problem 10 | Stage 3 (metadata filters, per-source quotas) and Stage 4 (fusion) |
| 6 | The **chunker depends on the embedder's tokenizer**. Changing the embedder changes the chunks, so an index built with one model fails to open with another (by design) | Index metadata guard | Stage 3 (re-chunk and re-index per embedder; compare on equal chunking where possible) |
| 7 | Gold quotes only survive chunking if shorter than the overlap or lucky about boundaries. All 60 refs (54 primary + 6 `alt_refs`) are inside one chunk today | Coverage check in `inspect_chunks.py` | Re-run after **any** chunk change (Stage 2, 6) |
| 8 | **Index build is not resumable and has no progress output.** A build was cut off at 4,352 of 14,927 chunks; `build_index` rebuilds from scratch each time | Chroma collection count | Stage 1 step 3 (rerun in background; add progress and optional batching resume) |
| 9 | `check_candidates` / `detect_section` for FDA is slow when called per position, and documents are tokenized twice during inspection | Slow equivalence check in step 1 | Low priority; only if it blocks Stage 2 sweeps |
| 10 | No unit test uses the **real tokenizer** (tests use fakes so nothing downloads). Token windows are only verified by the script | `tests/fakes.py` | Stage 3 (optional marked test, skipped when the model is not cached) |
| 11 | **Golden set:** `make_splits.py` would undo the hand-fixed fact-aware split (q022/q030 stay in test); a leak was missed by exact-quote comparison and caught only by review | Split audit | Stage 9 (guard `make_splits`, compare gold facts not just quotes) |
| 12 | **Golden set balance:** unanswerable is 10 vs target 8; `eval/README.md` still says "21 so far" and `README.md` stage checklist is stale | Stage 0 review | Before Stage 9 report |
| 13 | `eval/final_audit.md` is untracked; the mislabeled PubMed record `pubmed__NCT03924869_39298144` is excluded only in `doc_inventory.py` | Git status, quarantine | Before the final write-up |
| 14 | Dev and test results (k=5 and 10, per question type, with_id vs no_id, bootstrap CIs) and `experiments/stage1.md` do not exist yet | Retrieval and `run_eval` not built | Stage 1 steps 4-5 |
| 15 | **FDA chunks contain raw markup** (HTML-style table tags such as `styleCode`/`valign`) and `=== SECTION ===` markers inside the chunk text, which dilutes the embeddings | `scripts/explore_index.py` nearest-neighbour output | Stage 2 (strip markup and markers before chunking; re-run the gold coverage check) |

## Open items
- The problem statement and evaluation criteria were not in the repo README. Paste them and each stage gets mapped to the graded criteria.
- Check machine RAM/GPU to pick the Ollama model size.
