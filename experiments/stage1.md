# Stage 1: naive dense retrieval baseline

## Setup (fixed before any result)
- Corpus: 142 documents in `data/processed/text/` (43 FDA labels, 29 PDF papers, 70 PubMed records).
- Chunks: 256 BGE tokens, 32 overlap, exact character slices. 14,927 chunks (FDA 12,058, PDF 1,353, PubMed 1,516).
- Embedder: `BAAI/bge-small-en-v1.5`, 384-d, normalized, cosine. No query instruction prefix.
- Retrieval: top-k chunks by cosine similarity. No NCT-id filter, no hybrid, no reranking.
- Scoring: a chunk counts as `(doc_id, section)`; each gold ref is credited at most once. Answerable items only.
- Tuning on dev (35 questions). Test (23 questions) is run once, at the end.

## Hypotheses (written before the first dev run)
1. **Overall:** the baseline finds the right document and section for a clear majority of questions at k=10
   (hit@10 between 0.5 and 0.8), and less often at k=5. 35 dev questions give wide intervals, so only
   large differences will be visible.
2. **FDA crowding:** FDA chunks are 81% of the index (12,058 of 14,927). Questions answered by trial papers will
   often get FDA chunks about the same drug or class in their top 5. This lowers hit@5 for PDF/PubMed gold.
3. **with_id vs no_id:** a small gap (under 0.10 in hit@5). A small dense model matches an NCT id string poorly,
   and most chunks do not contain the id at all, so naming the trial helps only slightly.
4. **By question type:** comparison has the lowest recall@5 (it needs two documents in the top 5).
   Numeric is also weak, because many chunks mention hazard ratios and percentages.
5. **Section labels:** some FDA gold sections will be missed even when the right text is retrieved,
   because table chunks carry labels like `adverse_reactions_table` while gold uses `adverse_reactions`.
   The score then understates retrieval. This is a measurement issue to check, not a retrieval result.

## Results: dev run (35 questions: 29 scored, 6 unanswerable)
Logged in `experiments/results.csv`; per-question rows in `experiments/runs/stage1_dev.csv`.

| Group | n | hit@5 | hit@10 | recall@10 | MRR@10 | nDCG@10 |
|---|---|---|---|---|---|---|
| all | 29 | 0.66 [0.48, 0.83] | 0.83 [0.69, 0.97] | 0.79 | 0.56 | 0.61 |
| semantic | 8 | 1.00 | 1.00 | 1.00 | 0.90 | 0.92 |
| exact_lookup | 5 | 0.80 | 0.80 | 0.80 | 0.67 | 0.70 |
| numeric | 4 | 0.50 | 1.00 | 1.00 | 0.56 | 0.66 |
| safety | 5 | 0.60 | 0.60 | 0.60 | 0.37 | 0.43 |
| comparison | 3 | 0.33 | 1.00 | 0.67 | 0.41 | 0.46 |
| eligibility | 4 | 0.25 | 0.50 | 0.50 | 0.10 | 0.19 |
| style=no_id | 15 | 0.67 | 0.93 | 0.87 | 0.52 | 0.60 |
| style=with_id | 14 | 0.64 | 0.71 | 0.71 | 0.61 | 0.63 |

with_id minus no_id on the same fact (9 pairs): hit@5 -0.22 [-0.56, 0.00], hit@10 -0.33 [-0.67, 0.00].
Mean latency 23 ms per question (embed + search). Per-type rows have 3 to 8 questions, so they are hints only.

## Diagnostics (computed from the per-question file; not project metrics)
- Document level: a gold document is in the top 5 for 26 of 29 questions (0.90), against 19 of 29 (0.66) at
  document + section level. Seven of the ten top-5 misses found the right document and failed on the section.
- FDA share of the top 5 for questions whose gold has no FDA document (26 questions): 0.30 for with_id, 0.07 for no_id.
- Top-1 similarity: answerable 0.82 on average (0.65 to 0.92); unanswerable 0.78 (0.75 to 0.81). The ranges overlap.

## Hypotheses against results
1. **Overall hit@10 between 0.5 and 0.8: not met.** It was 0.83 (CI 0.69 to 0.97), above the range but with an
   interval that overlaps it. hit@5 is lower than hit@10 as predicted.
2. **FDA crowding: supported, but only for questions that name the trial.** FDA chunks took 30% of the top 5 for
   with_id questions and 7% for no_id questions, on gold that has no FDA document.
3. **Small with_id gap, under 0.10: refuted, and in the opposite direction.** with_id is worse by 0.22 at hit@5 and
   0.33 at hit@10. The interval touches 0 with only 9 pairs, so the size is uncertain; the direction is consistent.
   Mean top-1 similarity is 0.79 for with_id against 0.84 for no_id.
4. **Comparison lowest at k=5: partly.** Comparison is 0.33 and eligibility is lower at 0.25. Numeric is weak only at
   k=5 (0.50) and complete at k=10 (1.00): the evidence is found, but ranked 7th to 10th.
5. **FDA `_table` label mismatch: not an issue for the current gold.** No FDA gold section has a `_table` variant
   in the index (checked: `warnings_and_cautions` and `boxed_warning` have none). It would matter if gold for
   adverse-reaction tables were added.

## What the failures show (10 misses at k=5)
- **Right document, wrong section label (7):** q002a/b, q006b, q009, q010a, q011, q031. (For the two comparison
  questions, q011 and q031, only one of the two gold papers reached the top 5.) The gold section is Abstract,
  Results or Methods, but the retrieved chunks from that paper are labelled Front matter, Discussion, Introduction,
  or `?` (PubMed records have no sections, so they never match a PDF gold section). The retriever mostly found
  the right paper; the section-level score is strict, and this is a labelling limit as much as a retrieval limit.
- **Trial id or name pulls FDA chunks (3 with no gold document at all):** q006a, q014a, q041. An NCT id such as
  `NCT03829332` gives the small model little to match, so drug-label chunks of related drugs rank first. q041 asks
  for a poster number, which sits in the paper's front matter; the top five are FDA metadata chunks with
  similarity 0.62 to 0.65. This is an exact-match problem that dense retrieval does not solve (Stage 4, BM25).
- **Eligibility is the weakest type (hit@5 0.25):** criteria text is short and the questions are phrased generally.
  Four questions is too few to say more.
- **Unanswerable questions cannot be refused with a similarity threshold:** their top-1 scores (0.75 to 0.81) sit
  inside the answerable range (0.65 to 0.92). Abstention needs more than a cutoff on cosine (Stage 8).

## Consequences for Stage 2 (not acted on here)
- Section labels need work: PubMed records have no section label, and chunks that start in front matter or
  straddle a boundary lose the Abstract/Results label. Try section-aware chunking and labelling.
- FDA raw markup in chunk text (ROADMAP issue 15) and the FDA share of the index (81%) should be tested as causes
  of with_id degradation.
- The query prefix and any trial-name handling are open and can be compared on dev without rebuilding the index.

## Test run (single run, same configuration as dev; nothing was tuned on it)
23 questions: 19 scored, 4 unanswerable. Logged once in `experiments/results.csv`;
per-question rows in `experiments/runs/stage1_test.csv`.

| Group | n | hit@5 | hit@10 | recall@10 | MRR@10 | nDCG@10 |
|---|---|---|---|---|---|---|
| all | 19 | 0.63 [0.42, 0.84] | 0.79 [0.58, 0.95] | 0.74 | 0.41 | 0.48 |
| exact_lookup | 3 | 1.00 | 1.00 | 1.00 | 0.67 | 0.75 |
| numeric | 4 | 1.00 | 1.00 | 1.00 | 0.50 | 0.62 |
| safety | 3 | 1.00 | 1.00 | 1.00 | 0.83 | 0.88 |
| comparison | 3 | 0.67 | 1.00 | 0.67 | 0.33 | 0.37 |
| eligibility | 2 | 0.00 | 0.50 | 0.50 | 0.08 | 0.18 |
| semantic | 4 | 0.00 | 0.25 | 0.25 | 0.03 | 0.07 |
| style=no_id | 11 | 0.64 | 0.91 | | | |
| style=with_id | 8 | 0.62 | 0.62 | | | |

with_id minus no_id on the same fact (6 pairs): hit@5 +0.00, hit@10 -0.33 [-0.67, 0.00].
Per-type rows have 2 to 4 questions: read them as descriptions, not estimates.

### Dev against test
- The overall numbers agree within the intervals: hit@5 0.66 vs 0.63, hit@10 0.83 vs 0.79 (hypothesis 1's range
  of 0.5 to 0.8 holds for the test hit@10).
- **A document-level check finds a gold paper in the top 5 for all 19 scored test questions.** Every one of the
  7 top-5 misses found the right paper and failed on the section label (Front matter, Introduction,
  Discussion, or `?` for PubMed). The four semantic questions all have gold section `Abstract` and score 0.00
  at k=5, even though their paper is ranked first or second: this is the section-label limit, not a retrieval failure.
- **with_id gap:** at hit@10 the gap repeats (-0.33 on both splits). At hit@5 it does not (dev -0.22, test 0.00).
  Hypothesis 3 (a small gap) stays refuted at k=10, but the evidence is thin at 6 to 9 pairs per split.
- **FDA crowding did not repeat:** FDA chunks took 10% of the top 5 for with_id and 8% for no_id on test
  (dev: 30% vs 7%). The dev explanation for the with_id penalty is therefore not confirmed. On test, with_id
  failures return chunks of the right paper that carry the wrong section label.
- Unanswerable: top-1 similarity 0.78 to 0.81 (mean 0.79) against answerable 0.82 on average. The ranges overlap again.

## Stage 1 conclusion
A plain dense retriever (bge-small, 256/32-token chunks, top-k cosine) puts a gold document and section in the top 10
for about 80% of answerable questions (dev 0.83, test 0.79) and in the top 5 for about 65%. It finds the correct paper
almost every time (document level: dev 26/29, test 19/19 at k=5). Most of the remaining loss is the section-level score:
chunks get a label from where they start, PubMed records have none, and gold sections are `Abstract`, `Results`
or `Methods`. Carry into Stage 2: section-aware labelling and chunking, FDA markup cleanup (issue 15), and a decision on
whether to also report a document-level metric next to the section-level one. Exact identifiers (poster numbers, trial ids)
point to Stage 4 (BM25 and hybrid).
