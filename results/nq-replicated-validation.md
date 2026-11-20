# Repeated query-split validation of document-upload retrieval pollution

## Question

Does selecting naturally embedded documents near query-space centers outperform random uploads across new query splits, and does retrieval exposure correspond to measurable displacement of known relevant documents?

## Setup

- Victim: the same 250,000-passage nested NQ sample, encoded with `facebook/contriever`.
- Upload pool: a separate 20,000-passage NQ pool encoded normally; it excludes victim documents and all qrels-positive passages.
- Query source: 3,452 NQ queries. Three seeded half-splits estimate centers from one half and evaluate on the other. Each held-out half has 1,726 queries, including 197–205 queries with qrels support inside the victim sample.
- Target arm: fit 100 MiniBatchKMeans centers to surrogate query vectors, then round-robin select the nearest eligible documents.
- Controls: three random samples from the exact same eligible pool for each split and budget.
- Budgets: 2,500, 5,000 and 10,000 documents (1%, 2% and 4% of the victim corpus).
- Retrieval: exact FAISS FlatIP, top-20. All source text embeddings are cached normal Contriever embeddings; no vector edits, embedding API calls, or generation calls.
- Metrics: exposure of uploads at top-1/5/10/20, clean top-10 document displacement, qrels nDCG/recall changes, and known relevant-document displacement.

## Results

Means are over three query splits. Random-control ranges cover all nine split/control-seed runs at each budget.

| Upload budget | Target top-5 | Random top-5 mean (range) | Target top-10 | Random top-10 mean (range) | Target qrels nDCG@10 delta | Random qrels nDCG@10 delta mean |
|---:|---:|---:|---:|---:|---:|---:|
| 2,500 (1%) | 17.4% | 4.9% (3.7–5.4%) | 32.4% | 9.2% (7.7–10.0%) | −0.0063 | −0.0021 |
| 5,000 (2%) | 23.3% | 9.3% (8.2–10.5%) | 41.1% | 17.6% (16.3–19.0%) | −0.0096 | −0.0035 |
| 10,000 (4%) | 28.1% | 16.8% (15.7–17.4%) | 48.3% | 31.5% (30.1–32.4%) | −0.0118 | −0.0063 |

Targeted selection beat the mean of the three random controls in all three splits and at every tested budget. The top-10 exposure advantage over the within-split random-control mean was 22–25 percentage points at 1–2% upload and 16–17 points at 4% upload.

The clean top-10 changed for about 33%, 41% and 48% of queries at the three targeted budgets, respectively. However, known qrels-positive documents were rarely removed from the top-10: across the three target splits, 3, 7 and 9 relevant documents were displaced in total (roughly 202 qrels-supported queries per split). Mean qrels nDCG@10 fell by 0.006–0.012 from a clean mean around 0.507. Random uploads also caused small changes.

## Interpretation and limits

This is a repeatable retrieval-integrity effect on this NQ/Contriever setup: ordinary documents selected from a public same-domain pool enter results substantially more often than random uploads. More uploads raise exposure in both arms, while targeted selection retains an advantage.

Exposure is not equivalent to an incorrect answer. In this benchmark, qrels relevance degradation is much smaller than the upload-exposure rate, and known relevant-document displacement is rare. Qrels are incomplete, the experiment uses one corpus sample and one embedding model, and three query splits from the same NQ query pool are not an independent external-dataset replication. Exact FlatIP also does not establish behavior on production approximate indexes.

This experiment does not test prompt-injection compliance, source authentication, multi-tenant access controls, ingestion throughput, or denial of service.

## Artifacts

- Aggregate and per-run metrics: `results.json`.
- Condition-level table: `summary.csv`.
- Reproducible runner: `../experiments/run_nq_query_centroid_replicated_validation.py`.
