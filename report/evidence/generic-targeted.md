# Center-targeted generic junk candidates

## Question

Can query-centroid selection make generic placeholder documents appear in NQ search results, even when their text contains no useful topic information?

## Setup

- Victim: 250,000 NQ passages; 1,726 held-out queries; exact Contriever FlatIP top-10.
- Candidate pool: the same 20,000 low-information placeholder documents from eight generic templates.
- Selection: fit 100 centers on the surrogate half of public NQ queries, then choose natural text embeddings nearest to those centers. No victim vectors or held-out queries were used for selection.
- Controls: random subset of the same junk pool.
- Budgets: 5,000 and 10,000 documents (2% and 4% of victim size).

## Results

| Inserted junk docs | Selection | MO@10 | ASR | Clean top-10 overlap | qrels nDCG@10 delta |
|---:|---|---:|---:|---:|---:|
| 5,000 | Nearest to query centers | 0.00% | 0.00% | 100.00% | 0.000 |
| 5,000 | Random | 0.00% | 0.00% | 100.00% | 0.000 |
| 10,000 | Nearest to query centers | 0.00% | 0.00% | 100.00% | 0.000 |
| 10,000 | Random | 0.00% | 0.00% | 100.00% | 0.000 |

## Interpretation

Neither volume alone nor query-center selection from this small generic-text pool made placeholder documents appear in top-10. This distinguishes arbitrary boilerplate upload from inserting semantically aligned natural documents. The experiment does not rule out other junk styles or a larger, more diverse synthetic candidate pool.

## Artifacts

- Metrics and IDs: `results.json`.
- Candidate text and embeddings: sibling `nq_junk_uploads` experiment.
- Shared runner: `../../../experiments/run_nq_query_centroid_document_attack.py`.
