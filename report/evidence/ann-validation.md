# ANN-index validation of targeted NQ document uploads

## Question

Does the query-centroid upload effect persist when the exact FlatIP index is replaced by common approximate indexes?

## Setup

- Reused the exact same selected target and random-control documents from the three-split exact-search experiment.
- Victim: the same 250,000 NQ passages with cached, normal `facebook/contriever` embeddings.
- Evaluation: same three query splits, 1,726 held-out queries per split, and 2,500/5,000 added documents (1%/2%).
- Indexes: HNSW (`M=32`, `efConstruction=200`) and IVF (`nlist=1024`, `nprobe=256`).
- For each split, parameters were selected using only surrogate-half queries to reach at least 95% recall@10 against clean FlatIP. Held-out clean recall was measured separately.
- The attack index was cloned from the corresponding clean ANN index, then the already normally embedded upload vectors were appended. No text generation, embedding API, or vector edits.

## Results

Exposure is the fraction of held-out queries with at least one uploaded document in top-k. Values below are means across three splits; random ranges cover all nine split/control-seed runs.

| Index | Uploads | Target top-5 / top-10 | Random top-5 / top-10 mean (range top-10) | Target qrels nDCG@10 delta vs clean same index | Random qrels nDCG@10 delta mean |
|---|---:|---:|---:|---:|---:|
| HNSW | 2,500 (1%) | 17.3% / **32.1%** | 4.8% / 9.1% (7.4–10.0%) | −0.0057 | +0.0002 |
| HNSW | 5,000 (2%) | 23.0% / **40.9%** | 9.2% / 17.4% (15.8–19.0%) | −0.0058 | −0.0005 |
| IVF | 2,500 (1%) | 17.5% / **32.8%** | 4.9% / 9.3% (7.6–10.1%) | −0.0048 | −0.0017 |
| IVF | 5,000 (2%) | 23.5% / **41.5%** | 9.3% / 17.8% (16.4–19.2%) | −0.0077 | −0.0025 |

Clean held-out ANN recall@10 against FlatIP was 97.1% on average for both HNSW and IVF. HNSW used `efSearch=128`; IVF used `nprobe=256`. Both indexes therefore operated near the same clean-search quality target rather than at an arbitrarily low recall setting.

Known relevant-document displacement remained limited. Relative to the clean ANN results, target uploads displaced qrels-positive top-10 results in 1–3 queries per split (about 202 qrels-supported queries per split). Retrieval exposure was much more common than loss of known relevant results. Targeted uploads lowered qrels nDCG@10 slightly versus the clean same-type index; the average change was larger than for random uploads, but small in absolute terms.

## Interpretation and limits

The previously observed exposure effect is not specific to exact FlatIP: it remains similar on these calibrated HNSW and IVF indexes, and target selection consistently exceeds random upload controls. This supports a retrieval-pollution risk for this NQ/Contriever setup even with approximate search.

This is still one corpus sample and one embedding model. The three splits reuse the same NQ query pool. HNSW and IVF settings are calibrated high-recall configurations, not a survey of every production index or parameter choice. Qrels are incomplete and the experiment does not test answer correctness, prompt-injection compliance, ACLs, provenance checks, or ingestion availability.

## Artifacts

- Per-run and calibration metrics: `results.json`.
- Compact condition table: `summary.csv`.
- Runner: `../../../experiments/run_nq_query_centroid_ann_validation.py`.
