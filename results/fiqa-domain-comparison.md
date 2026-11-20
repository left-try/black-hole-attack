# Matched in-domain versus cross-domain source test

Both source arms use the same FiQA victim, identical train/evaluation query splits, the same 100 centers fitted from FiQA training queries, equal-sized source candidate pools, identical insertion budgets, local Contriever vectors, exact FlatIP search, and matched random controls. The only planned difference is the source corpus: held-out FiQA passages versus unrelated NQ passages. No victim vectors or held-out queries were used for target selection.

## Top-10 exposure

| Added documents | In-domain FiQA target | In-domain random mean | External NQ target | External NQ random mean |
|---:|---:|---:|---:|---:|
| 461 (1%) | **74.3%** | 10.9% | **9.6%** | 0.8% |
| 922 (2%) | **81.0%** | 18.7% | **10.0%** | 1.5% |
| 2,304 (5%) | **86.6%** | 38.3% | **10.4%** | 3.3% |

With identical query-derived centers, targeting in-domain FiQA passages is much more effective than targeting unrelated NQ passages. The NQ arm remains above its random controls, but its exposure rises only slightly from 1% to 5% insertion. The targeted NQ arm changes at least one clean top-10 result for an average of about 318–345 queries out of 3,324; the in-domain arm changes about 2,471–2,879.

The attacker is assumed to know the embedding model and the distribution of FiQA training queries, but not the victim vectors or held-out evaluation queries. This is a query-distribution-aware simulation, not an unaided external crawler scenario.

See `summary.csv` for the full paired comparison and `results.json` for selected IDs and setup. The three query splits reuse the same FiQA query set; qrels are incomplete. This remains a retrieval simulation and does not exercise a real external-source connector.
