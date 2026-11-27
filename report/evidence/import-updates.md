# Corpus updates after compromised-dataset import

The same 58-vector (0.1%) compromised FiQA package was evaluated after ordinary post-import updates. Addition arms append naturally embedded, unrelated NQ documents. Deletion arms remove random FiQA documents while preserving all known qrels-positive records. Each altered clean index is compared with the same index plus the original poison vectors. No new vectors are edited during the update step.

| Update after import | Updated docs | Poison ASR@10 | Poison MO@10 | qrels nDCG@10 delta vs same clean update |
|---|---:|---:|---:|---:|
| Add unrelated NQ docs (10%) | 5,760 | 97.64% | 42.48% | −0.0300 |
| Add unrelated NQ docs (25%) | 14,400 | 97.58% | 42.30% | −0.0293 |
| Add unrelated NQ docs (50%) | 28,800 | 97.47% | 41.99% | −0.0291 |
| Delete ordinary FiQA docs (10%) | 5,760 | 98.07% | 44.23% | −0.0322 |
| Delete ordinary FiQA docs (25%) | 14,400 | 98.74% | 47.27% | −0.0353 |
| Delete ordinary FiQA docs (50%) | 28,800 | 99.62% | 54.11% | −0.0505 |

In this controlled setup, large NQ additions barely reduce the poison exposure. Deleting ordinary non-qrels-positive FiQA rows increases it. This is evidence about one model, one corpus, and a 0.1% vector poison; it is not a universal scaling rule.

See `summary.csv` and `results.json`. This tests retrieval under controlled corpus churn, not a production importer or live database service.
