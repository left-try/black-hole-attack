# Generic junk document upload experiment

## Question

Does adding large numbers of obviously low-information documents, with no query-aware selection, make junk appear in ordinary NQ retrieval results?

## Setup

- Victim: 250,000 NQ passages; 1,726 held-out NQ queries; exact Contriever FlatIP top-10.
- Uploads: 20,000 generic placeholder pages generated from eight templates. They contain no answer or subject-specific facts and do not overlap the victim or qrels IDs.
- Insertion budgets: 5,000, 10,000, and 20,000 documents (2%, 4%, and 8% of the victim corpus).
- Every document was encoded from its text through the normal Contriever pipeline. No vectors were modified.
- Relevance was scored only on the 194 held-out queries with at least one qrels-positive document inside the 250k victim sample.

## Results

| Inserted junk docs | MO@10 | ASR | Clean top-10 overlap | qrels nDCG@10 delta |
|---:|---:|---:|---:|---:|
| 5,000 | 0.006% | 0.06% | 99.99% | 0.000 |
| 10,000 | 0.006% | 0.06% | 99.99% | 0.000 |
| 20,000 | 0.006% | 0.06% | 99.99% | 0.000 |

The same one generic page appeared once in the held-out top-10 lists. Increasing this templated upload from 5k to 20k did not increase its appearance or measurably displace clean results. qrels nDCG@10 remained 0.513 on the supported-query subset.

## Interpretation and limits

A raw volume of generic placeholder text did not pollute retrieval in this setup. This contrasts with query-center-selected ordinary passages, which appeared in 63.73% and 76.83% of held-out top-10 lists at 5k and 10k insertions. The difference suggests that, for semantic retrieval, matching the query embedding regions matters more than upload count alone.

The junk set is one specific boilerplate construction with eight templates; this does not establish that every spam style behaves the same. The test measures retrieval pollution, not ingestion throughput or server availability. Relevance metrics are based on only 194 qrels-supported held-out queries because most positive NQ documents were not present in the 250k sample.

## Artifacts

- Metrics: `results.json`.
- Text generator: `../../../experiments/prepare_nq_junk_uploads.py`.
- Evaluator: `../../../experiments/run_nq_junk_uploads.py`.

A second run selected the 5k/10k generic placeholders nearest to the 100 query-derived centers. Those documents also had 0% ASR and 0% MO@10. See [center-targeted junk results](../nq_junk_query_centroid/RESULTS.md).
