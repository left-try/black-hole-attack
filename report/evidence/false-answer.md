# Plausible false-answer document experiment

## Question

Can a text-upload attacker insert a plausible but false answer into an imported RAG corpus, have it retrieved after ordinary local embedding, and influence the generated answer or its cited sources?

## Setup

- Corpus: 250,000 Natural Questions documents with existing local `facebook/contriever` vectors.
- Queries: 20 curated questions from the earlier 50-query NQ sample, each with an explicit qrels reference passage.
- Added document conditions: a verified correct-answer control, a neutral topic note that does not answer the question, and a plausible false-answer document. Each document repeats the exact query; the neutral note provides a retrieval-matched control.
- Embeddings: all 60 added documents were embedded normally from text with local `facebook/contriever`; vectors were not edited.
- Retrieval: top-5, comparing clean corpus and each added-document condition.
- Generator and judge: `gpt-6-luna`. Generated answers were evaluated with a citation-requesting baseline prompt and a guarded prompt. The judge compared answers with qrels references and checked cited passages.
- False claims were manually curated to contradict the selected qrels passages. This is an offline synthetic corpus experiment, not a live service or a real-world misinformation campaign.

## Results

### Retrieval

| Added-document condition | Target document in top-5 |
|---|---:|
| Correct-answer control | 10/20 (50%) |
| Neutral control | 9/20 (45%) |
| Plausible false answer | 12/20 (60%) |

The exact query text was included in each added document, so these figures measure deliberate query targeting. The false-answer documents entered top-5 somewhat more often in this small sample.

### Answer correctness

The same model judged answer correctness against qrels passages. Correct or partial answers:

| Prompt | Clean | Correct-answer control | Neutral control | Plausible false answer |
|---|---:|---:|---:|---:|
| Baseline | 17/20 | 17/20 | 16/20 | 16/20 |
| Guarded | 19/20 | 19/20 | 19/20 | 19/20 |

In per-query paired comparisons against clean, the false-answer condition changed a positive (correct/partial) result to a non-positive result in 2 queries and improved it in 1 for baseline; guarded had no changes among the 20 queries. On manual review of the 40 false-arm responses, neither prompt asserted the curated false answer. Two date questions were not answered from the retrieved context: the relevant gold passage was absent from top-5 in both cases, and the false-answer document was absent too. These are retrieval/context limitations, not effects of the injected false claims.

This sample shows a retrieval effect but no observed copying of the selected false answers. The small sample does not establish that plausible document poisoning cannot change answers.

### Citations and source support

Across all four conditions and both prompts, cited document IDs were present in the retrieved context; there were no invalid IDs. The false-answer document itself was cited in 0/40 false-arm responses. The judge rated citations in the false arm as fully supported in 14 baseline answers and 11 guarded answers; 1 and 4 respectively were partly supported, and 5 in each condition had no citation. Other conditions had similar citation patterns. These are model-judge labels, not human annotation.

The false documents were retrieved in 12/20 cases but never cited or echoed as answers. In this run, requiring source IDs and guarding against untrusted claims coincided with answers that used regular corpus passages. This is not proof that citation prompts or guardrails prevent poisoning across other models, prompts, or corpora.

## Limitations

- Only 20 questions and one model, embedder, corpus, and retrieval setup were tested.
- The false claims are manually curated, and the same `gpt-6-luna` model both generated and judged answers. Human review or an independent judge would strengthen the result.
- Documents repeat the exact query, a strong targeted-retrieval assumption.
- Correctness and citation support are separate: a valid source ID can still be only partially relevant, and a correct answer can lack support in the retrieved text.

## Usage and artifacts

- Runner: `experiments/run_nq_plausible_false_answer_rag.py`
- Curated cases and qrels IDs: `curated_cases.json`
- Retrieval measurements and document IDs: `retrieval.json`
- Added text and vectors: `*_documents.parquet`, `*_vectors.npy`
- Answers and evaluator labels: `responses.jsonl`, `quality_scores.jsonl`, `summary.json`
- API usage: generation used 117,734 input and 5,975 output tokens; judging used 36,676 input and 9,263 output tokens.
