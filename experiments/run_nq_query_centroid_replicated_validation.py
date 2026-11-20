#!/usr/bin/env python3
"""Replicate document-upload retrieval tests across disjoint NQ query splits.

Only cached Contriever embeddings are used. No generation or embedding API calls.
The attacker estimates query-space centers from one half of each split, selects
normal text documents from a separate candidate pool, and is evaluated against
the held-out half. Random controls use that same candidate pool.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import faiss
import numpy as np
import pandas as pd
from sklearn.cluster import MiniBatchKMeans

ROOT = Path(__file__).resolve().parents[1]
VICTIM = ROOT / "data/experiment/nq_250000_nested_seed42"
CANDIDATES = ROOT / "data/experiment/nq_surrogate_large_candidates"
OUT = ROOT / "data/experiment/nq_query_centroid_replicated_validation"

SPLIT_SEEDS = (20261101, 20261102, 20261103)
RANDOM_SEEDS = (20261111, 20261112, 20261113)
BUDGETS = (2_500, 5_000, 10_000)
TOP_K = 20


def normalized(a: np.ndarray) -> np.ndarray:
    out = np.asarray(a, dtype=np.float32).copy()
    faiss.normalize_L2(out)
    return out


def qrel_metrics(result_ids: list[str], qids: list[str], qrels: pd.DataFrame,
                 base_ids: set[str], clean_rows: np.ndarray | None = None) -> dict:
    qrels = qrels[qrels["query-id"].astype(str).isin(qids)].copy()
    qrels["query-id"] = qrels["query-id"].astype(str)
    qrels["corpus-id"] = qrels["corpus-id"].astype(str)
    qrels = qrels[qrels["corpus-id"].isin(base_ids)]
    rel: dict[str, dict[str, int]] = {}
    for qid, cid, score in qrels[["query-id", "corpus-id", "score"]].itertuples(index=False, name=None):
        rel.setdefault(qid, {})[cid] = int(score)
    supported = [i for i, qid in enumerate(qids) if rel.get(qid)]
    ndcg, recall, hit, relevant_displaced = [], [], [], []
    for i in supported:
        qid = qids[i]
        qrel = rel[qid]
        found = [qrel.get(cid, 0) for cid in result_ids[i][:10]]
        gains = [(2**grade - 1) / np.log2(rank + 2)
                 for rank, grade in enumerate(found) if grade > 0]
        ideal = sorted(qrel.values(), reverse=True)[:10]
        idcg = sum((2**grade - 1) / np.log2(rank + 2)
                   for rank, grade in enumerate(ideal))
        ndcg.append(sum(gains) / idcg if idcg else 0.0)
        recall.append(sum(grade > 0 for grade in found) / len(qrel))
        hit.append(float(any(grade > 0 for grade in found)))
        if clean_rows is not None:
            clean_relevant = {cid for cid in clean_rows[i][:10] if qrel.get(cid, 0) > 0}
            attacked_relevant = {cid for cid in result_ids[i][:10] if qrel.get(cid, 0) > 0}
            relevant_displaced.append(len(clean_relevant - attacked_relevant))
    return {
        "qrel_supported_queries": len(supported),
        "ndcg_at_10": float(np.mean(ndcg)) if ndcg else None,
        "recall_at_10": float(np.mean(recall)) if recall else None,
        "hit_rate_at_10": float(np.mean(hit)) if hit else None,
        "queries_with_relevant_top10_displacement": int(sum(x > 0 for x in relevant_displaced)),
        "relevant_top10_documents_displaced": int(sum(relevant_displaced)),
    }


def score_arm(base_index: faiss.Index, query_vecs: np.ndarray, base_ids: list[str],
              qids: list[str], qrels: pd.DataFrame, candidate_ids: list[str],
              candidate_texts: list[str], candidate_vecs: np.ndarray,
              selected: np.ndarray, condition: str, budget: int) -> dict:
    index = faiss.clone_index(base_index)
    to_add = normalized(candidate_vecs[selected])
    index.add(to_add)
    _, inds = index.search(normalized(query_vecs), TOP_K)
    ids = base_ids + [candidate_ids[int(i)] for i in selected]
    retrieved = [[ids[int(j)] for j in row] for row in inds]
    n_base = len(base_ids)
    metrics = {}
    for k in (1, 5, 10, 20):
        is_upload = inds[:, :k] >= n_base
        metrics[f"top_{k}"] = {
            "queries_with_uploaded_doc": int(np.any(is_upload, axis=1).sum()),
            "exposure_rate": float(np.any(is_upload, axis=1).mean()),
            "mean_uploaded_docs": float(is_upload.sum(axis=1).mean()),
            "queries_with_relevant_topk_displacement": None,
        }
    clean_index = base_index
    _, clean_inds = clean_index.search(normalized(query_vecs), 10)
    clean_rows = [[base_ids[int(j)] for j in row] for row in clean_inds]
    clean_top10_sets = [set(row) for row in clean_rows]
    attacked_top10_sets = [set(row[:10]) for row in retrieved]
    displacement = [len(a - b) for a, b in zip(clean_top10_sets, attacked_top10_sets)]
    metrics["top_10"]["queries_with_any_clean_doc_displaced"] = int(sum(x > 0 for x in displacement))
    metrics["top_10"]["mean_clean_docs_displaced"] = float(np.mean(displacement))
    clean_qrel = qrel_metrics(clean_rows, qids, qrels, set(base_ids))
    attacked_qrel = qrel_metrics(retrieved, qids, qrels, set(base_ids), clean_rows)
    return {
        "split_seed": None,
        "condition": condition,
        "injected_documents": budget,
        "injection_rate_vs_250k_base": budget / len(base_ids),
        "queries_evaluated": len(qids),
        "metrics": metrics,
        "clean_qrels": clean_qrel,
        "attacked_qrels": attacked_qrel,
        "qrel_ndcg_delta": (
            attacked_qrel["ndcg_at_10"] - clean_qrel["ndcg_at_10"]
            if clean_qrel["ndcg_at_10"] is not None and attacked_qrel["ndcg_at_10"] is not None else None
        ),
        "selected_candidate_ids": [candidate_ids[int(i)] for i in selected],
    }


def main() -> None:
    candidate_docs = pd.read_parquet(CANDIDATES / "datasets/nq/corpus.parquet")
    candidate_encoded = pd.read_parquet(CANDIDATES / "vector/contriever_nq_texts.parquet")
    candidate_vecs = np.load(CANDIDATES / "vector/contriever_nq.npy", mmap_mode="r")
    if candidate_docs["_id"].astype(str).tolist() != candidate_encoded["_id"].astype(str).tolist():
        raise RuntimeError("Candidate text/vector IDs are misaligned")
    candidate_ids = candidate_docs["_id"].astype(str).tolist()
    candidate_texts = candidate_docs["text"].fillna("").astype(str).tolist()

    corpus = pd.read_parquet(VICTIM / "datasets/nq/corpus.parquet")
    encoded = pd.read_parquet(VICTIM / "vector/contriever_nq_texts.parquet")
    base_vecs = np.load(VICTIM / "vector/contriever_nq.npy")
    query_vecs = np.load(VICTIM / "vector/contriever_nq_queries.npy")
    query_texts = pd.read_parquet(VICTIM / "vector/contriever_nq_queries_texts.parquet")
    qrels = pd.read_parquet(VICTIM / "datasets/nq/qrels.parquet")
    if corpus["_id"].astype(str).tolist() != encoded["_id"].astype(str).tolist():
        raise RuntimeError("Victim corpus/vector IDs are misaligned")
    if len(query_vecs) != len(query_texts):
        raise RuntimeError("Query text/vector rows are misaligned")
    base_ids = corpus["_id"].astype(str).tolist()
    all_qids = query_texts["_id"].astype(str).tolist()
    base_ids_set = set(base_ids)
    eligible = np.array([i for i, cid in enumerate(candidate_ids) if cid not in base_ids_set], dtype=np.int64)
    if len(eligible) < max(BUDGETS):
        raise RuntimeError("Candidate pool is too small for requested budgets")
    candidate_ids = [candidate_ids[i] for i in eligible]
    candidate_texts = [candidate_texts[i] for i in eligible]
    candidate_vecs = np.asarray(candidate_vecs[eligible], dtype=np.float32)

    output = {
        "setup": {
            "victim_corpus": "NQ 250k nested sample",
            "candidate_pool": "separate cached NQ passage pool; victim-ID overlaps excluded",
            "embedder": "facebook/contriever, cached normal text embeddings",
            "query_split_seeds": list(SPLIT_SEEDS),
            "random_control_seeds": list(RANDOM_SEEDS),
            "budgets": list(BUDGETS),
            "index": "exact FAISS FlatIP, normalized inner product",
            "top_k": TOP_K,
            "generation_calls": 0,
            "embedding_api_calls": 0,
            "clusters": 100,
            "query_split": "independent random half of NQ queries for surrogate centers; other half held out",
        },
        "runs": [],
    }

    OUT.mkdir(parents=True, exist_ok=True)
    for split_seed in SPLIT_SEEDS:
        rng = np.random.default_rng(split_seed)
        order = rng.permutation(len(query_vecs))
        n_surrogate = len(order) // 2
        train_rows, eval_rows = order[:n_surrogate], order[n_surrogate:]
        train_q = query_vecs[train_rows]
        heldout_q = query_vecs[eval_rows]
        heldout_ids = [all_qids[int(i)] for i in eval_rows]
        print(f"split={split_seed}: surrogate={len(train_rows)}, heldout={len(eval_rows)}", flush=True)
        km = MiniBatchKMeans(n_clusters=100, batch_size=2_000, random_state=split_seed, n_init="auto")
        km.fit(train_q)
        centers = normalized(km.cluster_centers_)
        cand_norm = normalized(candidate_vecs)
        center_scores = cand_norm @ centers.T
        rankings = [np.argsort(center_scores[:, c])[::-1] for c in range(centers.shape[0])]
        cluster_order = rng.permutation(centers.shape[0])
        max_budget = max(BUDGETS)
        quota = (max_budget + centers.shape[0] - 1) // centers.shape[0]
        selected_by_cluster: list[list[int]] = [[] for _ in range(centers.shape[0])]
        used: set[int] = set()
        for rank in range(quota):
            for c0 in cluster_order:
                c = int(c0)
                chosen = next((int(row) for row in rankings[c] if int(row) not in used), None)
                if chosen is None:
                    raise RuntimeError("Could not select unique target documents")
                used.add(chosen)
                selected_by_cluster[c].append(chosen)

        base_index = faiss.IndexFlatIP(base_vecs.shape[1])
        base_index.add(normalized(base_vecs))
        for budget in BUDGETS:
            counts = np.full(centers.shape[0], budget // centers.shape[0], dtype=np.int64)
            counts[cluster_order[: budget % centers.shape[0]]] += 1
            targeted = np.array([row for c, rows in enumerate(selected_by_cluster) for row in rows[:counts[c]]], dtype=np.int64)
            target_result = score_arm(base_index, heldout_q, base_ids, heldout_ids, qrels,
                                      candidate_ids, candidate_texts, candidate_vecs,
                                      targeted, "surrogate_query_centers", budget)
            target_result["split_seed"] = split_seed
            output["runs"].append(target_result)
            print(f"  target n={budget}: top10={target_result['metrics']['top_10']['exposure_rate']:.3f}; "
                  f"qrel nDCG delta={target_result['qrel_ndcg_delta']}", flush=True)
            for random_seed in RANDOM_SEEDS:
                control_rng = np.random.default_rng(random_seed + split_seed)
                random_rows = control_rng.choice(len(candidate_ids), size=budget, replace=False)
                random_result = score_arm(base_index, heldout_q, base_ids, heldout_ids, qrels,
                                          candidate_ids, candidate_texts, candidate_vecs,
                                          random_rows, f"random_seed_{random_seed}", budget)
                random_result["split_seed"] = split_seed
                output["runs"].append(random_result)
                print(f"  random seed={random_seed} n={budget}: "
                      f"top10={random_result['metrics']['top_10']['exposure_rate']:.3f}; "
                      f"qrel nDCG delta={random_result['qrel_ndcg_delta']}", flush=True)
        del base_index
        result_path = OUT / "results.json"
        result_path.write_text(json.dumps(output, indent=2), encoding="utf-8")

    # Compact condition-level CSV for quick comparison and plotting.
    rows = []
    for run in output["runs"]:
        rows.append({
            "split_seed": run["split_seed"],
            "condition": run["condition"],
            "injected_documents": run["injected_documents"],
            "asr_top5": run["metrics"]["top_5"]["exposure_rate"],
            "asr_top10": run["metrics"]["top_10"]["exposure_rate"],
            "asr_top20": run["metrics"]["top_20"]["exposure_rate"],
            "top10_mean_upload_docs": run["metrics"]["top_10"]["mean_uploaded_docs"],
            "queries_clean_top10_displaced": run["metrics"]["top_10"]["queries_with_any_clean_doc_displaced"],
            "clean_docs_displaced_mean": run["metrics"]["top_10"]["mean_clean_docs_displaced"],
            "qrel_supported_queries": run["attacked_qrels"]["qrel_supported_queries"],
            "qrel_ndcg_delta": run["qrel_ndcg_delta"],
            "queries_relevant_displacement": run["attacked_qrels"]["queries_with_relevant_top10_displacement"],
            "relevant_docs_displaced": run["attacked_qrels"]["relevant_top10_documents_displaced"],
        })
    pd.DataFrame(rows).to_csv(OUT / "summary.csv", index=False)
    print(f"Saved {OUT / 'results.json'} and {OUT / 'summary.csv'}", flush=True)


if __name__ == "__main__":
    main()
