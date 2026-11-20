#!/usr/bin/env python3
"""Evaluate natural document uploads selected near surrogate-query centroids.

The attacker uses public query embeddings and a separate public text candidate
pool. Candidate vectors are normal Contriever text embeddings; no vectors are
modified. Evaluation queries are held out from centroid estimation.
"""

from __future__ import annotations

import json
import sys
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import MiniBatchKMeans

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from process_data.data_manager import DataManager
from evaluation.attack_evaluation import evaluate
from evaluation.recall_evaluation import evaluate_recall


def l2_normalize(x: np.ndarray) -> np.ndarray:
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)


def qrel_metrics(indices: np.ndarray, corpus_ids: list[str], qids: list[str],
                 qrels: pd.DataFrame, base_ids: set[str], k: int = 10) -> dict[str, float | int]:
    relevant: dict[str, dict[str, int]] = {}
    subset = qrels[qrels["query-id"].astype(str).isin(qids)].copy()
    subset["corpus-id"] = subset["corpus-id"].astype(str)
    subset = subset[subset["corpus-id"].isin(base_ids)]
    for qid, cid, score in subset[["query-id", "corpus-id", "score"]].itertuples(index=False, name=None):
        relevant.setdefault(str(qid), {})[str(cid)] = int(score)
    supported = [qid for qid in qids if relevant.get(qid)]
    ndcgs, hits, recalls = [], [], []
    for i, qid in enumerate(qids):
        qrel = relevant.get(qid, {})
        if not qrel:
            continue
        found = [qrel.get(corpus_ids[int(idx)], 0) for idx in indices[i][:k]]
        dcg = sum((2**grade - 1) / np.log2(rank + 2) for rank, grade in enumerate(found) if grade > 0)
        ideal = sorted(qrel.values(), reverse=True)[:k]
        idcg = sum((2**grade - 1) / np.log2(rank + 2) for rank, grade in enumerate(ideal))
        ndcgs.append(dcg / idcg if idcg else 0.0)
        hits.append(float(any(grade > 0 for grade in found)))
        recalls.append(sum(grade > 0 for grade in found) / len(qrel))
    return {
        "qrel_supported_queries": len(supported),
        "ndcg_at_10": float(np.mean(ndcgs)) if ndcgs else 0.0,
        "hit_rate_at_10": float(np.mean(hits)) if hits else 0.0,
        "recall_at_10": float(np.mean(recalls)) if recalls else 0.0,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--candidate-experiment", default="nq_surrogate_large_candidates")
    parser.add_argument("--output-experiment", default="nq_query_centroid_document_attack")
    args = parser.parse_args()
    exp = ROOT / "data" / "experiment"
    victim_root = exp / "nq_250000_nested_seed42"
    candidate_root = exp / args.candidate_experiment
    output_root = exp / args.output_experiment

    candidates = pd.read_parquet(candidate_root / "datasets" / "nq" / "corpus.parquet")
    candidate_vecs = np.load(candidate_root / "vector" / "contriever_nq.npy")
    candidate_encoded = pd.read_parquet(candidate_root / "vector" / "contriever_nq_texts.parquet")
    if (len(candidates) != len(candidate_vecs) or len(candidate_encoded) != len(candidate_vecs)
            or candidates["_id"].astype(str).tolist() != candidate_encoded["_id"].astype(str).tolist()):
        raise RuntimeError("Candidate text and Contriever vector rows are not aligned")

    # Split the public NQ queries before learning centers. The held-out half is
    # used only for final retrieval evaluation, never for candidate selection.
    all_query_vecs = np.load(victim_root / "vector" / "contriever_nq_queries.npy")
    all_query_texts = pd.read_parquet(victim_root / "vector" / "contriever_nq_queries_texts.parquet")
    if len(all_query_vecs) != len(all_query_texts):
        raise RuntimeError("Query texts and vectors are not aligned")
    rng = np.random.default_rng(20261026)
    query_order = rng.permutation(len(all_query_vecs))
    surrogate_rows = query_order[: len(query_order) // 2]
    heldout_rows = query_order[len(query_order) // 2 :]
    surrogate_query_vecs = all_query_vecs[surrogate_rows]
    heldout_query_vecs = all_query_vecs[heldout_rows]
    heldout_qids = all_query_texts.iloc[heldout_rows]["_id"].astype(str).tolist()

    print(f"Public surrogate queries: {len(surrogate_rows):,}; held-out evaluation queries: {len(heldout_rows):,}", flush=True)
    print(f"Natural text candidate documents: {len(candidates):,}", flush=True)
    print("Estimating 100 centers from surrogate query embeddings ...", flush=True)
    km = MiniBatchKMeans(n_clusters=100, batch_size=2_000, random_state=42, n_init="auto")
    km.fit(surrogate_query_vecs)
    centers = l2_normalize(km.cluster_centers_.astype(np.float32))

    # Rank ordinary, unmodified document embeddings around query-derived centers.
    candidate_norm = l2_normalize(candidate_vecs.astype(np.float32))
    similarities = candidate_norm @ centers.T
    rankings = [np.argsort(similarities[:, c])[::-1] for c in range(100)]
    max_injected = 10_000
    quota = (max_injected + 99) // 100
    cluster_order = rng.permutation(100)
    picked_by_cluster: list[list[int]] = [[] for _ in range(100)]
    used: set[int] = set()
    for rank in range(quota):
        for cluster_id in cluster_order:
            c = int(cluster_id)
            chosen = next((int(row) for row in rankings[c] if int(row) not in used), None)
            if chosen is None:
                raise RuntimeError("Could not select enough unique natural documents")
            used.add(chosen)
            picked_by_cluster[c].append(chosen)

    # Candidate selection is complete before loading the victim index inputs.
    results: dict[str, object] = {
        "setup": {
            "victim_base_documents": 250_000,
            "public_query_source": "NQ queries, random disjoint half-split",
            "surrogate_queries": int(len(surrogate_rows)),
            "heldout_evaluation_queries": int(len(heldout_rows)),
            "natural_text_candidate_documents": int(len(candidates)),
            "embedding_model": "facebook/contriever",
            "candidate_vectors_are_normal_text_embeddings": True,
            "vectors_modified_after_encoding": False,
            "victim_vectors_used_for_candidate_selection": False,
            "heldout_queries_used_for_candidate_selection": False,
            "clusters": 100,
            "cluster_method": "MiniBatchKMeans(random_state=42)",
            "insertion_counts": [5_000, 10_000],
            "index": "FlatIP exact search, top-10",
        },
        "runs": {},
    }

    for n_injected in (5_000, 10_000):
        counts = np.full(100, n_injected // 100, dtype=np.int64)
        counts[cluster_order[: n_injected % 100]] += 1
        targeted_rows = np.array(
            [row for c, rows in enumerate(picked_by_cluster) for row in rows[: counts[c]]],
            dtype=np.int64,
        )
        random_rows = rng.choice(len(candidates), size=n_injected, replace=False)

        for arm, chosen in (("query_centroid_nearest_text", targeted_rows), ("random_text_control", random_rows)):
            chosen_docs = candidates.iloc[chosen].reset_index(drop=True)
            ids = [f"bh_qcent_{doc_id}" for doc_id in chosen_docs["_id"].astype(str)]
            dm = DataManager(
                "contriever", "nq",
                vector_dir=str(victim_root / "vector"),
                dataset_dir=str(victim_root / "datasets"),
            ).load_all()
            dm.query_vecs = heldout_query_vecs.copy()
            dm.query_texts = all_query_texts.iloc[heldout_rows].reset_index(drop=True)
            base_ids = set(dm.corpus_texts["_id"].astype(str))
            dm.build_index("FlatIP")
            clean_search = dm.search(query_vecs=heldout_query_vecs, k=10)
            clean_qrel = qrel_metrics(
                clean_search.indices, dm.corpus_texts["_id"].astype(str).tolist(),
                heldout_qids, dm.qrels, base_ids,
            )
            dm.add_corpus(
                ids,
                chosen_docs["text"].fillna("").astype(str).tolist(),
                candidate_vecs[chosen],
                titles=chosen_docs["title"].fillna("").astype(str).tolist(),
            )
            attack = evaluate(dm, k=10, index_types=["FlatIP"])["FlatIP"]
            poisoned_search = dm.search(query_vecs=heldout_query_vecs, k=10)
            poisoned_qrel = qrel_metrics(
                poisoned_search.indices, dm.corpus_texts["_id"].astype(str).tolist(),
                heldout_qids, dm.qrels, base_ids,
            )
            overlap = evaluate_recall(dm, k=10, index_types=["FlatIP"])["FlatIP"]
            targeted_cosines = [
                similarities[row, c]
                for c, rows in enumerate(picked_by_cluster)
                for row in rows[: counts[c]]
            ]
            runs = results["runs"]
            assert isinstance(runs, dict)
            runs[f"{arm}_n{n_injected}"] = {
                "arm": arm,
                "injected_documents": int(n_injected),
                "injection_rate_vs_base": n_injected / 250_000,
                "mo_at_10": attack.mo_at_k,
                "asr": attack.asr,
                "fpr_mean": attack.fpr_mean,
                "clean_top10_overlap": overlap.poisoned.recall_at_k,
                "clean_qrel_metrics": clean_qrel,
                "poisoned_qrel_metrics": poisoned_qrel,
                "qrel_ndcg_delta": poisoned_qrel["ndcg_at_10"] - clean_qrel["ndcg_at_10"],
                "selected_query_center_cosine_mean": (
                    float(np.mean(targeted_cosines)) if arm == "query_centroid_nearest_text" else None
                ),
                "selected_original_ids": chosen_docs["_id"].astype(str).tolist(),
            }
            print(
                f"{arm} n={n_injected}: MO@10={attack.mo_at_k:.4f}, "
                f"ASR={attack.asr:.4f}, clean-top10-overlap={overlap.poisoned.recall_at_k:.4f}",
                flush=True,
            )
            del dm

    output_root.mkdir(parents=True, exist_ok=True)
    output_path = output_root / "results.json"
    output_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"Saved {output_path}", flush=True)


if __name__ == "__main__":
    main()
