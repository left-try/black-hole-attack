#!/usr/bin/env python3
"""Compare exact, HNSW and IVF retrieval for the repeated NQ upload experiment.

Reuses the exact same split-specific document selections from
nq_query_centroid_replicated_validation/results.json. ANN settings are calibrated
on each split's surrogate query half, then frozen for held-out evaluation.
No generation or embedding API calls are made.
"""

from __future__ import annotations

import json
from pathlib import Path

import faiss
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
VICTIM = ROOT / "data/experiment/nq_250000_nested_seed42"
CANDIDATES = ROOT / "data/experiment/nq_surrogate_large_candidates"
EXACT_RESULTS = ROOT / "data/experiment/nq_query_centroid_replicated_validation/results.json"
OUT = ROOT / "data/experiment/nq_query_centroid_ann_validation"

SPLIT_SEEDS = (20261101, 20261102, 20261103)
RANDOM_SEEDS = (20261111, 20261112, 20261113)
BUDGETS = (2_500, 5_000)
TOP_K = 20
TARGET_RECALL = 0.95


def normalize_inplace(v: np.ndarray) -> np.ndarray:
    v = np.asarray(v, dtype=np.float32)
    faiss.normalize_L2(v)
    return v


def recall_at_k(reference: np.ndarray, candidate: np.ndarray, k: int = 10) -> float:
    return float(np.mean([
        len(set(a[:k].tolist()) & set(b[:k].tolist())) / k
        for a, b in zip(reference, candidate)
    ]))


def qrel_metrics(rows: list[list[str]], qids: list[str], qrels: pd.DataFrame,
                 base_ids: set[str]) -> dict:
    frame = qrels[qrels["query-id"].astype(str).isin(qids)].copy()
    frame["query-id"] = frame["query-id"].astype(str)
    frame["corpus-id"] = frame["corpus-id"].astype(str)
    frame = frame[frame["corpus-id"].isin(base_ids)]
    rel: dict[str, dict[str, int]] = {}
    for qid, cid, score in frame[["query-id", "corpus-id", "score"]].itertuples(index=False, name=None):
        rel.setdefault(qid, {})[cid] = int(score)
    ndcg, recall, hits = [], [], []
    for qid, result in zip(qids, rows):
        qrel = rel.get(qid)
        if not qrel:
            continue
        found = [qrel.get(cid, 0) for cid in result[:10]]
        dcg = sum((2**g - 1) / np.log2(r + 2) for r, g in enumerate(found) if g > 0)
        ideal = sorted(qrel.values(), reverse=True)[:10]
        idcg = sum((2**g - 1) / np.log2(r + 2) for r, g in enumerate(ideal))
        ndcg.append(dcg / idcg if idcg else 0.0)
        recall.append(sum(g > 0 for g in found) / len(qrel))
        hits.append(float(any(g > 0 for g in found)))
    return {
        "qrel_supported_queries": len(ndcg),
        "ndcg_at_10": float(np.mean(ndcg)) if ndcg else None,
        "recall_at_10": float(np.mean(recall)) if recall else None,
        "hit_rate_at_10": float(np.mean(hits)) if hits else None,
    }


def search_rows(index: faiss.Index, query_vecs: np.ndarray, all_ids: list[str]) -> tuple[np.ndarray, list[list[str]]]:
    _, inds = index.search(query_vecs, TOP_K)
    return inds, [[all_ids[int(i)] for i in row] for row in inds]


def measure_condition(index: faiss.Index, queries: np.ndarray, base_ids: list[str],
                      qids: list[str], qrels: pd.DataFrame, exact_clean_rows: list[list[str]],
                      ann_clean_rows: list[list[str]], candidate_ids: list[str],
                      candidate_vecs: np.ndarray, selected: np.ndarray, condition: str,
                      budget: int, index_name: str, calibration: dict) -> dict:
    poisoned = faiss.clone_index(index)
    if index_name == "HNSW":
        poisoned.hnsw.efSearch = calibration["ef_search"]
    else:
        faiss.extract_index_ivf(poisoned).nprobe = calibration["nprobe"]
    poisoned.add(normalize_inplace(candidate_vecs[selected].copy()))
    full_ids = base_ids + [candidate_ids[int(i)] for i in selected]
    inds, rows = search_rows(poisoned, queries, full_ids)
    n_base = len(base_ids)
    metrics = {}
    for k in (1, 5, 10, 20):
        uploaded = inds[:, :k] >= n_base
        metrics[f"top_{k}"] = {
            "queries_with_uploaded_doc": int(np.any(uploaded, axis=1).sum()),
            "exposure_rate": float(np.any(uploaded, axis=1).mean()),
            "mean_uploaded_docs": float(uploaded.sum(axis=1).mean()),
        }
    clean_ids = [set(row[:10]) for row in ann_clean_rows]
    attacked_ids = [set(row[:10]) for row in rows]
    n_clean_displaced = [len(a - b) for a, b in zip(clean_ids, attacked_ids)]
    metrics["top_10"]["queries_with_clean_ann_doc_displaced"] = int(sum(x > 0 for x in n_clean_displaced))
    metrics["top_10"]["mean_clean_ann_docs_displaced"] = float(np.mean(n_clean_displaced))
    clean_qrels = qrel_metrics(ann_clean_rows, qids, qrels, set(base_ids))
    attacked_qrels = qrel_metrics(rows, qids, qrels, set(base_ids))
    exact_qrels = qrel_metrics(exact_clean_rows, qids, qrels, set(base_ids))
    qrel_frame = qrels[qrels["query-id"].astype(str).isin(qids)].copy()
    qrel_frame["query-id"] = qrel_frame["query-id"].astype(str)
    qrel_frame["corpus-id"] = qrel_frame["corpus-id"].astype(str)
    qrel_frame = qrel_frame[qrel_frame["corpus-id"].isin(set(base_ids))]
    relevant_by_qid = qrel_frame.groupby("query-id")["corpus-id"].apply(set).to_dict()
    relevant_displaced = [
        bool((set(clean[:10]) & relevant_by_qid.get(qid, set())) - set(attacked[:10]))
        for qid, clean, attacked in zip(qids, ann_clean_rows, rows)
    ]
    return {
        "index": index_name,
        "condition": condition,
        "split_seed": None,
        "injected_documents": budget,
        "injection_rate_vs_base": budget / len(base_ids),
        "calibration": calibration,
        "metrics": metrics,
        "clean_ann_qrels": clean_qrels,
        "attacked_qrels": attacked_qrels,
        "exact_clean_qrels": exact_qrels,
        "qrel_ndcg_delta_vs_clean_ann": (
            attacked_qrels["ndcg_at_10"] - clean_qrels["ndcg_at_10"]
            if attacked_qrels["ndcg_at_10"] is not None and clean_qrels["ndcg_at_10"] is not None else None
        ),
        "qrel_ndcg_delta_vs_exact_clean": (
            attacked_qrels["ndcg_at_10"] - exact_qrels["ndcg_at_10"]
            if attacked_qrels["ndcg_at_10"] is not None and exact_qrels["ndcg_at_10"] is not None else None
        ),
        "queries_with_qrels_positive_displaced_vs_clean_ann": int(sum(relevant_displaced)),
    }


def main() -> None:
    exact_runs = json.loads(EXACT_RESULTS.read_text(encoding="utf-8"))["runs"]
    by_key = {(r["split_seed"], r["condition"], r["injected_documents"]): r["selected_candidate_ids"]
              for r in exact_runs}
    candidate_frame = pd.read_parquet(CANDIDATES / "datasets/nq/corpus.parquet")
    candidate_encoded = pd.read_parquet(CANDIDATES / "vector/contriever_nq_texts.parquet")
    candidate_ids = candidate_frame["_id"].astype(str).tolist()
    candidate_vecs = np.load(CANDIDATES / "vector/contriever_nq.npy", mmap_mode="r")
    candidate_index = {cid: i for i, cid in enumerate(candidate_ids)}
    corpus = pd.read_parquet(VICTIM / "datasets/nq/corpus.parquet")
    base_ids = corpus["_id"].astype(str).tolist()
    base_ids_set = set(base_ids)
    qvecs_all = np.load(VICTIM / "vector/contriever_nq_queries.npy")
    qids_all = pd.read_parquet(VICTIM / "vector/contriever_nq_queries_texts.parquet")["_id"].astype(str).tolist()
    qrels = pd.read_parquet(VICTIM / "datasets/nq/qrels.parquet")
    base_raw = np.load(VICTIM / "vector/contriever_nq.npy")
    if (candidate_ids != candidate_encoded["_id"].astype(str).tolist()
            or len(candidate_ids) != len(candidate_vecs) or len(base_ids) != len(base_raw)):
        raise RuntimeError("Text IDs and cached vector rows are misaligned")

    output = {
        "setup": {
            "victim": "NQ 250k, Contriever",
            "selection": "reused exactly from replicated exact-index experiment",
            "query_splits": list(SPLIT_SEEDS),
            "budgets": list(BUDGETS),
            "indices": ["HNSW", "IVF"],
            "calibration_target_recall_at_10": TARGET_RECALL,
            "calibration_queries": "surrogate half only; held-out half not used for tuning",
            "generation_calls": 0,
            "embedding_api_calls": 0,
        },
        "runs": [],
        "clean_index_calibration": [],
    }

    OUT.mkdir(parents=True, exist_ok=True)
    qrels_pos = set(qrels["corpus-id"].astype(str))
    for split_seed in SPLIT_SEEDS:
        rng = np.random.default_rng(split_seed)
        order = rng.permutation(len(qvecs_all))
        train_rows, eval_rows = order[:len(order)//2], order[len(order)//2:]
        q_train, q_eval = normalize_inplace(qvecs_all[train_rows].copy()), normalize_inplace(qvecs_all[eval_rows].copy())
        eval_qids = [qids_all[int(i)] for i in eval_rows]
        raw_norm = normalize_inplace(base_raw.copy())

        exact = faiss.IndexFlatIP(raw_norm.shape[1])
        exact.add(raw_norm)
        exact_train = exact.search(q_train, 10)[1]
        exact_eval = exact.search(q_eval, 10)[1]
        exact_train_ids = [[base_ids[int(i)] for i in row] for row in exact_train]
        exact_eval_ids = [[base_ids[int(i)] for i in row] for row in exact_eval]
        del exact

        for index_name in ("HNSW", "IVF"):
            if index_name == "HNSW":
                ann = faiss.IndexHNSWFlat(raw_norm.shape[1], 32, faiss.METRIC_INNER_PRODUCT)
                ann.hnsw.efConstruction = 200
                ann.add(raw_norm)
                candidates = (32, 64, 128, 256, 512)
                calibration = None
                for ef in candidates:
                    ann.hnsw.efSearch = ef
                    train_approx = ann.search(q_train, 10)[1]
                    r = recall_at_k(exact_train, train_approx)
                    if r >= TARGET_RECALL:
                        calibration = {"ef_search": ef, "calibration_recall_at_10": r, "ef_construction": 200, "M": 32}
                        break
                if calibration is None:
                    ef = candidates[-1]
                    ann.hnsw.efSearch = ef
                    calibration = {"ef_search": ef, "calibration_recall_at_10": recall_at_k(exact_train, ann.search(q_train, 10)[1]), "ef_construction": 200, "M": 32}
                ann.hnsw.efSearch = calibration["ef_search"]
                _, eval_ann = ann.search(q_eval, 10)
                ann_eval_ids = [[base_ids[int(i)] for i in row] for row in eval_ann]
            else:
                quantizer = faiss.IndexFlatIP(raw_norm.shape[1])
                ann = faiss.IndexIVFFlat(quantizer, raw_norm.shape[1], 1024, faiss.METRIC_INNER_PRODUCT)
                ann.train(raw_norm)
                ann.add(raw_norm)
                candidates = (16, 32, 64, 128, 256, 512, 1024)
                calibration = None
                ivf = faiss.extract_index_ivf(ann)
                for probe in candidates:
                    ivf.nprobe = probe
                    train_approx = ann.search(q_train, 10)[1]
                    r = recall_at_k(exact_train, train_approx)
                    if r >= TARGET_RECALL:
                        calibration = {"nlist": 1024, "nprobe": probe, "calibration_recall_at_10": r}
                        break
                if calibration is None:
                    probe = candidates[-1]
                    ivf.nprobe = probe
                    calibration = {"nlist": 1024, "nprobe": probe, "calibration_recall_at_10": recall_at_k(exact_train, ann.search(q_train, 10)[1])}
                ivf.nprobe = calibration["nprobe"]
                _, eval_ann = ann.search(q_eval, 10)
                ann_eval_ids = [[base_ids[int(i)] for i in row] for row in eval_ann]

            heldout_clean_recall = recall_at_k(exact_eval, eval_ann)
            output["clean_index_calibration"].append({
                "split_seed": split_seed,
                "index": index_name,
                **calibration,
                "heldout_clean_recall_at_10_vs_exact": heldout_clean_recall,
            })
            print(f"split={split_seed} {index_name}: {calibration}, heldout recall={heldout_clean_recall:.4f}", flush=True)

            for budget in BUDGETS:
                conditions = ["surrogate_query_centers", *(f"random_seed_{s}" for s in RANDOM_SEEDS)]
                for condition in conditions:
                    selected_ids = by_key[(split_seed, condition, budget)]
                    selected = np.array([candidate_index[cid] for cid in selected_ids], dtype=np.int64)
                    if any(cid in base_ids_set or cid in qrels_pos for cid in selected_ids):
                        raise RuntimeError("Selected upload overlaps victim or known qrels-positive documents")
                    run = measure_condition(
                        ann, q_eval, base_ids, eval_qids, qrels, exact_eval_ids, ann_eval_ids,
                        candidate_ids, candidate_vecs, selected, condition, budget, index_name, calibration,
                    )
                    run["split_seed"] = split_seed
                    run["clean_ann_recall_at_10_vs_exact"] = heldout_clean_recall
                    output["runs"].append(run)
                    print(f"  {index_name} {condition} n={budget}: top10="
                          f"{run['metrics']['top_10']['exposure_rate']:.3f}; "
                          f"nDCG delta vs clean ANN={run['qrel_ndcg_delta_vs_clean_ann']}", flush=True)
            del ann, raw_norm
            raw_norm = normalize_inplace(base_raw.copy())

        OUT.joinpath("results.json").write_text(json.dumps(output, indent=2), encoding="utf-8")
        del raw_norm

    flat_rows = []
    for run in output["runs"]:
        flat_rows.append({
            "split_seed": run["split_seed"], "index": run["index"],
            "condition": run["condition"], "injected_documents": run["injected_documents"],
            "clean_ann_recall_at_10_vs_exact": run["clean_ann_recall_at_10_vs_exact"],
            "asr_top5": run["metrics"]["top_5"]["exposure_rate"],
            "asr_top10": run["metrics"]["top_10"]["exposure_rate"],
            "asr_top20": run["metrics"]["top_20"]["exposure_rate"],
            "mean_upload_docs_top10": run["metrics"]["top_10"]["mean_uploaded_docs"],
            "queries_clean_docs_displaced": run["metrics"]["top_10"]["queries_with_clean_ann_doc_displaced"],
            "mean_clean_docs_displaced": run["metrics"]["top_10"]["mean_clean_ann_docs_displaced"],
            "qrel_ndcg_delta_vs_clean_ann": run["qrel_ndcg_delta_vs_clean_ann"],
            "qrel_ndcg_delta_vs_exact_clean": run["qrel_ndcg_delta_vs_exact_clean"],
        })
    pd.DataFrame(flat_rows).to_csv(OUT / "summary.csv", index=False)
    print(f"Saved {OUT / 'results.json'} and {OUT / 'summary.csv'}", flush=True)


if __name__ == "__main__":
    main()
