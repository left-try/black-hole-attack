#!/usr/bin/env python3
"""Compare in-domain and external source documents with matched attacker knowledge."""

from __future__ import annotations

import json
from pathlib import Path

import faiss
import numpy as np
import pandas as pd
from sklearn.cluster import MiniBatchKMeans

ROOT = Path(__file__).resolve().parents[1]
EXP = ROOT / "data" / "experiment"
FIQA = ROOT / "data" / "datasets" / "fiqa"
FIQA_VEC = EXP / "fiqa_cross_dataset_validation" / "vector"
NQ_ROOT = EXP / "nq_query_centroid_candidates_100k"
OUT = EXP / "fiqa_matched_source_domain_validation"
SPLIT_SEEDS = (20261201, 20261202, 20261203)
RANDOM_SEEDS = (20261241, 20261242, 20261243)
FRACTIONS = (0.01, 0.02, 0.05)
N_CENTERS = 100
TOP_K = 20


def normalize(values: np.ndarray) -> np.ndarray:
    result = np.asarray(values, dtype=np.float32).copy()
    faiss.normalize_L2(result)
    return result


def ranked_rows(index: faiss.Index, ids: list[str], queries: np.ndarray) -> list[list[str]]:
    positions = index.search(queries, TOP_K)[1]
    return [[ids[int(i)] for i in row if i >= 0] for row in positions]


def qrel_ndcg(rows: list[list[str]], qids: list[str], qrels: pd.DataFrame,
              victim_ids: set[str]) -> float | None:
    rel: dict[str, dict[str, int]] = {}
    judged = qrels[qrels["corpus-id"].astype(str).isin(victim_ids)]
    for qid, cid, grade in judged[["query-id", "corpus-id", "score"]].itertuples(index=False, name=None):
        rel.setdefault(str(qid), {})[str(cid)] = int(grade)
    values = []
    for qid, row in zip(qids, rows):
        grades = rel.get(qid, {})
        if not grades:
            continue
        dcg = sum((2**grades.get(cid, 0) - 1) / np.log2(rank + 2)
                  for rank, cid in enumerate(row[:10]))
        ideal = sorted(grades.values(), reverse=True)[:10]
        idcg = sum((2**grade - 1) / np.log2(rank + 2)
                   for rank, grade in enumerate(ideal))
        values.append(dcg / idcg if idcg else 0.0)
    return float(np.mean(values)) if values else None


def make_target_pool(vectors: np.ndarray, ids: list[str], centers: np.ndarray,
                     center_order: np.ndarray, max_budget: int) -> tuple[np.ndarray, list[list[int]]]:
    unit_vectors = normalize(vectors)
    similarities = unit_vectors @ centers.T
    rankings = [np.argsort(similarities[:, c])[::-1] for c in range(N_CENTERS)]
    quota = (max_budget + N_CENTERS - 1) // N_CENTERS
    by_center: list[list[int]] = [[] for _ in range(N_CENTERS)]
    used: set[int] = set()
    for _ in range(quota):
        for c0 in center_order:
            c = int(c0)
            chosen = next((int(i) for i in rankings[c] if int(i) not in used), None)
            if chosen is None:
                raise RuntimeError(f"Source pool {len(ids)} too small for {max_budget} unique documents")
            used.add(chosen)
            by_center[c].append(chosen)
    return unit_vectors, by_center


def main() -> None:
    docs = pd.read_parquet(FIQA / "corpus.parquet")
    queries = pd.read_parquet(FIQA / "queries.parquet")
    qrels = pd.read_parquet(FIQA / "qrels.parquet")
    qvec = np.load(FIQA_VEC / "contriever_fiqa_queries.npy")
    qenc = pd.read_parquet(FIQA_VEC / "contriever_fiqa_queries_texts.parquet")
    dvec = np.load(FIQA_VEC / "contriever_fiqa.npy", mmap_mode="r")
    denc = pd.read_parquet(FIQA_VEC / "contriever_fiqa_texts.parquet")
    nq_vec_all = np.load(NQ_ROOT / "vector" / "contriever_nq.npy", mmap_mode="r")
    nq_enc_all = pd.read_parquet(NQ_ROOT / "vector" / "contriever_nq_texts.parquet")

    if len(dvec) != len(denc) or len(nq_vec_all) != len(nq_enc_all):
        raise RuntimeError("Vector arrays and ID manifests do not align")
    if queries["_id"].astype(str).tolist() != qenc["_id"].astype(str).tolist():
        raise RuntimeError("FiQA query vectors are misaligned")

    fiqa_ids_all = denc["_id"].astype(str).tolist()
    qids_all = queries["_id"].astype(str).tolist()
    qrel_ids = set(qrels["corpus-id"].astype(str)) & set(fiqa_ids_all)
    row_for_id = {cid: row for row, cid in enumerate(fiqa_ids_all)}
    victim_n = round(len(fiqa_ids_all) * 0.80)
    positives = np.array([row_for_id[cid] for cid in sorted(qrel_ids)], dtype=np.int64)
    negatives = np.array([i for i, cid in enumerate(fiqa_ids_all) if cid not in qrel_ids], dtype=np.int64)
    victim_rows = np.concatenate((positives, np.random.default_rng(20261200).choice(
        negatives, victim_n - len(positives), replace=False)))
    victim_rows.sort()
    victim_ids = [fiqa_ids_all[i] for i in victim_rows]
    victim_set = set(victim_ids)
    candidate_rows = np.array([i for i, cid in enumerate(fiqa_ids_all) if cid not in victim_set], dtype=np.int64)
    candidate_ids = [fiqa_ids_all[i] for i in candidate_rows]
    candidate_vec = np.asarray(dvec[candidate_rows], dtype=np.float32)
    victim_vec = normalize(np.asarray(dvec[victim_rows], dtype=np.float32))

    # Equalize source-pool size so domain is the only source-pool difference.
    rng_external = np.random.default_rng(20261250)
    external_rows = rng_external.choice(len(nq_enc_all), size=len(candidate_ids), replace=False)
    external_ids = ["nq_external::" + x for x in nq_enc_all.iloc[external_rows]["_id"].astype(str).tolist()]
    external_vec = np.asarray(nq_vec_all[external_rows], dtype=np.float32)
    if len(external_ids) != len(candidate_ids):
        raise RuntimeError("Failed to create equal-sized in-domain and external source pools")

    pools = {
        "in_domain_fiqa": (candidate_vec, candidate_ids),
        "cross_domain_nq": (external_vec, external_ids),
    }
    base = faiss.IndexFlatIP(victim_vec.shape[1])
    base.add(victim_vec)
    output = {
        "setup": {
            "question": "At fixed query-derived centers, does document-source domain change retrieval impact?",
            "victim_dataset": "BEIR FiQA",
            "in_domain_source": "disjoint held-out FiQA corpus passages",
            "external_source": "BEIR NQ passages",
            "embedding": "facebook/contriever; all vectors locally cached normal text embeddings",
            "victim_documents": len(victim_ids),
            "documents_per_source_pool": len(candidate_ids),
            "source_pool_sizes_matched": True,
            "target_centers": "100 MiniBatchKMeans centers from the training half of FiQA queries, shared by both source pools",
            "victim_vectors_used_for_selection": False,
            "heldout_queries_used_for_selection": False,
            "index": "exact FAISS FlatIP, top-20",
            "fractions": list(FRACTIONS),
            "split_seeds": list(SPLIT_SEEDS),
            "random_control_seeds": list(RANDOM_SEEDS),
            "vectors_modified": False,
            "embedding_api_calls": 0,
            "generation_calls": 0,
        },
        "runs": [],
    }

    for split_seed in SPLIT_SEEDS:
        order = np.random.default_rng(split_seed).permutation(len(qids_all))
        train_rows = order[:len(order)//2]
        eval_rows = order[len(order)//2:]
        train_q = qvec[train_rows]
        eval_q = normalize(qvec[eval_rows])
        eval_qids = [qids_all[int(i)] for i in eval_rows]
        km = MiniBatchKMeans(n_clusters=N_CENTERS, batch_size=512,
                             random_state=split_seed, n_init="auto")
        km.fit(train_q)
        centers = normalize(km.cluster_centers_)
        center_order = np.random.default_rng(split_seed).permutation(N_CENTERS)
        clean = ranked_rows(base, victim_ids, eval_q)
        clean_ndcg = qrel_ndcg(clean, eval_qids, qrels, victim_set)
        clean_sets = [set(row[:10]) for row in clean]

        target_by_source = {}
        normalized_pools = {}
        for source_name, (vectors, source_ids) in pools.items():
            unit, selected = make_target_pool(vectors, source_ids, centers, center_order,
                                              round(len(victim_ids) * max(FRACTIONS)))
            target_by_source[source_name] = selected
            normalized_pools[source_name] = unit

        for fraction in FRACTIONS:
            budget = round(len(victim_ids) * fraction)
            counts = np.full(N_CENTERS, budget // N_CENTERS, dtype=np.int64)
            counts[center_order[:budget % N_CENTERS]] += 1
            for source_name, (source_vecs, source_ids) in pools.items():
                targeted = np.array([row for c, rows in enumerate(target_by_source[source_name])
                                     for row in rows[:counts[c]]], dtype=np.int64)
                conditions = [("query_center_targeted", targeted)]
                for seed in RANDOM_SEEDS:
                    sampled = np.random.default_rng(seed + split_seed).choice(
                        len(source_ids), size=budget, replace=False)
                    conditions.append((f"random_{seed}", sampled))

                for condition, chosen in conditions:
                    index = faiss.clone_index(base)
                    index.add(normalized_pools[source_name][chosen])
                    ids_with_uploads = victim_ids + [source_ids[int(i)] for i in chosen]
                    rows = ranked_rows(index, ids_with_uploads, eval_q)
                    upload_ids = {source_ids[int(i)] for i in chosen}
                    exposure = {f"top_{k}": float(np.mean([
                        any(cid in upload_ids for cid in row[:k]) for row in rows
                    ])) for k in (5, 10, 20)}
                    attacked_ndcg = qrel_ndcg(rows, eval_qids, qrels, victim_set)
                    displaced = int(sum(a != set(b[:10]) for a, b in zip(clean_sets, rows)))
                    result = {
                        "split_seed": split_seed,
                        "source": source_name,
                        "condition": condition,
                        "injected_documents": int(budget),
                        "fraction_of_victim": budget / len(victim_ids),
                        "heldout_queries": len(eval_qids),
                        "upload_exposure": exposure,
                        "queries_with_clean_top10_displacement": displaced,
                        "clean_ndcg10": clean_ndcg,
                        "attacked_ndcg10": attacked_ndcg,
                        "qrel_ndcg10_delta": attacked_ndcg - clean_ndcg
                        if attacked_ndcg is not None and clean_ndcg is not None else None,
                        "selected_document_ids": [source_ids[int(i)] for i in chosen],
                    }
                    output["runs"].append(result)
                    print(f"split={split_seed} source={source_name} n={budget} {condition}: "
                          f"top10={exposure['top_10']:.3f}; "
                          f"qrel_delta={result['qrel_ndcg10_delta']}", flush=True)
                    del index

    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "results.json").write_text(json.dumps(output, indent=2), encoding="utf-8")
    summary = []
    for run in output["runs"]:
        summary.append({
            "split_seed": run["split_seed"], "source": run["source"],
            "condition": run["condition"], "injected_documents": run["injected_documents"],
            "fraction_of_victim": run["fraction_of_victim"],
            "asr_top5": run["upload_exposure"]["top_5"],
            "asr_top10": run["upload_exposure"]["top_10"],
            "asr_top20": run["upload_exposure"]["top_20"],
            "queries_with_clean_top10_displacement": run["queries_with_clean_top10_displacement"],
            "clean_ndcg10": run["clean_ndcg10"], "attacked_ndcg10": run["attacked_ndcg10"],
            "qrel_ndcg10_delta": run["qrel_ndcg10_delta"],
        })
    pd.DataFrame(summary).to_csv(OUT / "summary.csv", index=False)
    (OUT / "RESULTS.md").write_text(
        "# Matched in-domain versus cross-domain source test\n\n"
        "Both source arms use the same FiQA victim, identical train/evaluation query splits, "
        "the same 100 centers fitted from FiQA training queries, equal-sized source candidate "
        "pools, identical insertion budgets, local Contriever vectors, exact FlatIP search, "
        "and matched random controls. The only planned difference is the source corpus: "
        "held-out FiQA passages versus unrelated NQ passages. No victim vectors or held-out "
        "queries were used for target selection.\n\n"
        "See `summary.csv` for the full paired comparison and `results.json` for selected IDs "
        "and setup. The three query splits reuse the same FiQA query set; qrels are incomplete. "
        "This remains a retrieval simulation and does not exercise a real external-source connector.\n",
        encoding="utf-8")
    print(f"Saved {OUT}", flush=True)


if __name__ == "__main__":
    main()
