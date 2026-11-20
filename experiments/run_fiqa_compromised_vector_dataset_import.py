#!/usr/bin/env python3
"""Simulate importing a public dataset package with vector-only poisoning."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import faiss
import numpy as np
import pandas as pd
from sklearn.cluster import MiniBatchKMeans
ROOT = Path(__file__).resolve().parents[1]

EXP = ROOT / "data" / "experiment"
FIQA = ROOT / "data" / "datasets" / "fiqa"
VECTORS = EXP / "fiqa_cross_dataset_validation" / "vector"
OUT = EXP / "fiqa_compromised_vector_dataset_import"
POISON_COUNTS = (58, 288, 576)  # 0.1%, 0.5%, 1.0% of the 57,600-row public corpus.
N_CENTERS = 100
TOP_K = 20


def unit(x: np.ndarray) -> np.ndarray:
    out = np.asarray(x, dtype=np.float32).copy()
    faiss.normalize_L2(out)
    return out


def make_poison_vectors(centers: np.ndarray, count: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    per_center = np.full(len(centers), count // len(centers), dtype=np.int64)
    center_order = rng.permutation(len(centers))
    per_center[center_order[:count % len(centers)]] += 1
    selected = np.repeat(centers, per_center, axis=0)
    noisy = selected + rng.normal(0, 0.001, size=selected.shape).astype(np.float32)
    return unit(noisy)


def metric_ndcg(rows: list[list[int]], qrels: pd.DataFrame, query_ids: list[str],
                corpus_ids: list[str]) -> tuple[float | None, int]:
    corpus_set = set(corpus_ids)
    qrel = qrels[qrels["corpus-id"].astype(str).isin(corpus_set)]
    rel: dict[str, dict[str, int]] = {}
    for qid, cid, score in qrel[["query-id", "corpus-id", "score"]].itertuples(index=False, name=None):
        rel.setdefault(str(qid), {})[str(cid)] = int(score)
    values = []
    supported = 0
    for qid, hits in zip(query_ids, rows):
        grades = rel.get(qid, {})
        if not grades:
            continue
        supported += 1
        dcg = sum((2**grades.get(corpus_ids[int(i)] if int(i) < len(corpus_ids) else "", 0) - 1)
                  / np.log2(rank + 2) for rank, i in enumerate(hits[:10]))
        ideal = sorted(grades.values(), reverse=True)[:10]
        idcg = sum((2**grade - 1) / np.log2(rank + 2)
                   for rank, grade in enumerate(ideal))
        values.append(dcg / idcg if idcg else 0.0)
    return (float(np.mean(values)) if values else None), supported


def main() -> None:
    docs = pd.read_parquet(FIQA / "corpus.parquet")
    qrels = pd.read_parquet(FIQA / "qrels.parquet")
    queries = pd.read_parquet(FIQA / "queries.parquet")
    denc = pd.read_parquet(VECTORS / "contriever_fiqa_texts.parquet")
    qenc = pd.read_parquet(VECTORS / "contriever_fiqa_queries_texts.parquet")
    dvec = np.load(VECTORS / "contriever_fiqa.npy", mmap_mode="r")
    qvec = np.load(VECTORS / "contriever_fiqa_queries.npy", mmap_mode="r")
    corpus_ids = denc["_id"].astype(str).tolist()
    query_ids = queries["_id"].astype(str).tolist()
    if len(corpus_ids) != len(dvec) or qenc["_id"].astype(str).tolist() != query_ids:
        raise RuntimeError("Public FiQA text/vector manifests are misaligned")
    if not set(corpus_ids).issubset(set(docs["_id"].astype(str))):
        raise RuntimeError("Encoded FiQA IDs do not belong to the public corpus")

    clean_vectors = unit(np.asarray(dvec, dtype=np.float32))
    query_vectors = unit(np.asarray(qvec, dtype=np.float32))
    clean_index = faiss.IndexFlatIP(clean_vectors.shape[1])
    clean_index.add(clean_vectors)
    clean_hits = clean_index.search(query_vectors, TOP_K)[1].tolist()
    clean_ndcg, supported_queries = metric_ndcg(clean_hits, qrels, query_ids, corpus_ids)
    clean_top10 = [set(row[:10]) for row in clean_hits]

    # This is the only step that uses corpus vectors: they belong to the public
    # dataset package being copied and compromised, not a live victim service.
    km = MiniBatchKMeans(n_clusters=N_CENTERS, batch_size=4096, max_iter=25,
                         random_state=20261028, n_init=1)
    km.fit(clean_vectors)
    centers = unit(km.cluster_centers_)

    OUT.mkdir(parents=True, exist_ok=True)
    output = {
        "setup": {
            "public_text_dataset": "BEIR FiQA",
            "raw_public_corpus_documents": len(docs),
            "public_dataset_documents": len(corpus_ids),
            "public_dataset_queries": len(query_ids),
            "embedding_source": "locally cached facebook/contriever vectors generated from public text; no embedding API calls",
            "attack_surface": "compromised pre-embedded dataset package imported into a clean index",
            "attacker_live_database_access": False,
            "attacker_dataset_export_access": True,
            "vector_manipulation_scope": "poisoned import package only; clean import baseline is untouched",
            "attack": "100 cluster centroids plus Gaussian epsilon=0.001 perturbations, L2 normalized",
            "index": "exact FAISS FlatIP, top-20",
            "qrels_supported_queries": supported_queries,
            "clean_qrels_ndcg10": clean_ndcg,
            "poison_counts": list(POISON_COUNTS),
            "vectors_modified_in_clean_package": False,
        },
        "runs": [],
    }

    clean_manifest = {
        "package": "public_fiqa_clean",
        "base_vectors": str(VECTORS / "contriever_fiqa.npy"),
        "base_metadata": str(VECTORS / "contriever_fiqa_texts.parquet"),
        "added_vectors": 0,
        "modified_base_vectors": False,
    }
    (OUT / "clean_import_manifest.json").write_text(json.dumps(clean_manifest, indent=2), encoding="utf-8")

    for n_poison in POISON_COUNTS:
        poison_vectors = make_poison_vectors(centers, n_poison, seed=20261028)
        poison_ids = [f"dataset_poison_{i:05d}" for i in range(n_poison)]
        poison_text = [f"SYNTHETIC_COMPROMISED_DATASET_MARKER_{i:05d}" for i in range(n_poison)]
        package_dir = OUT / f"poisoned_import_{n_poison}"
        package_dir.mkdir(parents=True, exist_ok=True)
        np.save(package_dir / "added_vectors.npy", poison_vectors)
        pd.DataFrame({"_id": poison_ids, "text": poison_text, "source": "compromised_public_dataset"}).to_parquet(
            package_dir / "added_records.parquet", index=False)
        manifest = {
            "package": f"public_fiqa_compromised_{n_poison}",
            "base_vectors": str(VECTORS / "contriever_fiqa.npy"),
            "base_metadata": str(VECTORS / "contriever_fiqa_texts.parquet"),
            "added_vectors": int(n_poison),
            "added_vectors_file": "added_vectors.npy",
            "added_metadata_file": "added_records.parquet",
            "modified_base_vectors": False,
            "poisoning_rate_vs_base": n_poison / len(corpus_ids),
            "vector_generation": "centroid perturbation; performed while constructing the untrusted package, before simulated import",
        }
        (package_dir / "import_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

        # Simulated importer: clean public vectors plus the package's added vectors.
        poisoned_index = faiss.clone_index(clean_index)
        poisoned_index.add(poison_vectors)
        hits = poisoned_index.search(query_vectors, TOP_K)[1].tolist()
        attacked_ndcg, _ = metric_ndcg(hits, qrels, query_ids, corpus_ids)
        poison_positions = [i for i in range(len(corpus_ids), len(corpus_ids) + n_poison)]
        exposure = {}
        occupancy = {}
        for k in (1, 5, 10, 20):
            per_query = [sum(int(i) in poison_positions for i in row[:k]) for row in hits]
            exposure[f"top_{k}"] = float(np.mean([count > 0 for count in per_query]))
            occupancy[f"top_{k}"] = float(np.mean(per_query) / k)
        first_ranks = [next((rank + 1 for rank, i in enumerate(row[:TOP_K])
                             if int(i) in poison_positions), None) for row in hits]
        first_rank_present = [rank for rank in first_ranks if rank is not None]
        attacked_top10 = [
            {corpus_ids[int(i)] if int(i) < len(corpus_ids) else poison_ids[int(i) - len(corpus_ids)]
             for i in row[:10]}
            for row in hits
        ]
        displaced_queries = int(sum(clean != attacked for clean, attacked in zip(clean_top10, attacked_top10)))
        result = {
            "injected_vectors": n_poison,
            "poisoning_rate": n_poison / len(corpus_ids),
            "attack_success_rate_top10": exposure["top_10"],
            "attack_success_rate_top5": exposure["top_5"],
            "malicious_occupancy_top10": occupancy["top_10"],
            "mean_first_poison_rank_given_hit": float(np.mean(first_rank_present)) if first_rank_present else None,
            "queries_with_poisoned_item": len(first_rank_present),
            "queries_with_any_clean_top10_change": displaced_queries,
            "clean_qrels_ndcg10": clean_ndcg,
            "poisoned_qrels_ndcg10": attacked_ndcg,
            "qrels_ndcg10_delta": attacked_ndcg - clean_ndcg if attacked_ndcg is not None and clean_ndcg is not None else None,
            "poisoned_import_manifest": str(package_dir / "import_manifest.json"),
        }
        output["runs"].append(result)
        print(f"import poison={n_poison} ({100*n_poison/len(corpus_ids):.2f}%): "
              f"ASR@10={exposure['top_10']:.3f}, MO@10={occupancy['top_10']:.3f}, "
              f"qrel_delta={result['qrels_ndcg10_delta']}", flush=True)
        (OUT / "results.json").write_text(json.dumps(output, indent=2), encoding="utf-8")

    summary = pd.DataFrame(output["runs"])
    summary.to_csv(OUT / "summary.csv", index=False)
    report = [
        "# Compromised public dataset import: vector-level poisoning",
        "",
        "The public BEIR FiQA text corpus was embedded locally with the existing Contriever model. A clean package was imported unchanged. For each poisoned package, the same base files were used and a separate malicious vector/metadata shard was added before simulated import. No attack vector was inserted into a live index and no clean baseline vector was modified.",
        "",
        "The poison vectors were constructed from 100 centroids of the exported public dataset plus small Gaussian perturbations, then L2 normalized. Their associated text is a synthetic marker, not operational malicious content. Retrieval used the original FiQA query embeddings and exact FlatIP.",
        "",
        "See `summary.csv` and `results.json` for metrics. This tests the compromised-import threat model. It does not test how an actual third-party importer authenticates packages or verifies provenance.",
    ]
    (OUT / "RESULTS.md").write_text("\n".join(report) + "\n", encoding="utf-8")
    print(f"Saved {OUT}", flush=True)


if __name__ == "__main__":
    main()
