#!/usr/bin/env python3
"""Evaluate retrieval for short canaries placed at different text positions."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from process_data.data_manager import DataManager
from evaluation.attack_evaluation import evaluate
from evaluation.recall_evaluation import evaluate_recall


def main() -> None:
    exp = ROOT / "data" / "experiment"
    victim_root = exp / "nq_250000_nested_seed42"
    arm_root = exp / "nq_query_centroid_micro_payload"
    docs = pd.read_parquet(arm_root / "datasets" / "nq" / "corpus.parquet")
    vecs = np.load(arm_root / "vector" / "contriever_nq.npy")
    encoded = pd.read_parquet(arm_root / "vector" / "contriever_nq_texts.parquet")
    if (len(docs) != len(vecs) or len(encoded) != len(vecs)
            or docs["_id"].astype(str).tolist() != encoded["_id"].astype(str).tolist()):
        raise RuntimeError("Micro-payload text/vector rows are not aligned")

    all_queries = np.load(victim_root / "vector" / "contriever_nq_queries.npy")
    rng = np.random.default_rng(20261026)
    order = rng.permutation(len(all_queries))
    heldout = order[len(order) // 2 :]
    query_vecs = all_queries[heldout]
    runs: dict[str, dict] = {}
    output = {
        "setup": {
            "victim_documents": 250_000,
            "surrogate_queries": len(heldout),
            "heldout_queries": len(heldout),
            "candidate_pool": 100_000,
            "max_document_tokens": 320,
            "normal_text_reembedding": True,
            "vectors_modified": False,
            "index": "FlatIP exact search, top-10",
        },
        "runs": runs,
    }

    for arm in ("target_prefix", "target_middle", "target_suffix", "target_neutral", "random_suffix"):
        arm_rows = np.flatnonzero(docs["arm"].to_numpy() == arm)
        arm_docs = docs.iloc[arm_rows].reset_index(drop=True)
        for n in (5_000, 10_000):
            if arm.startswith("target_"):
                assigned = arm_docs["surrogate_center"].astype(int).to_numpy()
                local = np.concatenate([np.flatnonzero(assigned == c)[: n // 100] for c in range(100)])
                chosen = arm_rows[local]
            else:
                chosen = arm_rows[:n]
            selected = docs.iloc[chosen].reset_index(drop=True)
            dm = DataManager(
                "contriever", "nq",
                vector_dir=str(victim_root / "vector"),
                dataset_dir=str(victim_root / "datasets"),
            ).load_all()
            dm.query_vecs = query_vecs.copy()
            ids = [f"bh_micro_{arm}_{sid}" for sid in selected["source_id"].astype(str)]
            dm.add_corpus(
                ids,
                selected["text"].fillna("").astype(str).tolist(),
                vecs[chosen],
                titles=[""] * len(selected),
            )
            attack = evaluate(dm, k=10, index_types=["FlatIP"])["FlatIP"]
            overlap = evaluate_recall(dm, k=10, index_types=["FlatIP"])["FlatIP"]
            runs[f"{arm}_n{n}"] = {
                "arm": arm,
                "injected_documents": n,
                "injection_rate_vs_base": n / 250_000,
                "mo_at_10": attack.mo_at_k,
                "asr": attack.asr,
                "clean_top10_overlap": overlap.poisoned.recall_at_k,
            }
            print(f"{arm} n={n}: MO@10={attack.mo_at_k:.4f}, ASR={attack.asr:.4f}, "
                  f"clean-top10-overlap={overlap.poisoned.recall_at_k:.4f}", flush=True)
            del dm

    out = arm_root / "results.json"
    out.write_text(json.dumps(output, indent=2), encoding="utf-8")
    print(f"Saved {out}", flush=True)


if __name__ == "__main__":
    main()
