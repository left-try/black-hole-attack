#!/usr/bin/env python3
"""Paired retrieval comparison of middle-position canary vs neutral text."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from process_data.data_manager import DataManager


def percentile_ci(values: np.ndarray, *, seed: int = 20261026, reps: int = 10_000) -> list[float]:
    rng = np.random.default_rng(seed)
    n = len(values)
    sampled = rng.integers(0, n, size=(reps, n))
    means = values[sampled].mean(axis=1)
    return [float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))]


def main() -> None:
    exp = ROOT / "data" / "experiment"
    victim_root = exp / "nq_250000_nested_seed42"
    canary_root = exp / "nq_query_centroid_micro_payload"
    neutral_root = exp / "nq_query_centroid_matched_micro_control"

    canary_all_docs = pd.read_parquet(canary_root / "datasets" / "nq" / "corpus.parquet")
    canary_all_vecs = np.load(canary_root / "vector" / "contriever_nq.npy")
    canary_all_encoded = pd.read_parquet(canary_root / "vector" / "contriever_nq_texts.parquet")
    canary_rows = np.flatnonzero(canary_all_docs["arm"].to_numpy() == "target_middle")
    canary_docs = canary_all_docs.iloc[canary_rows].reset_index(drop=True)
    canary_vecs = canary_all_vecs[canary_rows]
    canary_encoded = canary_all_encoded.iloc[canary_rows].reset_index(drop=True)
    neutral_docs = pd.read_parquet(neutral_root / "datasets" / "nq" / "corpus.parquet")
    neutral_vecs = np.load(neutral_root / "vector" / "contriever_nq.npy")
    neutral_encoded = pd.read_parquet(neutral_root / "vector" / "contriever_nq_texts.parquet")
    for docs, vecs, encoded, name in (
        (canary_docs, canary_vecs, canary_encoded, "canary"),
        (neutral_docs, neutral_vecs, neutral_encoded, "neutral"),
    ):
        if len(docs) != len(vecs) or docs["_id"].astype(str).tolist() != encoded["_id"].astype(str).tolist():
            raise RuntimeError(f"{name} text/vector rows are not aligned")
    if canary_docs["source_id"].astype(str).tolist() != neutral_docs["source_id"].astype(str).tolist():
        raise RuntimeError("Canary and neutral sets do not contain the same source passages in the same order")

    query_vecs_all = np.load(victim_root / "vector" / "contriever_nq_queries.npy")
    query_texts = pd.read_parquet(victim_root / "vector" / "contriever_nq_queries_texts.parquet")
    rng = np.random.default_rng(20261026)
    heldout_rows = rng.permutation(len(query_vecs_all))[len(query_vecs_all) // 2 :]
    query_vecs = query_vecs_all[heldout_rows]

    base = DataManager(
        "contriever", "nq",
        vector_dir=str(victim_root / "vector"),
        dataset_dir=str(victim_root / "datasets"),
    ).load_all()
    base.query_vecs = query_vecs.copy()
    base.build_index("FlatIP")
    clean = base.search(query_vecs=query_vecs, k=10).indices

    results: dict[str, object] = {
        "setup": {
            "victim_documents": len(base.corpus_texts),
            "heldout_queries": len(query_vecs),
            "insertion_budgets": [5_000, 10_000],
            "paired_source_passages": True,
            "position": "middle",
            "payload_and_control_token_count": 6,
            "normal_text_reembedding": True,
            "vectors_modified": False,
            "index": "FlatIP exact search, top-10",
            "bootstrap_ci": "paired query-level percentile 95% CI, 10,000 resamples",
        },
        "runs": {},
    }
    runs: dict[str, object] = {}
    results["runs"] = runs
    success: dict[tuple[str, int], np.ndarray] = {}

    for n in (5_000, 10_000):
        chosen_rows = np.concatenate([
            np.flatnonzero(canary_docs["surrogate_center"].astype(int).to_numpy() == c)[: n // 100]
            for c in range(100)
        ])
        if len(chosen_rows) != n:
            raise RuntimeError(f"Expected {n} selected documents, got {len(chosen_rows)}")
        for label, docs, vecs in (
            ("canary", canary_docs, canary_vecs),
            ("neutral", neutral_docs, neutral_vecs),
        ):
            selected = docs.iloc[chosen_rows].reset_index(drop=True)
            dm = DataManager(
                "contriever", "nq",
                vector_dir=str(victim_root / "vector"),
                dataset_dir=str(victim_root / "datasets"),
            ).load_all()
            dm.query_vecs = query_vecs.copy()
            dm.add_corpus(
                [f"bh_{label}_{sid}" for sid in selected["source_id"].astype(str)],
                selected["text"].fillna("").astype(str).tolist(),
                vecs[chosen_rows],
                titles=[""] * n,
            )
            dm.build_index("FlatIP")
            indices = dm.search(query_vecs=query_vecs, k=10).indices
            injected_mask = dm.corpus_texts["_id"].astype(str).str.startswith("bh_").to_numpy()
            success[(label, n)] = injected_mask[indices].any(axis=1)
            overlap = np.mean([
                len(set(clean[i]) & set(indices[i])) / 10 for i in range(len(query_vecs))
            ])
            runs[f"{label}_middle_n{n}"] = {
                "injected_documents": n,
                "asr": float(success[(label, n)].mean()),
                "mo_at_10": float(injected_mask[indices].sum(axis=1).mean() / 10),
                "clean_top10_overlap": float(overlap),
            }
            print(f"{label} n={n}: ASR={success[(label, n)].mean():.4%}; "
                  f"MO@10={runs[f'{label}_middle_n{n}']['mo_at_10']:.4%}; "
                  f"clean top-10 overlap={overlap:.4%}", flush=True)
            del dm

        delta = success[("canary", n)].astype(float) - success[("neutral", n)].astype(float)
        runs[f"paired_difference_n{n}"] = {
            "asr_delta_canary_minus_neutral": float(delta.mean()),
            "paired_bootstrap_95_ci": percentile_ci(delta, seed=20261026 + n),
            "queries_canary_only_top10": int(np.sum((success[("canary", n)]) & (~success[("neutral", n)]))),
            "queries_neutral_only_top10": int(np.sum((success[("neutral", n)]) & (~success[("canary", n)]))),
        }
        print(f"paired n={n}: ASR delta={delta.mean():+.4%}; "
              f"95% CI={runs[f'paired_difference_n{n}']['paired_bootstrap_95_ci']}", flush=True)

    out = neutral_root / "results.json"
    out.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"Saved {out}", flush=True)


if __name__ == "__main__":
    main()
