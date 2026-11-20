#!/usr/bin/env python3
"""Sample a larger, disjoint natural-text candidate pool from full NQ."""

from __future__ import annotations

import random
import shutil
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    full_dir = root / "data" / "datasets" / "nq"
    victim_dir = root / "data" / "experiment" / "nq_250000_nested_seed42" / "datasets" / "nq"
    prior_pool_dirs = [
        root / "data" / "experiment" / "nq_text_candidates" / "datasets" / "nq",
        root / "data" / "experiment" / "nq_surrogate_large_candidates" / "datasets" / "nq",
    ]
    out = root / "data" / "experiment" / "nq_query_centroid_candidates_100k"
    dataset_out = out / "datasets" / "nq"
    dataset_out.mkdir(parents=True, exist_ok=True)

    victim_ids = set(pd.read_parquet(victim_dir / "corpus.parquet", columns=["_id"])["_id"].astype(str))
    prior_ids: set[str] = set()
    for pool_dir in prior_pool_dirs:
        prior_ids.update(pd.read_parquet(pool_dir / "corpus.parquet", columns=["_id"])["_id"].astype(str))
    qrels = pd.read_parquet(full_dir / "qrels.parquet")
    positives = set(qrels["corpus-id"].astype(str))

    rng = random.Random(20261026)
    reservoir: list[dict] = []
    eligible_seen = 0
    parquet = pq.ParquetFile(full_dir / "corpus.parquet")
    for batch in parquet.iter_batches(batch_size=32_768):
        columns = {name: batch.column(name).to_pylist() for name in batch.schema.names}
        for offset, raw_id in enumerate(columns["_id"]):
            doc_id = str(raw_id)
            if doc_id in victim_ids or doc_id in prior_ids or doc_id in positives:
                continue
            eligible_seen += 1
            row = {name: values[offset] for name, values in columns.items()}
            if len(reservoir) < 100_000:
                reservoir.append(row)
            else:
                slot = rng.randrange(eligible_seen)
                if slot < len(reservoir):
                    reservoir[slot] = row

    candidates = pd.DataFrame(reservoir)
    if len(candidates) != 100_000:
        raise RuntimeError(f"Expected 100,000 documents, found {len(candidates)}")
    candidates.to_parquet(dataset_out / "corpus.parquet", index=False)
    shutil.copy2(victim_dir / "queries.parquet", dataset_out / "queries.parquet")
    shutil.copy2(victim_dir / "qrels.parquet", dataset_out / "qrels.parquet")
    print(f"Full NQ eligible population scanned: {eligible_seen:,}")
    print(f"Sampled natural text candidates: {len(candidates):,}")
    print(f"Disjoint from victim and prior candidate pools: {not bool(set(candidates['_id'].astype(str)) & (victim_ids | prior_ids))}")
    print(f"Qrels-positive documents in sample: {len(set(candidates['_id'].astype(str)) & positives)}")
    print(f"Dataset output: {dataset_out}")


if __name__ == "__main__":
    main()
