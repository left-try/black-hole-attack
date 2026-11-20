#!/usr/bin/env python3
"""Download BEIR datasets (corpus, queries, and qrels) from Hugging Face.

Examples:
    python scripts/download_datasets.py
    python scripts/download_datasets.py --datasets nq
    python scripts/download_datasets.py --datasets nq fiqa --output-dir data/datasets

This downloads source text and relevance judgments only. It does not create
Contriever embeddings or the experiment-specific sampled corpora.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
from pathlib import Path

from datasets import concatenate_datasets, load_dataset

ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = ROOT / "config.json"
DEFAULT_OUTPUT = ROOT / "data" / "datasets"
DEFAULT_DATASETS = ("nq", "fiqa")
SUBSETS = ("corpus", "queries")


def load_dataset_map() -> dict[str, dict[str, str]]:
    with CONFIG_PATH.open(encoding="utf-8") as f:
        config = json.load(f)
    return {
        item["key"]: item
        for item in config["dataset_settings"]["BEIR_datasets"]
    }


def write_parquet(dataset, path: Path, *, force: bool) -> None:
    if path.exists() and path.stat().st_size > 0 and not force:
        print(f"  Exists, skipping: {path}")
        return

    path.parent.mkdir(parents=True, exist_ok=True)
    # Write to a temporary file first so an interrupted download cannot leave
    # a partial file that looks like a completed dataset on the next run.
    fd, temp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    os.close(fd)
    temp_path = Path(temp_name)
    try:
        bytes_written = dataset.to_parquet(str(temp_path))
        row_count = len(dataset)
        if row_count == 0 or bytes_written == 0 or temp_path.stat().st_size == 0:
            raise RuntimeError(f"Downloaded dataset is empty: {path.name}")
        temp_path.replace(path)
        print(f"  Saved {row_count:,} rows ({bytes_written:,} bytes): {path}")
    finally:
        temp_path.unlink(missing_ok=True)


def download_one(key: str, info: dict[str, str], output: Path, *, force: bool) -> None:
    repo_id = info["huggingface_id"]
    target_dir = output / key
    print(f"\n{key}: {repo_id}")

    for subset in SUBSETS:
        target = target_dir / f"{subset}.parquet"
        if target.exists() and target.stat().st_size > 0 and not force:
            print(f"  Exists, skipping: {target}")
            continue
        print(f"  Downloading {repo_id} / {subset} ...")
        dataset = load_dataset(repo_id, subset, split=subset)
        write_parquet(dataset, target, force=force)

    qrels_repo = f"{repo_id}-qrels"
    qrels_path = target_dir / "qrels.parquet"
    if qrels_path.exists() and qrels_path.stat().st_size > 0 and not force:
        print(f"  Exists, skipping: {qrels_path}")
        return

    print(f"  Downloading relevance judgments: {qrels_repo} ...")
    qrels = load_dataset(qrels_repo)
    if not hasattr(qrels, "keys"):
        # Some datasets expose just one split instead of a DatasetDict.
        combined = qrels
    else:
        split_names = list(qrels.keys())
        if not split_names:
            raise RuntimeError(f"No qrels splits found in {qrels_repo}")
        combined = concatenate_datasets([qrels[name] for name in split_names])
        print(f"  Combining qrels splits: {', '.join(split_names)}")
    write_parquet(combined, qrels_path, force=force)


def main() -> int:
    parser = argparse.ArgumentParser(description="Download BEIR data from Hugging Face as Parquet")
    parser.add_argument(
        "--datasets", nargs="+", default=list(DEFAULT_DATASETS),
        help="Dataset keys from config.json (default: nq fiqa)",
    )
    parser.add_argument(
        "--output-dir", type=Path, default=DEFAULT_OUTPUT,
        help="Destination directory (default: data/datasets in repository root)",
    )
    parser.add_argument(
        "--force", action="store_true",
        help="Download again and replace existing parquet files",
    )
    args = parser.parse_args()

    dataset_map = load_dataset_map()
    unknown = sorted(set(args.datasets) - dataset_map.keys())
    if unknown:
        parser.error(f"Unknown dataset key(s): {', '.join(unknown)}. Available: {', '.join(sorted(dataset_map))}")

    output = args.output_dir.expanduser().resolve()
    output.mkdir(parents=True, exist_ok=True)
    print(f"Destination: {output}")
    failures: list[tuple[str, str]] = []
    for key in args.datasets:
        try:
            download_one(key, dataset_map[key], output, force=args.force)
        except Exception as exc:
            failures.append((key, str(exc)))
            print(f"ERROR downloading {key}: {exc}", file=sys.stderr)

    if failures:
        print("\nSome datasets failed:", file=sys.stderr)
        for key, error in failures:
            print(f"  {key}: {error}", file=sys.stderr)
        return 1

    print("\nAll requested datasets are ready.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


