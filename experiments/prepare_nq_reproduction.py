#!/usr/bin/env python3
"""Prepare a new deterministic NQ replication; not the original report samples."""

import hashlib
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd


def prepare(source: Path, output: Path, *, victim_size=250_000, candidate_size=20_000):
    victim = output / 'nq_250000_nested_seed42' / 'datasets/nq'
    candidates = output / 'nq_surrogate_large_candidates' / 'datasets/nq'
    if victim.parent.parent.exists() or candidates.parent.parent.exists() or (output / 'nq_reproduction_manifest.json').exists():
        raise FileExistsError('Experiment directory already exists; preserve it or move it before preparing new samples')

    corpus = pd.read_parquet(source / 'corpus.parquet')
    qrels = pd.read_parquet(source / 'qrels.parquet')
    queries = pd.read_parquet(source / 'queries.parquet')
    if 'title' not in queries:
        queries['title'] = ''
    ids = corpus['_id'].astype(str)
    if ids.duplicated().any():
        raise ValueError('Corpus IDs must be unique')
    rng = np.random.default_rng(42)
    if len(corpus) < victim_size:
        raise ValueError('Corpus is smaller than the victim sample')
    victim_rows = rng.choice(len(corpus), size=victim_size, replace=False)
    eligible = ~ids.isin(qrels['corpus-id'].astype(str))
    eligible.iloc[victim_rows] = False
    pool = np.flatnonzero(eligible.to_numpy())
    if len(pool) < candidate_size:
        raise ValueError('Not enough disjoint non-qrels candidate documents')
    candidate_rows = rng.choice(pool, size=candidate_size, replace=False)

    for directory, rows in ((victim, victim_rows), (candidates, candidate_rows)):
        directory.mkdir(parents=True)
        corpus.iloc[rows].to_parquet(directory / 'corpus.parquet', index=False)
        queries.to_parquet(directory / 'queries.parquet', index=False)
        shutil.copy2(source / 'qrels.parquet', directory / 'qrels.parquet')

    hashes = {}
    for name in ('corpus.parquet', 'queries.parquet', 'qrels.parquet'):
        with (source / name).open('rb') as f:
            hashes[name] = hashlib.file_digest(f, 'sha256').hexdigest()
    (output / 'nq_reproduction_manifest.json').write_text(json.dumps({
        'description': 'New replication samples; not the original report inputs',
        'seed': 42, 'victim_size': victim_size, 'candidate_size': candidate_size,
        'numpy': np.__version__, 'pandas': pd.__version__, 'python': sys.version,
        'source_sha256': hashes,
    }, indent=2), encoding='utf-8')


if __name__ == '__main__':
    root = Path(__file__).resolve().parents[1]
    prepare(root / 'data/datasets/nq', root / 'data/experiment')
