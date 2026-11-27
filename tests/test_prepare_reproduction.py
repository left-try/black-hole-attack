import json

import pandas as pd
import pytest

from experiments.prepare_nq_reproduction import prepare


def test_reproducible_disjoint_samples_and_no_overwrite(tmp_path):
    source = tmp_path / 'source'
    source.mkdir()
    pd.DataFrame({'_id': [str(i) for i in range(20)], 'title': '', 'text': 'text'}).to_parquet(source / 'corpus.parquet')
    pd.DataFrame({'_id': ['q'], 'text': ['question']}).to_parquet(source / 'queries.parquet')
    pd.DataFrame({'query-id': ['q'], 'corpus-id': ['0'], 'score': [1]}).to_parquet(source / 'qrels.parquet')

    prepare(source, tmp_path / 'first', victim_size=8, candidate_size=5)
    prepare(source, tmp_path / 'second', victim_size=8, candidate_size=5)
    victim = pd.read_parquet(tmp_path / 'first/nq_250000_nested_seed42/datasets/nq/corpus.parquet')
    candidates = pd.read_parquet(tmp_path / 'first/nq_surrogate_large_candidates/datasets/nq/corpus.parquet')
    again = pd.read_parquet(tmp_path / 'second/nq_250000_nested_seed42/datasets/nq/corpus.parquet')
    assert victim.equals(again)
    assert len(victim) == 8 and len(candidates) == 5
    assert not set(victim._id) & set(candidates._id)
    assert '0' not in set(candidates._id)
    assert 'title' in pd.read_parquet(tmp_path / 'first/nq_250000_nested_seed42/datasets/nq/queries.parquet')
    manifest = json.loads((tmp_path / 'first/nq_reproduction_manifest.json').read_text())
    assert len(manifest['source_sha256']['corpus.parquet']) == 64
    with pytest.raises(FileExistsError):
        prepare(source, tmp_path / 'first', victim_size=8, candidate_size=5)
