import faiss
import numpy as np
import pandas as pd
import pytest

from experiments.run_nq_query_centroid_replicated_validation import qrel_metrics, score_arm


def test_retrieval_exposure_and_qrel_displacement():
    index = faiss.IndexFlatIP(2)
    index.add(np.array([[0.0, 1.0]] * 20, dtype=np.float32))
    base_ids = [f'doc{i}' for i in range(20)]
    qrels = pd.DataFrame({'query-id': ['q'], 'corpus-id': ['doc0'], 'score': [1]})
    result = score_arm(index, np.array([[1.0, 0.0]], dtype=np.float32), base_ids,
                       ['q'], qrels, ['upload'], ['text'],
                       np.array([[1.0, 0.0]], dtype=np.float32),
                       np.array([0]), 'target', 1)
    assert result['metrics']['top_1']['exposure_rate'] == 1.0
    assert result['metrics']['top_10']['mean_uploaded_docs'] == 1.0

    metrics = qrel_metrics([['other']], ['q'], qrels, set(base_ids), [['doc0']])
    assert metrics['ndcg_at_10'] == pytest.approx(0)
    assert metrics['relevant_top10_documents_displaced'] == 1
