from unittest.mock import MagicMock, patch

from src.process_data.encode import load_model


def test_load_model_uses_requested_revision_for_model_and_tokenizer():
    with patch('src.process_data.encode.AutoTokenizer.from_pretrained') as tokenizer, \
         patch('src.process_data.encode.AutoModel.from_pretrained') as model:
        model.return_value.to.return_value = MagicMock()
        load_model('facebook/contriever', revision='abc123')
    assert tokenizer.call_args.kwargs['revision'] == 'abc123'
    assert model.call_args.kwargs['revision'] == 'abc123'
