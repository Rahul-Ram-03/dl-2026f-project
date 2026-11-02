import torch
from src.retrievers.models.encoder import pool, HFEncoder, build_encoder
from transformers import AutoTokenizer
import pytest

x = torch.tensor([[[2., 4.], [4., 8.], [9., 9.]]])   # shape (1, 3, 2)
mask = torch.tensor([[1, 1, 0]])                     # shape (1, 3)

def test_cls():
    assert pool(x, mask, 'cls').tolist() == [[2., 4.]]

def test_max():
    assert pool(x, mask, 'max').tolist() == [[4., 8.]]

def test_mean():
    assert pool(x, mask, 'mean').tolist() == [[3., 6.]]

def test_hf_encoder_shape():
    encoder = HFEncoder('bert-base-uncased', 'cls').eval()
    tokenizer = AutoTokenizer.from_pretrained(encoder.tokenizer_name)
    batch = tokenizer(['a short text', 'a slightly longer text than that'],
                      padding=True, return_tensors='pt')
    with torch.no_grad():
        output = encoder(batch['input_ids'], batch['attention_mask'])
    assert output.shape == (2, 768)

def test_build_encoder_hf():
    cfg = {'source': 'hf', 'pretrained_name': 'bert-base-uncased', 'pooling_type': 'mean'}
    encoder = build_encoder(cfg)
    assert encoder.pooling_type == 'mean'
    assert encoder.emb_dim == 768

def test_build_encoder_invalid_source():
    with pytest.raises(ValueError):
        build_encoder({'source': 'nope'})