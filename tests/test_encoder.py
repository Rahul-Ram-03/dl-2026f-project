import torch
from src.retrievers.models.encoder import pool, HFEncoder, build_encoder, attention, MultiHeadAttention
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

q = torch.tensor([[1., 0.], [0., 1.], [1., 1.]]).reshape(1, 1, 3, 2)
k = torch.tensor([[1., 0.], [0., 2.], [1., 1.]]).reshape(1, 1, 3, 2)
v = torch.tensor([[10., 0.], [0., 10.], [5., 5.]]).reshape(1, 1, 3, 2)

def test_attention_example_1(): # no padding
    outputs, weights = attention(q, k, v, torch.tensor([[1, 1, 1]]))
    assert torch.allclose(weights[0, 0, 0], torch.tensor([0.401, 0.198, 0.401]), atol=1e-3)
    assert torch.allclose(outputs[0, 0, 0], torch.tensor([6.017, 3.983]), atol=1e-3)

def test_attention_example_2(): # padding
    outputs, weights = attention(q, k, v, torch.tensor([[1, 1, 0]]))
    assert torch.allclose(weights[0, 0, 0], torch.tensor([0.670, 0.330, 0.]), atol=1e-3)
    assert torch.allclose(outputs[0, 0, 0], torch.tensor([6.698, 3.302]), atol=1e-3)

def test_attention_shapes_and_rows(): # check shapes
    torch.manual_seed(0)
    q, k, v = torch.randn(3, 2, 2, 5, 4)
    mask = torch.tensor([[1, 1, 1, 1, 1],
                         [1, 1, 1, 0, 0]])
    outputs, weights = attention(q, k, v, mask)
    assert outputs.shape == (2, 2, 5, 4)
    assert weights.shape == (2, 2, 5, 5)
    assert torch.allclose(weights.sum(dim=-1), torch.ones(2, 2, 5))
    assert (weights[1, :, :, 3:] == 0).all()

def test_multi_head_attention_shapes():
    torch.manual_seed(0)
    mha = MultiHeadAttention(emb_dim=8, n_heads=2, hidden_dim=4, dropout=0.0)
    x = torch.randn(2, 5, 8)
    mask = torch.tensor([[1, 1, 1, 1, 1],
                         [1, 1, 1, 0, 0]])
    out = mha(x, mask)
    assert out.shape == (2, 5, 8)
    assert mha.attention_weights.shape == (2, 2, 5, 5)
    assert (mha.attention_weights[1, :, :, 3:] == 0).all()

def test_multi_head_attention_invalid_size():
    with pytest.raises(ValueError):
        MultiHeadAttention(emb_dim=8, n_heads=3, hidden_dim=4)

