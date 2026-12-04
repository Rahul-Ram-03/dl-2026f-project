import torch
from src.retrievers.models.encoder import pool, HFEncoder, build_encoder, attention, MultiHeadAttention, TransformerBlock, Embeddings
from transformers import AutoTokenizer, AutoModel
import pytest

x = torch.tensor([[[2., 4.], [4., 8.], [9., 9.]]])   # shape (1, 3, 2)
mask = torch.tensor([[1, 1, 0]])                     # shape (1, 3)

#Pooling tests
def test_cls():
    assert pool(x, mask, 'cls').tolist() == [[2., 4.]]

def test_max():
    assert pool(x, mask, 'max').tolist() == [[4., 8.]]

def test_mean():
    assert pool(x, mask, 'mean').tolist() == [[3., 6.]]

#HFEncoder tests
def test_hf_encoder_shape():
    encoder = HFEncoder('bert-base-uncased', 'cls').eval()
    tokenizer = AutoTokenizer.from_pretrained(encoder.tokenizer_name)
    batch = tokenizer(['a short text', 'a slightly longer text than that'],
                      padding=True, return_tensors='pt')
    with torch.no_grad():
        output = encoder(batch['input_ids'], batch['attention_mask'])
    assert output.shape == (2, 768)

#build_encoder tests
def test_build_encoder_hf():
    cfg = {'source': 'hf', 'pretrained_name': 'bert-base-uncased', 'pooling_type': 'mean'}
    encoder = build_encoder(cfg)
    assert encoder.pooling_type == 'mean'
    assert encoder.emb_dim == 768

def test_build_encoder_invalid_source():
    with pytest.raises(ValueError):
        build_encoder({'source': 'nope'})

#Attention tests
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

#MultiHeadAttention tests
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

#TransformerBlock tests
def test_block_shape_and_norm():
    torch.manual_seed(0)
    block = TransformerBlock(emb_dim=8, n_heads=2, hidden_dim=4, feed_forward_dim=16, dropout=0.0)
    out = block(torch.randn(2, 5, 8), torch.ones(2, 5))
    assert out.shape == (2, 5, 8)
    assert torch.allclose(out.mean(dim=-1), torch.zeros(2, 5), atol=1e-5)
    assert torch.allclose(out.std(dim=-1, unbiased=False), torch.ones(2, 5), atol=1e-3)

def test_block_ignores_padding():
    torch.manual_seed(0)
    block = TransformerBlock(emb_dim=8, n_heads=2, hidden_dim=4, feed_forward_dim=16, dropout=0.0)
    x = torch.randn(1, 3, 8)
    padded = torch.cat([x, torch.randn(1, 2, 8)], dim=1)
    out = block(x, torch.ones(1, 3))
    out_padded = block(padded, torch.tensor([[1, 1, 1, 0, 0]]))
    assert torch.allclose(out, out_padded[:, :3], atol=1e-5)

def test_block_parameter_count():
    block = TransformerBlock(emb_dim=8, n_heads=2, hidden_dim=4, feed_forward_dim=16)
    assert sum(p.numel() for p in block.parameters()) == 600

def test_embeddings_shape_and_norm():
    emb = Embeddings(vocab_size=100, max_len=16, emb_dim=8, dropout=0.0)
    out = emb(torch.randint(1, 100, (2, 5)))
    assert out.shape == (2, 5, 8)
    assert torch.allclose(out.mean(dim=-1), torch.zeros(2, 5), atol=1e-5)

def test_embeddings_use_position():
    emb = Embeddings(vocab_size=100, max_len=16, emb_dim=8, dropout=0.0)
    out = emb(torch.tensor([[5, 5]]))
    assert not torch.allclose(out[0, 0], out[0, 1])

def test_embeddings_too_long():
    emb = Embeddings(vocab_size=100, max_len=16, emb_dim=8)
    with pytest.raises(ValueError):
        emb(torch.ones(1, 17, dtype=torch.long))

def test_embeddings_parameter_count():
    emb = Embeddings(vocab_size=100, max_len=16, emb_dim=8)
    assert sum(p.numel() for p in emb.parameters()) == 960

#TransformerEncoder tests
tiny_cfg = {'source': 'scratch', 'n_layers': 2, 'n_heads': 2, 'emb_dim': 8, 'hidden_dim': 4,
            'feed_forward_dim': 16, 'pooling_type': 'mean', 'vocab_size': 100, 'max_len': 16, 'dropout': 0.1}

def test_encoder_shape_and_maps():
    enc = build_encoder(tiny_cfg).eval()
    out = enc(torch.tensor([[1, 5, 6, 0], [1, 7, 0, 0]]), torch.tensor([[1, 1, 1, 0], [1, 1, 0, 0]]))
    assert out.shape == (2, 8)
    maps = enc.get_attention_maps()
    assert len(maps) == 2 and maps[0].shape == (2, 2, 4, 4)

def test_encoder_ignores_padding():
    enc = build_encoder(tiny_cfg).eval()
    out = enc(torch.tensor([[1, 5, 6]]), torch.tensor([[1, 1, 1]]))
    out_padded = enc(torch.tensor([[1, 5, 6, 0, 0]]), torch.tensor([[1, 1, 1, 0, 0]]))
    assert torch.allclose(out, out_padded, atol=1e-5)

def test_encoder_dropout_modes():
    torch.manual_seed(0)
    enc = build_encoder(tiny_cfg)
    ids, mask = torch.tensor([[1, 5, 6]]), torch.ones(1, 3)
    enc.train()
    assert not torch.allclose(enc(ids, mask), enc(ids, mask))
    enc.eval()
    assert torch.equal(enc(ids, mask), enc(ids, mask))

def test_encoder_gradients():
    torch.manual_seed(0)
    enc = build_encoder(tiny_cfg)
    out = enc(torch.tensor([[1, 5, 6]]), torch.ones(1, 3))
    (out * torch.randn_like(out)).sum().backward()
    assert all(p.grad is not None and p.grad.abs().sum() > 0 for p in enc.parameters())

def test_encoder_state_dict_round_trip():
    enc = build_encoder(tiny_cfg).eval()
    copy = build_encoder(tiny_cfg).eval()
    copy.load_state_dict(enc.state_dict())
    ids, mask = torch.tensor([[1, 5, 6]]), torch.ones(1, 3)
    assert torch.equal(enc(ids, mask), copy(ids, mask))

def test_encoder_parameter_count():
    assert sum(p.numel() for p in build_encoder(tiny_cfg).parameters()) == 2160

def test_bert_matches_hf():
    name = 'bert-base-uncased'
    tok = AutoTokenizer.from_pretrained(name)
    batch = tok(['a short text', 'a slightly longer text than that'],
                padding=True, return_tensors='pt')
    ours = build_encoder({'source': 'bert', 'pretrained_name': name, 'pooling_type': 'cls'}).eval()
    hf = AutoModel.from_pretrained(name).eval()

    with torch.no_grad():
        expected = hf(**batch).last_hidden_state
        got = ours.get_token_vectors(batch['input_ids'], batch['attention_mask'])

    real = batch['attention_mask'].bool()
    assert torch.allclose(got[real], expected[real], atol=1e-4)

def test_modernbert_encoder_shape():
    encoder = build_encoder({'source': 'hf', 'pretrained_name': 'answerdotai/ModernBERT-base',
                             'pooling_type': 'cls'}).eval()
    tokenizer = AutoTokenizer.from_pretrained(encoder.tokenizer_name)
    batch = tokenizer(['a short text', 'a slightly longer text than that'],
                      padding=True, return_tensors='pt')
    with torch.no_grad():
        output = encoder(batch['input_ids'], batch['attention_mask'])
    assert output.shape == (2, 768)
    assert encoder.tokenizer_name == 'answerdotai/ModernBERT-base'
