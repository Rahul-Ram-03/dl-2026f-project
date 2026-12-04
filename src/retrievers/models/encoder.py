import torch
import torch.nn as nn
import torch.nn.functional as F
from math import sqrt
from transformers import AutoModel

BERT_RENAMES = [
    ('embeddings.LayerNorm.', 'embeddings.norm.'),
    ('encoder.layer.', 'layers.'),
    ('attention.self.', 'attention.'),
    ('attention.output.dense.', 'attention.output.'),
    ('attention.output.LayerNorm.', 'attention_norm.'),
    ('intermediate.dense.', 'ff_in.'),
    ('output.dense.', 'ff_out.'),
    ('output.LayerNorm.', 'ff_norm.'),
]

def rename_bert_key(name):
    for old, new in BERT_RENAMES:
        name = name.replace(old, new)
    return name

def pool(x, attention_mask, pooling_type: str = "cls"):
    """
    Given a batch_size x sequence_length x emb_dim tensor, pool the input along the sequence_length dimension 
    Returns: A pooled vector of shape batch_size x emb_dim
    """
    if pooling_type == 'cls':
        return x[:, 0]
    
    elif pooling_type == 'max':
        attention_mask = attention_mask.unsqueeze(-1)
        masked_filled_x = x.masked_fill(attention_mask == 0, float('-inf'))
        return masked_filled_x.max(dim=1).values
    
    elif pooling_type == 'mean':
        attention_mask = attention_mask.unsqueeze(-1)
        masked_filled_x = x.masked_fill(attention_mask == 0, 0)
        return masked_filled_x.sum(dim=1) / attention_mask.sum(dim=1).clamp(min=1)
    
    else:
        raise ValueError(f"Invalid pooling type: {pooling_type}")

def attention(q: torch.tensor, k: torch.tensor, v: torch.tensor, attention_mask: torch.tensor, dropout: nn.Dropout = None) -> tuple[torch.tensor, torch.tensor]:
    """
    Scaled dot-product attention. Given queries, keys, and values, and an attention mask, returns the outputs and attention weights.
    """
    dk = q.shape[-1]
    scores = q @ k.transpose(-2, -1) / sqrt(dk)
    attention_mask = attention_mask.reshape(scores.shape[0], 1, 1, scores.shape[-1])
    scores = scores.masked_fill(attention_mask == 0, float('-inf'))
    attention_weights = F.softmax(scores, dim=-1)

    used_weights = attention_weights
    if dropout is not None:
        used_weights = dropout(attention_weights)
    
    outputs = used_weights @ v
    return outputs, attention_weights

class MultiHeadAttention(nn.Module):
    def __init__(self, n_heads: int, emb_dim: int, hidden_dim: int, dropout: float = 0.1):
        super().__init__()

        if n_heads * hidden_dim != emb_dim:
            raise ValueError(f"n_heads * hidden_dim must be equal to emb_dim: {n_heads} * {hidden_dim} != {emb_dim}")
        
        self.n_heads = n_heads
        self.hidden_dim = hidden_dim

        self.query = nn.Linear(emb_dim, emb_dim)
        self.key = nn.Linear(emb_dim, emb_dim)
        self.value = nn.Linear(emb_dim, emb_dim)
        self.output = nn.Linear(emb_dim, emb_dim)

        self.dropout = nn.Dropout(dropout)
        self.attention_weights = None
    
    def forward(self, x, attention_mask):
        B, T, emb_dim = x.shape

        q = self.query(x).view(B, T, self.n_heads, self.hidden_dim).transpose(1, 2)
        k = self.key(x).view(B, T, self.n_heads, self.hidden_dim).transpose(1, 2)
        v = self.value(x).view(B, T, self.n_heads, self.hidden_dim).transpose(1, 2)

        outputs, weights = attention(q, k, v, attention_mask, dropout=self.dropout)
        self.attention_weights = weights.detach()

        outputs = outputs.transpose(1, 2).reshape(B, T, emb_dim)
        return self.output(outputs)

class TransformerBlock(nn.Module):
    def __init__(self, emb_dim: int, hidden_dim: int, n_heads: int, feed_forward_dim: int, dropout: float = 0.1):
        super().__init__()
        self.attention = MultiHeadAttention(n_heads=n_heads, emb_dim=emb_dim, hidden_dim=hidden_dim, dropout=dropout)
        self.attention_norm = nn.LayerNorm(emb_dim, eps=1e-12)

        self.ff_in = nn.Linear(emb_dim, feed_forward_dim)
        self.ff_out = nn.Linear(feed_forward_dim, emb_dim)
        self.ff_norm = nn.LayerNorm(emb_dim, eps=1e-12)
        self.dropout = nn.Dropout(dropout)
    
    def forward(self, x, attention_mask):
        h = self.attention_norm(x + self.dropout(self.attention(x, attention_mask)))
        ff = self.ff_out(F.gelu(self.ff_in(h)))
        return self.ff_norm(h + self.dropout(ff))

class Embeddings(nn.Module):
    def __init__(self, vocab_size: int, max_len: int, emb_dim: int, dropout: float = 0.1, type_vocab_size: int = 2):
        super().__init__()
        self.max_len = max_len
        self.word_embeddings = nn.Embedding(vocab_size, emb_dim, padding_idx=0)
        self.position_embeddings = nn.Embedding(max_len, emb_dim)
        self.token_type_embeddings = nn.Embedding(type_vocab_size, emb_dim)
        self.norm = nn.LayerNorm(emb_dim, eps=1e-12)
        self.dropout = nn.Dropout(dropout)

    def forward(self, input_ids):
        B, T = input_ids.shape
        if T > self.max_len:
            raise ValueError(f"Sequence length {T} is longer than max_len {self.max_len}")

        positions = torch.arange(T, device=input_ids.device)
        token_types = torch.zeros_like(input_ids)

        x = self.word_embeddings(input_ids) + self.position_embeddings(positions) + self.token_type_embeddings(token_types)
        return self.dropout(self.norm(x))

class BaseEncoder(nn.Module):
    def __init__(self, pooling_type: str = "cls"):
        super().__init__()
        self.pooling_type = pooling_type
        
    def get_token_vectors(self, input_ids: torch.tensor, attention_mask: torch.tensor) -> torch.tensor:
        """
        Get the token vectors for the input ids
        """
        raise NotImplementedError()
    
    def forward(self, input_ids: torch.tensor, attention_mask: torch.tensor) -> torch.tensor:
        """
        Run a forward pass on the model
        """
        token_vectors = self.get_token_vectors(input_ids, attention_mask)
        return pool(token_vectors, attention_mask, self.pooling_type)

class TransformerEncoder(BaseEncoder):
    def __init__(self, n_layers: int, n_heads: int, emb_dim: int, hidden_dim: int, feed_forward_dim: int,
                 pooling_type: str = "cls", vocab_size: int = 30522, max_len: int = 512, dropout: float = 0.1):
        super().__init__(pooling_type)
        self.n_layers = n_layers
        self.n_heads = n_heads
        self.emb_dim = emb_dim
        self.hidden_dim = hidden_dim
        self.feed_forward_dim = feed_forward_dim
        self.tokenizer_name = "bert-base-uncased"

        self.embeddings = Embeddings(vocab_size=vocab_size, max_len=max_len, emb_dim=emb_dim, dropout=dropout)
        self.layers = nn.ModuleList([
            TransformerBlock(emb_dim=emb_dim, hidden_dim=hidden_dim, n_heads=n_heads,
                             feed_forward_dim=feed_forward_dim, dropout=dropout)
            for _ in range(n_layers)
        ])
        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(module):
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
        if isinstance(module, nn.Linear) and module.bias is not None:
            nn.init.zeros_(module.bias)
        if isinstance(module, nn.Embedding) and module.padding_idx is not None:
            with torch.no_grad():
                module.weight[module.padding_idx].zero_()

    def get_token_vectors(self, input_ids, attention_mask):
        x = self.embeddings(input_ids)
        for layer in self.layers:
            x = layer(x, attention_mask)
        return x

    def get_attention_maps(self):
        return [layer.attention.attention_weights for layer in self.layers]

class HFEncoder(BaseEncoder):
    def __init__(self, model_name: str, pooling_type: str = "cls"):
        super().__init__(pooling_type)
        self.tokenizer_name = model_name
        self.setup_model()
        self.emb_dim = self.model.config.hidden_size

    def setup_model(self):
        self.model = AutoModel.from_pretrained(self.tokenizer_name)

    def get_token_vectors(self, input_ids: torch.tensor, attention_mask: torch.tensor) -> torch.tensor:
        """
        Get the token vectors for the input ids
        """
        return self.model(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state


def build_bert_encoder(model_name, pooling_type):
    hf = AutoModel.from_pretrained(model_name)
    c = hf.config
    encoder = TransformerEncoder(
        n_layers=c.num_hidden_layers, n_heads=c.num_attention_heads,
        emb_dim=c.hidden_size, hidden_dim=c.hidden_size // c.num_attention_heads,
        feed_forward_dim=c.intermediate_size, pooling_type=pooling_type,
        vocab_size=c.vocab_size, max_len=c.max_position_embeddings,
        dropout=c.hidden_dropout_prob)

    weights = {}
    for name, tensor in hf.state_dict().items():
        if name.startswith('pooler.') or name.endswith('_ids'):
            continue
        weights[rename_bert_key(name)] = tensor

    encoder.load_state_dict(weights, strict=True)
    encoder.tokenizer_name = model_name
    return encoder


def build_encoder(model_cfg):
    if model_cfg['source'] == 'hf':
        return HFEncoder(model_cfg['pretrained_name'], model_cfg['pooling_type'])

    if model_cfg['source'] == 'scratch':
        return TransformerEncoder(
            n_layers=model_cfg['n_layers'], n_heads=model_cfg['n_heads'], emb_dim=model_cfg['emb_dim'],
            hidden_dim=model_cfg['hidden_dim'], feed_forward_dim=model_cfg['feed_forward_dim'],
            pooling_type=model_cfg['pooling_type'], vocab_size=model_cfg['vocab_size'],
            max_len=model_cfg['max_len'], dropout=model_cfg['dropout'])
    
    if model_cfg['source'] == 'bert':
        return build_bert_encoder(model_cfg['pretrained_name'], model_cfg['pooling_type'])
            
    raise ValueError(f"Unsupported source: {model_cfg['source']}")