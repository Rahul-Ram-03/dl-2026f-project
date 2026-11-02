import torch
import torch.nn as nn
import torch.nn.functional as F
from math import sqrt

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
class TransformerEncoder(nn.Module):
    def __init__(self, n_layers: int, n_heads: int, emb_dim: int, hidden_dim: int, feed_forward_dim: int, pooling_type: str = "cls"):
        self.n_layers = n_layers
        self.n_heads = n_heads
        self.emb_dim =    emb_dim
        self.hidden_dim = hidden_dim
        self.feed_forward_dim = feed_forward_dim
        self.setup_model()
        self.pooling_type = pooling_type

    def setup_model(self):
        """
        Instantiate the model.
        """
        self.model = None
        raise NotImplementedError()

    def forward(self, x: torch.tensor) -> torch.tensor:
        """
        Run a forward pass on the model
        """
        raise NotImplementedError()