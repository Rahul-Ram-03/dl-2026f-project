import torch
import torch.nn as nn
import torch.nn.functional as F
from math import sqrt
from transformers import AutoModel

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
    def __init__(self, n_layers: int, n_heads: int, emb_dim: int, hidden_dim: int, feed_forward_dim: int, pooling_type: str = "cls"):
        super().__init__(pooling_type)
        self.n_layers = n_layers
        self.n_heads = n_heads
        self.emb_dim = emb_dim
        self.hidden_dim = hidden_dim
        self.feed_forward_dim = feed_forward_dim
        self.setup_model()

    def setup_model(self):
        """
        Instantiate the model.
        """
        self.model = None
        raise NotImplementedError()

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


def build_encoder(model_cfg):
    if model_cfg['source'] == 'hf':
        return HFEncoder(model_cfg['pretrained_name'], model_cfg['pooling_type'])
    raise ValueError(f"Unsupported source: {model_cfg['source']}")