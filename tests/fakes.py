"""Small stand-ins so training code can be tested without a download."""
import torch
import torch.nn as nn


class FakeTokenizer:
    """Word-level stand-in with the same call signature as a Hugging Face tokenizer."""

    def __init__(self, vocab_size: int = 1000):
        self.vocab_size = vocab_size
        self.vocab = {}                                       # word -> id, filled on first sight

    def _id(self, word: str) -> int:
        if word not in self.vocab:
            self.vocab[word] = 2 + len(self.vocab) % (self.vocab_size - 2)   # 0 = [PAD], 1 = [CLS]
        return self.vocab[word]

    def __call__(self, texts, padding=True, truncation=True, max_length=64, return_tensors="pt"):
        ids = [[1] + [self._id(w) for w in t.lower().split()] for t in texts]
        if truncation:
            ids = [x[:max_length] for x in ids]
        width = max(len(x) for x in ids)                      # dynamic padding: longest in batch
        input_ids = torch.zeros(len(ids), width, dtype=torch.long)
        attention_mask = torch.zeros(len(ids), width, dtype=torch.long)
        for i, x in enumerate(ids):
            input_ids[i, :len(x)] = torch.tensor(x)
            attention_mask[i, :len(x)] = 1
        # Like BERT tokenizers, also return token_type_ids: our code must ignore them (rule 1).
        return {"input_ids": input_ids, "attention_mask": attention_mask,
                "token_type_ids": torch.zeros_like(input_ids)}


class FakeEncoder(nn.Module):
    """Same contract as BaseEncoder: forward(input_ids, attention_mask) -> batch x emb_dim."""

    def __init__(self, vocab_size: int = 1000, emb_dim: int = 32):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, emb_dim)
        self.proj = nn.Linear(emb_dim, emb_dim)
        self.emb_dim = emb_dim
        self.tokenizer_name = "fake"

    def forward(self, input_ids, attention_mask):
        x = self.emb(input_ids)
        m = attention_mask.unsqueeze(-1).float()
        return self.proj((x * m).sum(1) / m.sum(1).clamp(min=1))   # mean pooling over real tokens