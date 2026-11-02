import torch
from src.retrievers.models.encoder import pool

x = torch.tensor([[[2., 4.], [4., 8.], [9., 9.]]])   # shape (1, 3, 2)
mask = torch.tensor([[1, 1, 0]])                     # shape (1, 3)

def test_cls():
    assert pool(x, mask, 'cls').tolist() == [[2., 4.]]