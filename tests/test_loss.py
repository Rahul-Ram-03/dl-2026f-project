import math

import torch

from src.training.loss import DPRLoss


def test_random_embeddings_give_about_ln_b():
    # C2: tiny random vectors give scores near 0, a near-uniform softmax and a loss near ln(B).
    torch.manual_seed(0)
    B = 32
    loss = DPRLoss()(torch.randn(B, 64) * 1e-3, torch.randn(B, 64) * 1e-3)
    assert abs(loss.item() - math.log(B)) < 1e-2


def test_perfect_pairs_give_loss_near_zero():
    q = torch.eye(8) * 10
    assert DPRLoss()(q, q.clone()).item() < 1e-3


def test_returns_scalar_and_gradients_reach_both_inputs():
    q = torch.randn(4, 8, requires_grad=True)
    d = torch.randn(4, 8, requires_grad=True)
    loss = DPRLoss()(q, d)
    assert loss.dim() == 0
    loss.backward()
    assert q.grad.abs().sum() > 0 and d.grad.abs().sum() > 0


def test_uses_inner_product_not_cosine():
    # Scaling the documents must change the loss. With cosine similarity it would not.
    torch.manual_seed(0)
    q, d = torch.randn(4, 8), torch.randn(4, 8)
    assert not torch.isclose(DPRLoss()(q, d), DPRLoss()(q, 3 * d))


def test_false_negative_mask_removes_negative():
    q = torch.tensor([[1.0, 0.0], [0.0, 1.0]])
    d = torch.tensor([[1.0, 0.0], [1.0, 0.0]])   # document 1 matches query 0 as well
    mask = torch.tensor([[False, True], [False, False]])
    assert DPRLoss()(q, d, mask) < DPRLoss()(q, d)
    # The diagonal is never masked, even if it is set to True by mistake.
    assert torch.isfinite(DPRLoss()(q, d, torch.ones(2, 2, dtype=torch.bool)))