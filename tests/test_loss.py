"""Gradient-level tests for LogitAdjustedFocalLoss (guide step 4)."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.losses import LogitAdjustedFocalLoss  # noqa: E402


def test_binary_gradient_matches_analytic_value() -> None:
    # Equal adjusted logits, gamma = 1.5: true gradient on the target logit is -0.360575.
    # The old detached focal weight gave -0.176777.
    criterion = LogitAdjustedFocalLoss([5, 5], tau=1, gamma=1.5).double()
    x = torch.zeros((1, 2), dtype=torch.double, requires_grad=True)
    y = torch.tensor([0])
    (grad,) = torch.autograd.grad(criterion(x, y), x)
    assert abs(grad[0, 0].item() + 0.36057509719698955) < 1e-8


def test_gradcheck_binary_and_multiclass() -> None:
    criterion = LogitAdjustedFocalLoss([5, 5], tau=1, gamma=1.5).double()
    x = torch.zeros((1, 2), dtype=torch.double, requires_grad=True)
    y = torch.tensor([0])
    assert torch.autograd.gradcheck(lambda t: criterion(t, y), (x,))

    torch.manual_seed(17)
    z = torch.randn(4, 3, dtype=torch.double, requires_grad=True)
    labels = torch.tensor([0, 2, 1, 2])
    criterion = LogitAdjustedFocalLoss([3, 15, 40], tau=1, gamma=1.5).double()
    assert torch.autograd.gradcheck(lambda t: criterion(t, labels), (z,))


def _forward_and_grad(fn, z: torch.Tensor, y: torch.Tensor):
    z = z.clone().requires_grad_(True)
    loss = fn(z, y)
    (g,) = torch.autograd.grad(loss, z)
    return loss.detach(), g


def test_gamma0_tau0_equals_ce() -> None:
    torch.manual_seed(0)
    z = torch.randn(6, 7, dtype=torch.double)
    y = torch.randint(0, 7, (6,))
    crit = LogitAdjustedFocalLoss([10, 20, 30, 5, 50, 300, 7], tau=0, gamma=0).double()
    l1, g1 = _forward_and_grad(crit, z, y)
    l2, g2 = _forward_and_grad(lambda t, yy: F.cross_entropy(t, yy), z, y)
    assert torch.allclose(l1, l2) and torch.allclose(g1, g2)


def test_gamma0_tau1_equals_prior_adjusted_ce() -> None:
    torch.manual_seed(1)
    counts = torch.tensor([10.0, 20, 30, 5, 50, 300, 7], dtype=torch.double)
    z = torch.randn(6, 7, dtype=torch.double)
    y = torch.randint(0, 7, (6,))
    crit = LogitAdjustedFocalLoss(counts.tolist(), tau=1, gamma=0).double()
    prior = torch.log(counts / counts.sum())
    l1, g1 = _forward_and_grad(crit, z, y)
    l2, g2 = _forward_and_grad(lambda t, yy: F.cross_entropy(t + prior, yy), z, y)
    assert torch.allclose(l1, l2) and torch.allclose(g1, g2)


def test_negative_gamma_rejected() -> None:
    with pytest.raises(ValueError):
        LogitAdjustedFocalLoss([1, 1], gamma=-0.5)


def test_half_precision_inputs_finite() -> None:
    crit = LogitAdjustedFocalLoss([3, 15, 40], tau=1, gamma=1.5)
    z = (torch.randn(8, 3) * 4).to(torch.bfloat16).requires_grad_(True)
    y = torch.randint(0, 3, (8,))
    loss = crit(z, y)
    loss.backward()
    assert loss.dtype == torch.float32
    assert torch.isfinite(loss) and torch.isfinite(z.grad.float()).all()

