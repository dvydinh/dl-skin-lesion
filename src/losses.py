"""Loss functions for imbalanced skin lesion classification."""

from __future__ import annotations

from typing import Any, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F


class LogitAdjustedFocalLoss(nn.Module):
    """Logit-Adjusted Cross-Entropy combined with Focal modulation for long-tail classes."""

    def __init__(
        self,
        class_counts: Sequence[int],
        tau: float = 1.0,
        gamma: float = 1.5,
        label_smoothing: float = 0.0,
    ) -> None:
        super().__init__()
        if float(gamma) < 0.0:
            raise ValueError(f"gamma must be >= 0, got {gamma}")
        counts = torch.as_tensor(class_counts, dtype=torch.float32)
        priors = counts / counts.sum().clamp_min(1.0)
        logit_adj = float(tau) * torch.log(priors.clamp_min(1e-12))
        self.register_buffer("logit_adj", logit_adj)
        self.gamma = float(gamma)
        self.label_smoothing = float(label_smoothing)

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        return self.per_sample(logits, targets).mean()

    def per_sample(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """L = -(1 - q_y)^gamma * log q_y with q = softmax(z + tau * log pi).

        The focal weight is NOT detached: gradients flow through (1 - q_y)^gamma.
        The prior adjustment is applied only inside the loss; fusion and prediction
        use the raw branch logits. Half-precision inputs are upcast to FP32.
        """
        z = logits.float() if logits.dtype in (torch.float16, torch.bfloat16) else logits
        a = z + self.logit_adj.to(dtype=z.dtype)
        log_q = F.log_softmax(a, dim=1)
        log_pt = log_q.gather(1, targets[:, None]).squeeze(1)
        ce = F.cross_entropy(
            a,
            targets,
            reduction="none",
            label_smoothing=self.label_smoothing,
        )
        if self.gamma == 0.0:
            return ce
        weight = (-torch.expm1(log_pt)).clamp_min(0.0).pow(self.gamma)
        return weight * ce


def per_sample_loss(criterion: nn.Module, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    """Unreduced loss for any criterion produced by build_loss."""
    if isinstance(criterion, LogitAdjustedFocalLoss):
        return criterion.per_sample(logits, targets)
    if isinstance(criterion, nn.CrossEntropyLoss):
        weight = criterion.weight.to(logits) if criterion.weight is not None else None
        return F.cross_entropy(
            logits, targets, weight=weight, reduction="none", label_smoothing=criterion.label_smoothing
        )
    raise TypeError(f"Unsupported criterion: {type(criterion).__name__}")


def build_loss(loss_cfg: dict[str, Any], train_class_counts: Sequence[int]) -> nn.Module:
    """Build classification loss from config and train-only class counts."""
    name = str(loss_cfg.get("name", "ce")).lower()
    label_smoothing = float(loss_cfg.get("label_smoothing", 0.0))

    if name == "ce":
        return nn.CrossEntropyLoss(label_smoothing=label_smoothing)

    if name == "weighted_ce":
        counts = torch.as_tensor(train_class_counts, dtype=torch.float32).clamp_min(1.0)
        weights = counts.sum() / (len(counts) * counts)
        weights = weights / weights.mean()
        return nn.CrossEntropyLoss(weight=weights, label_smoothing=label_smoothing)

    if name == "logit_adjusted_focal":
        return LogitAdjustedFocalLoss(
            class_counts=train_class_counts,
            tau=float(loss_cfg.get("tau", 1.0)),
            gamma=float(loss_cfg.get("gamma", 1.5)),
            label_smoothing=label_smoothing,
        )

    raise ValueError(f"Unsupported loss name: {name}")
