"""Model architectures for HAM10000 baselines, proposed gated fusion, and ablations."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import timm
import torch
import torch.nn as nn


FieldBlocks = tuple[tuple[int, int], tuple[int, int], tuple[int, int]]

# Six partial-drop patterns over (age, sex, localization): drop one or two fields,
# never zero and never all three (all-three is handled by the drop-all branch).
_PARTIAL_DROP_PATTERNS = torch.tensor(
    [
        [1, 0, 0],
        [0, 1, 0],
        [0, 0, 1],
        [1, 1, 0],
        [1, 0, 1],
        [0, 1, 1],
    ],
    dtype=torch.bool,
)


def default_field_blocks(meta_dim: int, num_sex: int = 3) -> FieldBlocks:
    """Legacy HAM10000 layout: [age_z, age_missing] + sex one-hot + loc one-hot."""
    return ((0, 2), (2, 2 + num_sex), (2 + num_sex, int(meta_dim)))


def apply_field_mask(
    meta: torch.Tensor,
    presence: torch.Tensor,
    drop_fields: torch.Tensor,
    unknown_vector: torch.Tensor,
    blocks: FieldBlocks,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Remove whole field blocks: copy the unknown encoding and clear presence bits.

    drop_fields[b, j] is True when field j (age, sex, loc) must be removed for row b.
    Effective presence is m' = m * (1 - d); a naturally missing field never comes back.
    Inputs are not modified in place.
    """
    masked = meta.clone()
    flags = presence.clone()
    neutral = unknown_vector.to(device=meta.device, dtype=meta.dtype)
    for field_idx, (start, stop) in enumerate(blocks):
        rows = drop_fields[:, field_idx].bool()
        if torch.any(rows):
            masked[rows, start:stop] = neutral[start:stop]
            flags[rows, field_idx] = 0.0
    return masked, flags


def sample_modality_dropout(
    bsz: int,
    modality_dropout_p: float,
    device: torch.device,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Sample a (bsz, 3) boolean drop matrix d.

    With prob p a row is dropped; half of dropped rows lose all three fields,
    the other half lose one or two fields drawn uniformly from six patterns.
    """
    drop = torch.zeros((bsz, 3), dtype=torch.bool, device=device)
    if modality_dropout_p <= 0.0 or bsz == 0:
        return drop
    r = torch.rand((bsz, 2), device=device, generator=generator)
    drop_sample = r[:, 0] < modality_dropout_p
    drop_all = drop_sample & (r[:, 1] < 0.5)
    partial = drop_sample & ~drop_all
    drop[drop_all] = True
    n_partial = int(partial.sum().item())
    if n_partial > 0:
        idx = torch.randint(
            0, _PARTIAL_DROP_PATTERNS.size(0), (n_partial,), device=device, generator=generator
        )
        drop[partial] = _PARTIAL_DROP_PATTERNS.to(device)[idx]
    return drop


def _apply_modality_dropout(
    meta: torch.Tensor,
    meta_mask: torch.Tensor,
    unknown_meta_vec: torch.Tensor,
    modality_dropout_p: float,
    is_training: bool,
    blocks: FieldBlocks,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Training-time metadata dropout that truly removes whole field blocks."""
    if not is_training or modality_dropout_p <= 0.0:
        return meta, meta_mask
    drop = sample_modality_dropout(meta.size(0), modality_dropout_p, meta.device)
    if not torch.any(drop):
        return meta, meta_mask
    return apply_field_mask(meta, meta_mask, drop, unknown_meta_vec, blocks)


GATE_VARIANTS = ("full", "mask_only", "fixed")


def normalized_entropy(vis_logits: torch.Tensor) -> torch.Tensor:
    """u = H(softmax(z_v)) / log C in [0, 1], computed in FP32 on detached logits."""
    probs = torch.softmax(vis_logits.detach().float(), dim=1)
    entropy = -(probs * torch.log(probs.clamp_min(1e-12))).sum(dim=1, keepdim=True)
    return entropy / math.log(max(2, vis_logits.size(1)))


def fuse_logits_variant(
    vis_logits: torch.Tensor,
    meta_logits: torch.Tensor,
    meta_mask: torch.Tensor,
    gate_w_u: torch.Tensor,
    gate_w_mask: torch.Tensor,
    gate_bias: torch.Tensor,
    raw_alpha: torch.Tensor,
    variant: str = "full",
    u_override: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Shared fusion rule for V/F/M/U comparisons on the same frozen logits.

    u_override allows permutation controls (shuffle u within a mask group).
    """
    z_v = vis_logits.detach()
    z_m = meta_logits.detach()
    mask = meta_mask.to(dtype=z_v.dtype)
    has_any_meta = (mask.sum(dim=1, keepdim=True) > 0.0).to(dtype=z_v.dtype)
    alpha = torch.sigmoid(raw_alpha)
    if variant == "fixed":
        eff_gate = alpha * has_any_meta
    elif variant in ("full", "mask_only"):
        gate_logit = (mask * gate_w_mask).sum(dim=1, keepdim=True) + gate_bias
        if variant == "full":
            u = normalized_entropy(z_v) if u_override is None else u_override
            gate_logit = gate_logit + gate_w_u * u.to(dtype=z_v.dtype)
        eff_gate = alpha * torch.sigmoid(gate_logit) * has_any_meta
    else:
        raise ValueError(f"Unknown fusion variant: {variant}")
    # Multiplying by an exact zero keeps z_full == z_v bit-for-bit when m = 000.
    fused = torch.where(has_any_meta > 0, z_v + eff_gate * z_m, z_v)
    return fused, eff_gate


class ImageOnlyNet(nn.Module):
    """Image-only classifier wrapping a timm backbone (Baselines B1 & B2)."""

    def __init__(
        self,
        backbone: str = "convnext_tiny",
        num_classes: int = 7,
        pretrained: bool = True,
        drop_rate: float = 0.2,
    ) -> None:
        super().__init__()
        self.backbone = timm.create_model(
            backbone,
            pretrained=pretrained,
            num_classes=num_classes,
            drop_rate=drop_rate,
        )

    def forward(
        self,
        image: torch.Tensor,
        meta: torch.Tensor | None = None,
        meta_mask: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        logits = self.backbone(image)
        return {"logits": logits}


class NaiveConcatFusionNet(nn.Module):
    """Late concatenation fusion of visual backbone features and metadata MLP (Baseline B3)."""

    def __init__(
        self,
        backbone: str = "convnext_tiny",
        meta_dim: int = 20,
        meta_hidden: int = 64,
        num_classes: int = 7,
        pretrained: bool = True,
        drop_rate: float = 0.2,
    ) -> None:
        super().__init__()
        self.visual_encoder = timm.create_model(
            backbone,
            pretrained=pretrained,
            num_classes=0,
        )
        feat_dim = int(self.visual_encoder.num_features)

        self.meta_mlp = nn.Sequential(
            nn.Linear(meta_dim, meta_hidden),
            nn.LayerNorm(meta_hidden),
            nn.GELU(),
            nn.Dropout(drop_rate),
            nn.Linear(meta_hidden, meta_hidden),
            nn.LayerNorm(meta_hidden),
            nn.GELU(),
        )
        self.classifier = nn.Sequential(
            nn.Dropout(drop_rate),
            nn.Linear(feat_dim + meta_hidden, num_classes),
        )

    def forward(
        self,
        image: torch.Tensor,
        meta: torch.Tensor,
        meta_mask: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        v = self.visual_encoder(image)
        m = self.meta_mlp(meta)
        logits = self.classifier(torch.cat([v, m], dim=1))
        return {"logits": logits}


class ReliabilityGatedFusionNet(nn.Module):
    """Proposed Reliability-Aware Metadata-Guided FiLM Fusion with Modality Dropout (P1 & A1-A3)."""

    def __init__(
        self,
        backbone: str = "convnext_tiny",
        meta_dim: int = 20,
        meta_hidden: int = 64,
        num_classes: int = 7,
        pretrained: bool = True,
        drop_rate: float = 0.2,
        modality_dropout_p: float = 0.3,
        use_reliability_gate: bool = True,
        aux_visual_weight: float = 0.3,
        unknown_meta_vec: np.ndarray | None = None,
        meta_blocks: FieldBlocks | None = None,
    ) -> None:
        super().__init__()
        self.meta_blocks = meta_blocks or default_field_blocks(meta_dim)
        self.visual_encoder = timm.create_model(
            backbone,
            pretrained=pretrained,
            num_classes=0,
        )
        feat_dim = int(self.visual_encoder.num_features)
        self.feat_dim = feat_dim
        self.modality_dropout_p = float(modality_dropout_p)
        self.use_reliability_gate = bool(use_reliability_gate)
        self.aux_visual_weight = float(aux_visual_weight)

        if unknown_meta_vec is None:
            unk_tensor = torch.zeros(meta_dim, dtype=torch.float32)
        else:
            unk_tensor = torch.as_tensor(unknown_meta_vec, dtype=torch.float32).clone()
        self.register_buffer("unknown_meta_vec", unk_tensor)

        self.meta_encoder = nn.Sequential(
            nn.Linear(meta_dim + 3, meta_hidden),
            nn.LayerNorm(meta_hidden),
            nn.GELU(),
            nn.Dropout(drop_rate),
            nn.Linear(meta_hidden, meta_hidden),
            nn.LayerNorm(meta_hidden),
            nn.GELU(),
        )
        self.film_proj = nn.Linear(meta_hidden, 2 * feat_dim)

        if self.use_reliability_gate:
            gate_hidden = max(32, feat_dim // 4)
            self.gate_net = nn.Sequential(
                nn.Linear(feat_dim + meta_hidden + 3, gate_hidden),
                nn.GELU(),
                nn.Linear(gate_hidden, feat_dim),
                nn.Sigmoid(),
            )
        else:
            self.gate_net = None

        self.classifier = nn.Sequential(
            nn.Dropout(drop_rate),
            nn.Linear(feat_dim, num_classes),
        )
        self.aux_visual_head = (
            nn.Linear(feat_dim, num_classes) if self.aux_visual_weight > 0.0 else None
        )

    def _apply_modality_dropout(
        self, meta: torch.Tensor, meta_mask: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return _apply_modality_dropout(
            meta=meta,
            meta_mask=meta_mask,
            unknown_meta_vec=self.unknown_meta_vec,
            modality_dropout_p=self.modality_dropout_p,
            is_training=self.training,
            blocks=self.meta_blocks,
        )

    def forward(
        self,
        image: torch.Tensor,
        meta: torch.Tensor,
        meta_mask: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        if meta_mask is None:
            meta_mask = torch.ones((meta.size(0), 3), device=meta.device, dtype=meta.dtype)

        v = self.visual_encoder(image)
        meta_in, mask_in = self._apply_modality_dropout(meta, meta_mask)

        m = self.meta_encoder(torch.cat([meta_in, mask_in], dim=1))
        gamma_beta = self.film_proj(m)
        gamma, beta = torch.chunk(gamma_beta, 2, dim=1)
        v_mod = v * (1.0 + torch.tanh(gamma)) + beta

        if self.use_reliability_gate and self.gate_net is not None:
            g = self.gate_net(torch.cat([v, m, mask_in], dim=1))
            has_any_meta = (mask_in.sum(dim=1, keepdim=True) > 0.0).to(dtype=g.dtype)
            g = g * has_any_meta
            v_fused = v + g * (v_mod - v)
            gate_mean = g.mean()
        else:
            v_fused = v_mod
            gate_mean = torch.ones((), device=v.device, dtype=v.dtype)

        logits = self.classifier(v_fused)
        out: dict[str, torch.Tensor] = {
            "logits": logits,
            "gate_mean": gate_mean,
        }
        if self.aux_visual_head is not None:
            out["aux_logits"] = self.aux_visual_head(v)
        return out


class DecoupledUncertaintyGatedNet(nn.Module):
    """V2 Proposed: Decoupled Uncertainty-Gated Clinical Prior Fusion (P2)."""

    def __init__(
        self,
        backbone: str = "convnext_tiny",
        meta_dim: int = 20,
        meta_hidden: int = 32,
        meta_drop: float = 0.4,
        num_classes: int = 7,
        pretrained: bool = True,
        drop_rate: float = 0.2,
        modality_dropout_p: float = 0.3,
        unknown_meta_vec: np.ndarray | None = None,
        meta_blocks: FieldBlocks | None = None,
        gate_variant: str = "full",
    ) -> None:
        super().__init__()
        if gate_variant not in GATE_VARIANTS:
            raise ValueError(f"gate_variant must be one of {GATE_VARIANTS}, got {gate_variant!r}")
        self.gate_variant = gate_variant
        self.meta_blocks = meta_blocks or default_field_blocks(meta_dim)
        self.num_classes = int(num_classes)
        self.modality_dropout_p = float(modality_dropout_p)

        self.visual_encoder = timm.create_model(
            backbone,
            pretrained=pretrained,
            num_classes=self.num_classes,
            drop_rate=drop_rate,
        )

        if unknown_meta_vec is None:
            unk_tensor = torch.zeros(meta_dim, dtype=torch.float32)
        else:
            unk_tensor = torch.as_tensor(unknown_meta_vec, dtype=torch.float32).clone()
        self.register_buffer("unknown_meta_vec", unk_tensor)

        self.meta_prior_net = nn.Sequential(
            nn.Linear(meta_dim + 3, meta_hidden),
            nn.LayerNorm(meta_hidden),
            nn.GELU(),
            nn.Dropout(meta_drop),
            nn.Linear(meta_hidden, meta_hidden),
            nn.LayerNorm(meta_hidden),
            nn.GELU(),
            nn.Dropout(meta_drop),
            nn.Linear(meta_hidden, self.num_classes),
        )

        # 6 scalar calibration parameters for uncertainty-aware residual fusion.
        self.gate_w_u = nn.Parameter(torch.tensor(2.0))
        self.gate_w_mask = nn.Parameter(torch.full((3,), 0.3))
        self.gate_bias = nn.Parameter(torch.tensor(-2.0))
        self.raw_alpha = nn.Parameter(torch.tensor(-1.0))

    def fuse_logits(
        self,
        vis_logits: torch.Tensor,
        meta_logits: torch.Tensor,
        meta_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """z_full = z_v + alpha * g * z_m with g = h(m) * sigmoid(b + w_u*u + w_m^T m).

        gate_variant:
          "full"      (U) entropy + mask conditioned gate.
          "mask_only" (M) same formula with w_u fixed to 0.
          "fixed"     (F) one global coefficient: z_v + h(m) * alpha * z_m.
        When no field is present (m = 000), h(m) = 0 and z_full == z_v exactly.
        """
        return fuse_logits_variant(
            vis_logits,
            meta_logits,
            meta_mask,
            gate_w_u=self.gate_w_u,
            gate_w_mask=self.gate_w_mask,
            gate_bias=self.gate_bias,
            raw_alpha=self.raw_alpha,
            variant=self.gate_variant,
        )

    def forward(
        self,
        image: torch.Tensor,
        meta: torch.Tensor,
        meta_mask: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        if meta_mask is None:
            meta_mask = torch.ones((meta.size(0), 3), device=meta.device, dtype=meta.dtype)

        vis_logits = self.visual_encoder(image)
        meta_in, mask_in = _apply_modality_dropout(
            meta=meta,
            meta_mask=meta_mask,
            unknown_meta_vec=self.unknown_meta_vec,
            modality_dropout_p=self.modality_dropout_p,
            is_training=self.training,
            blocks=self.meta_blocks,
        )
        meta_logits = self.meta_prior_net(torch.cat([meta_in, mask_in], dim=1))
        fused_logits, eff_gate = self.fuse_logits(vis_logits, meta_logits, mask_in)
        return {
            "logits": fused_logits,
            "vis_logits": vis_logits,
            "meta_logits": meta_logits,
            "gate_mean": eff_gate.mean(),
        }


def build_model(
    model_cfg: dict[str, Any],
    meta_dim: int,
    unknown_meta_vec: np.ndarray | None = None,
    meta_blocks: FieldBlocks | None = None,
) -> nn.Module:
    """Instantiate model architecture from config.

    meta_blocks should come from MetadataProcessor.field_blocks so that field
    masking never relies on a hard-coded vocabulary size.
    """
    arch = str(model_cfg.get("arch", "image_only")).lower()
    backbone = str(model_cfg.get("backbone", "convnext_tiny"))
    num_classes = int(model_cfg.get("num_classes", 7))
    pretrained = bool(model_cfg.get("pretrained", True))
    drop_rate = float(model_cfg.get("drop_rate", 0.2))

    if arch == "image_only":
        return ImageOnlyNet(
            backbone=backbone,
            num_classes=num_classes,
            pretrained=pretrained,
            drop_rate=drop_rate,
        )

    if arch == "naive_concat":
        return NaiveConcatFusionNet(
            backbone=backbone,
            meta_dim=meta_dim,
            meta_hidden=int(model_cfg.get("meta_hidden", 64)),
            num_classes=num_classes,
            pretrained=pretrained,
            drop_rate=drop_rate,
        )

    if arch == "reliability_gated":
        return ReliabilityGatedFusionNet(
            backbone=backbone,
            meta_dim=meta_dim,
            meta_hidden=int(model_cfg.get("meta_hidden", 64)),
            num_classes=num_classes,
            pretrained=pretrained,
            drop_rate=drop_rate,
            modality_dropout_p=float(model_cfg.get("modality_dropout_p", 0.3)),
            use_reliability_gate=bool(model_cfg.get("use_reliability_gate", True)),
            aux_visual_weight=float(model_cfg.get("aux_visual_weight", 0.3)),
            unknown_meta_vec=unknown_meta_vec,
            meta_blocks=meta_blocks,
        )

    if arch == "decoupled_ugf":
        return DecoupledUncertaintyGatedNet(
            backbone=backbone,
            meta_dim=meta_dim,
            meta_hidden=int(model_cfg.get("meta_hidden", 32)),
            meta_drop=float(model_cfg.get("meta_drop", 0.4)),
            num_classes=num_classes,
            pretrained=pretrained,
            drop_rate=drop_rate,
            modality_dropout_p=float(model_cfg.get("modality_dropout_p", 0.3)),
            unknown_meta_vec=unknown_meta_vec,
            meta_blocks=meta_blocks,
            gate_variant=str(model_cfg.get("gate_variant", "full")),
        )

    raise ValueError(f"Unsupported model arch: {arch}")
