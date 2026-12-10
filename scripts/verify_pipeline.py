"""Fast unit verification for MetadataProcessor, models, losses, and AMP backward pass."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.dataset import MetadataProcessor  # noqa: E402
from src.losses import build_loss  # noqa: E402
from src.models import build_model  # noqa: E402


def verify_metadata_processor() -> MetadataProcessor:
    train_df = pd.DataFrame(
        {
            "age": [40.0, 60.0, np.nan, 50.0],
            "sex": ["male", "female", "unknown", "male"],
            "localization": ["back", "face", "unknown", "chest"],
        }
    )
    proc = MetadataProcessor().fit(train_df)
    assert abs(proc.age_mean - 50.0) < 1e-5, f"Unexpected age_mean: {proc.age_mean}"
    assert "unknown" in proc.sex_vocab and "unknown" in proc.loc_vocab

    vec, mask = proc.transform_row(50.0, "male", "back")
    assert vec.shape == (proc.meta_dim,)
    assert mask.tolist() == [1.0, 1.0, 1.0]

    # Unseen category must map safely to 'unknown' without crashing.
    vec_unseen, mask_unseen = proc.transform_row(None, "other", "alien_site")
    assert vec_unseen.shape == (proc.meta_dim,)
    assert mask_unseen.tolist() == [0.0, 0.0, 0.0], "OOV categories must be flagged absent"
    assert vec_unseen[0] == 0.0 and vec_unseen[1] == 1.0

    unk_vec = proc.unknown_vector()
    assert unk_vec.shape == (proc.meta_dim,)
    assert unk_vec[0] == 0.0 and unk_vec[1] == 1.0
    print(f"[PASS] MetadataProcessor verified (meta_dim={proc.meta_dim})")
    return proc


def verify_models_and_losses(proc: MetadataProcessor) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"
    bsz = 4
    img = torch.randn(bsz, 3, 224, 224, device=device)

    v1, m1 = proc.transform_row(45.0, "male", "back")
    v2, m2 = proc.transform_row(None, "unknown", "face")
    meta = torch.tensor(np.stack([v1, v2, v1, v2]), device=device)
    meta_mask = torch.tensor(np.stack([m1, m2, m1, m2]), device=device)
    targets = torch.tensor([0, 4, 5, 1], dtype=torch.long, device=device)
    train_counts = [224, 356, 774, 83, 777, 4715, 98]

    arch_configs = [
        ("image_only", {"arch": "image_only", "backbone": "convnext_tiny", "pretrained": False}),
        (
            "naive_concat",
            {"arch": "naive_concat", "backbone": "convnext_tiny", "pretrained": False, "meta_hidden": 64},
        ),
        (
            "reliability_gated(gate=True)",
            {
                "arch": "reliability_gated",
                "backbone": "convnext_tiny",
                "pretrained": False,
                "meta_hidden": 64,
                "modality_dropout_p": 0.3,
                "use_reliability_gate": True,
                "aux_visual_weight": 0.3,
            },
        ),
        (
            "reliability_gated(gate=False)",
            {
                "arch": "reliability_gated",
                "backbone": "convnext_tiny",
                "pretrained": False,
                "meta_hidden": 64,
                "modality_dropout_p": 0.3,
                "use_reliability_gate": False,
                "aux_visual_weight": 0.3,
            },
        ),
        (
            "decoupled_ugf",
            {
                "arch": "decoupled_ugf",
                "backbone": "convnext_tiny",
                "pretrained": False,
                "meta_hidden": 32,
                "meta_drop": 0.4,
                "modality_dropout_p": 0.3,
                "meta_loss_weight": 0.5,
            },
        ),
    ]

    loss_ce = build_loss({"name": "ce"}, train_counts).to(device)
    loss_laf = build_loss({"name": "logit_adjusted_focal", "tau": 1.0, "gamma": 1.5}, train_counts).to(device)

    for label, m_cfg in arch_configs:
        model = build_model(m_cfg, meta_dim=proc.meta_dim, unknown_meta_vec=proc.unknown_vector(), meta_blocks=proc.field_blocks).to(device)
        model.train()
        model.zero_grad(set_to_none=True)

        with torch.amp.autocast("cuda", enabled=use_amp):
            out = model(img, meta, meta_mask)
            logits = out["logits"]
            assert logits.shape == (bsz, 7), f"{label} bad shape: {logits.shape}"
            l_ce = loss_ce(logits, targets)
            l_laf = loss_laf(logits, targets)
            if "vis_logits" in out and "meta_logits" in out:
                assert out["vis_logits"].shape == (bsz, 7)
                assert out["meta_logits"].shape == (bsz, 7)
                loss = loss_laf(out["vis_logits"], targets) + 0.5 * loss_laf(out["meta_logits"], targets)
            else:
                loss = l_laf
                if "aux_logits" in out:
                    loss = loss + 0.3 * loss_laf(out["aux_logits"], targets)

        assert torch.isfinite(l_ce) and torch.isfinite(l_laf) and torch.isfinite(loss), f"{label} non-finite loss"
        loss.backward()
        has_grad = any(p.grad is not None and torch.any(p.grad != 0) for p in model.parameters())
        assert has_grad, f"{label} produced zero gradients"
        if label == "decoupled_ugf":
            vis_grad = any(p.grad is not None and torch.any(p.grad != 0) for p in model.visual_encoder.parameters())
            meta_grad = any(p.grad is not None and torch.any(p.grad != 0) for p in model.meta_prior_net.parameters())
            assert vis_grad and meta_grad, "decoupled_ugf must produce gradients in both branches"
        print(
            f"[PASS] {label:<30} | logits={tuple(logits.shape)} | ce={l_ce.item():.4f} | laf={l_laf.item():.4f}"
        )

        # Verify exact fallback when meta_mask == 0 on gated models.
        if label in ("reliability_gated(gate=True)", "decoupled_ugf"):
            model.eval()
            with torch.no_grad():
                zero_mask = torch.zeros_like(meta_mask)
                alt_meta = torch.randn_like(meta)
                out_a = model(img, meta, zero_mask)
                out_b = model(img, alt_meta, zero_mask)
                diff = torch.max(torch.abs(out_a["logits"] - out_b["logits"])).item()
                assert out_a["gate_mean"].item() == 0.0
                assert diff < 1e-6, f"Expected exact fallback when meta_mask==0, got diff={diff}"
                if label == "decoupled_ugf":
                    vis_diff = torch.max(torch.abs(out_a["logits"] - out_a["vis_logits"])).item()
                    assert vis_diff == 0.0, f"Expected exact z_fused == z_vis, got {vis_diff}"
                print(f"[PASS] {label} exact zero-metadata fallback verified (max_diff={diff:.2e}, gate_mean=0.0)")


def main() -> int:
    print(f"Device: {'cuda (' + torch.cuda.get_device_name(0) + ')' if torch.cuda.is_available() else 'cpu'}")
    proc = verify_metadata_processor()
    verify_models_and_losses(proc)
    print("ALL PIPELINE UNIT CHECKS PASSED.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
