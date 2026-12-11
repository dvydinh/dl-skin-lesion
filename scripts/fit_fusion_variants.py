"""Fit and evaluate V / F / M / U fusion rules on the same frozen branch logits.

V  image only:            z_v
F  global coefficient:    z_v + h(m) * c * z_m, c in [0, 1] by grid search (step 0.01,
                          smallest c on ties; c = 0 recovers V)
M  mask-only gate:        full formula with w_u locked to 0
U  full entropy gate:     z_v + sigmoid(t) * h(m) * sigmoid(b + w_u u + w_m^T m) * z_m

All variants are fitted on the SAME calibration cache with the SAME objective
(the run's training loss on fused logits) and, for M/U, the same optimizer,
initialisation, step budget and penalty. Calibration rows that are augmented
with several masks per record are weighted so each record sums to weight 1.

Never pass the confirmation cohort as --calib.

Example:
    python scripts/fit_fusion_variants.py \
        --calib artifacts/revision/cache/p2_s42/val_mask*.pt \
        --eval  artifacts/revision/cache/p2_s42/test_mask*.pt \
        --run-dir artifacts/revision/runs/p2_s42 --out artifacts/revision/fusion/p2_s42
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.dataset import CLASS_NAMES  # noqa: E402
from src.losses import build_loss, per_sample_loss  # noqa: E402
from src.metrics import compute_classification_metrics  # noqa: E402
from src.models import fuse_logits_variant, normalized_entropy  # noqa: E402
from src.utils import compute_train_class_counts  # noqa: E402

VARIANTS = ("V", "F", "M", "U")


def load_caches(paths: list[Path]) -> dict:
    parts = [torch.load(p, map_location="cpu", weights_only=False) for p in paths]
    out = {
        "image_id": sum((c["image_id"] for c in parts), []),
        "lesion_id": sum((c["lesion_id"] for c in parts), []),
        "field_mask": sum(([c["field_mask"]] * len(c["image_id"]) for c in parts), []),
    }
    for k in ("label", "presence", "z_v", "z_m"):
        out[k] = torch.cat([c[k] for c in parts], dim=0).double()
    out["label"] = out["label"].long()
    keys = list(zip(out["image_id"], out["field_mask"]))
    if len(set(keys)) != len(keys):
        raise RuntimeError("Duplicate (image_id, field_mask) rows in cache")
    ckpts = {c["provenance"]["checkpoint_sha256"] for c in parts}
    if len(ckpts) != 1:
        raise RuntimeError(f"Caches come from different checkpoints: {ckpts}")
    out["checkpoint_sha256"] = ckpts.pop()
    return out


def record_weights(image_ids: list[str]) -> torch.Tensor:
    counts = pd.Series(image_ids).map(pd.Series(image_ids).value_counts())
    return torch.tensor(1.0 / counts.to_numpy(), dtype=torch.double)


def weighted_loss(criterion, logits, labels, weights) -> torch.Tensor:
    losses = per_sample_loss(criterion, logits, labels)
    return (weights * losses).sum() / weights.sum()


def fit_fixed(cache, criterion, weights) -> dict:
    best = (float("inf"), 0.0)
    h = (cache["presence"].sum(dim=1, keepdim=True) > 0).double()
    for c in np.round(np.arange(0.0, 1.0001, 0.01), 2):
        fused = cache["z_v"] + h * float(c) * cache["z_m"]
        with torch.no_grad():
            loss = float(weighted_loss(criterion, fused, cache["label"], weights))
        if loss < best[0] - 1e-12:
            best = (loss, float(c))
    return {"c": best[1], "calib_loss": best[0]}


def fit_gate(cache, criterion, weights, variant, steps, lr, penalty) -> dict:
    p = {
        "gate_w_u": torch.tensor(2.0, dtype=torch.double, requires_grad=variant == "full"),
        "gate_w_mask": torch.full((3,), 0.3, dtype=torch.double, requires_grad=True),
        "gate_bias": torch.tensor(-2.0, dtype=torch.double, requires_grad=True),
        "raw_alpha": torch.tensor(-1.0, dtype=torch.double, requires_grad=True),
    }
    if variant == "mask_only":
        p["gate_w_u"] = torch.tensor(0.0, dtype=torch.double)
    trainable = [v for v in p.values() if v.requires_grad]
    opt = torch.optim.Adam(trainable, lr=lr)
    for _ in range(steps):
        opt.zero_grad(set_to_none=True)
        fused, _ = fuse_logits_variant(cache["z_v"], cache["z_m"], cache["presence"], variant=variant, **p)
        loss = weighted_loss(criterion, fused, cache["label"], weights) + penalty * p["raw_alpha"] ** 2
        loss.backward()
        opt.step()
    return {k: (v.detach().tolist()) for k, v in p.items()}


def apply_variant(name, params, cache, u_override=None) -> tuple[torch.Tensor, torch.Tensor]:
    zv, zm, m = cache["z_v"], cache["z_m"], cache["presence"]
    h = (m.sum(dim=1, keepdim=True) > 0).double()
    if name == "V":
        return zv, torch.zeros(len(zv), 1, dtype=zv.dtype)
    if name == "F":
        gate = h * params["c"]
        return torch.where(h > 0, zv + gate * zm, zv), gate
    variant = "mask_only" if name == "M" else "full"
    t = {k: torch.as_tensor(v, dtype=torch.double) for k, v in params.items()}
    return fuse_logits_variant(zv, zm, m, variant=variant, u_override=u_override, **t)


def permuted_entropy(cache, seed: int) -> torch.Tensor:
    """Shuffle u among images within each (field_mask, effective presence) group."""
    u = normalized_entropy(cache["z_v"]).double()
    rng = np.random.default_rng(seed)
    groups = pd.Series(
        [f"{fm}|{''.join(str(int(x)) for x in pres.tolist())}" for fm, pres in zip(cache["field_mask"], cache["presence"])]
    )
    u_perm = u.clone()
    for _, idx in groups.groupby(groups).groups.items():
        idx = np.asarray(list(idx))
        u_perm[idx] = u[rng.permutation(idx)]
    return u_perm


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--calib", nargs="+", type=Path, required=True)
    ap.add_argument("--eval", nargs="+", type=Path, required=True)
    ap.add_argument("--run-dir", type=Path, required=True, help="Run dir (for loss config)")
    ap.add_argument("--splits-csv", type=Path, default=PROJECT_ROOT / "data/processed/splits.csv")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--lr", type=float, default=0.05)
    ap.add_argument("--penalty", type=float, default=1e-3, help="Penalty on t^2 for M and U")
    ap.add_argument("--perm-seed", type=int, default=2026)
    args = ap.parse_args()

    cfg = yaml.safe_load((args.run_dir / "config.yaml").read_text(encoding="utf-8"))
    splits_df = pd.read_csv(args.splits_csv)
    counts = compute_train_class_counts(splits_df[splits_df["split"] == "train"])
    criterion = build_loss(cfg["loss"], counts).double()

    if "calib" in set(splits_df["split"]):
        from scripts.study_revision import validate_caches
        for files, allowed_roles in ((args.calib, {"calib"}), (args.eval, {"val", "test"})):
            names = [p.stem.split("_mask") for p in files]
            roles = {name[0] for name in names}
            parents = {p.parent for p in files}
            if len(parents) != 1 or len(roles) != 1 or not roles <= allowed_roles:
                raise ValueError("Cache roles or directories disagree with study manifest")
            if any(len(name) != 2 or path.suffix != ".pt" for name, path in zip(names, files)):
                raise ValueError("Expected <role>_mask<bits>.pt")
            validate_caches(args.run_dir, args.splits_csv, parents.pop(), roles.pop(), [name[1] for name in names])
    calib = load_caches(args.calib)
    evalc = load_caches(args.eval)
    if calib["checkpoint_sha256"] != evalc["checkpoint_sha256"]:
        raise RuntimeError("Calibration and evaluation caches use different checkpoints")
    if set(calib["lesion_id"]) & set(evalc["lesion_id"]):
        raise RuntimeError("Calibration and evaluation share lesion_ids")
    if set(calib["image_id"]) & set(evalc["image_id"]):
        raise RuntimeError("Calibration and evaluation share image_ids")
    w = record_weights(calib["image_id"])

    params = {
        "V": {},
        "F": fit_fixed(calib, criterion, w),
        "M": fit_gate(calib, criterion, w, "mask_only", args.steps, args.lr, args.penalty),
        "U": fit_gate(calib, criterion, w, "full", args.steps, args.lr, args.penalty),
    }
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "fusion_params.json").write_text(
        json.dumps(
            {
                "params": params,
                "checkpoint_sha256": calib["checkpoint_sha256"],
                "calib_files": [str(p) for p in args.calib],
                "objective": cfg["loss"],
                "steps": args.steps,
                "lr": args.lr,
                "penalty_t2": args.penalty,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    rows, summary = [], []
    labels = evalc["label"].numpy()
    u_perm = permuted_entropy(evalc, args.perm_seed)
    runs = [(v, None) for v in VARIANTS] + [("U_perm", u_perm)]
    for name, u_override in runs:
        base = "U" if name == "U_perm" else name
        logits, gate = apply_variant(base, params[base], evalc, u_override)
        probs = torch.softmax(logits, dim=1).numpy()
        for fm in sorted(set(evalc["field_mask"])):
            sel = np.asarray([f == fm for f in evalc["field_mask"]])
            met = compute_classification_metrics(labels[sel], probs[sel], class_names=CLASS_NAMES)
            summary.append(
                {
                    "variant": name,
                    "field_mask": fm,
                    "n": int(sel.sum()),
                    "balanced_accuracy": met["balanced_accuracy"],
                    "macro_f1": met["macro_f1"],
                    "ece": met["ece"],
                    "mean_gate": float(gate[sel].mean()),
                }
            )
        for i in range(len(labels)):
            rows.append(
                {
                    "variant": name,
                    "image_id": evalc["image_id"][i],
                    "lesion_id": evalc["lesion_id"][i],
                    "field_mask": evalc["field_mask"][i],
                    "target": int(labels[i]),
                    "pred": int(probs[i].argmax()),
                    "gate": float(gate[i]),
                    **{f"prob_{c}": float(probs[i, k]) for k, c in enumerate(CLASS_NAMES)},
                }
            )
    pd.DataFrame(rows).to_csv(args.out / "predictions.csv", index=False)
    summ = pd.DataFrame(summary)
    summ.to_csv(args.out / "summary.csv", index=False)
    print(summ.to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
