"""Export per-image FP32 branch logits from a decoupled (P2) run for offline fusion fitting.

For every requested split and field mask, writes one .pt cache with:
image_id, lesion_id, label, natural presence, effective presence, z_v, z_m,
plus SHA-256 of the checkpoint, the split CSV and the class order.

z_v is recomputed per mask only for clarity; it does not depend on metadata.
For image corruptions z_v must be recomputed (use a corrupted dataset).

Example:
    python scripts/export_logits.py --run-dir artifacts/revision/runs/p2_s42 \
        --splits val test --field-masks all --out-dir artifacts/revision/cache/p2_s42
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import pandas as pd
import torch
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.dataset import ALL_FIELD_MASKS, CLASS_NAMES, HAM10000Dataset, build_transforms  # noqa: E402
from src.utils import load_trained_run  # noqa: E402


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


@torch.no_grad()
def export_one(model, ds, device, batch_size, num_workers) -> dict:
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    out: dict[str, list] = {k: [] for k in ("image_id", "lesion_id", "label", "presence", "z_v", "z_m")}
    for batch in loader:
        img = batch["image"].to(device)
        meta = batch["meta"].to(device)
        pres = batch["meta_mask"].to(device)
        res = model(img, meta, pres)  # eval mode: no dropout, FP32 (no autocast)
        out["image_id"] += list(batch["image_id"])
        out["lesion_id"] += list(batch["lesion_id"])
        out["label"].append(batch["label"].cpu())
        out["presence"].append(pres.float().cpu())
        out["z_v"].append(res["vis_logits"].float().cpu())
        out["z_m"].append(res["meta_logits"].float().cpu())
    for k in ("label", "presence", "z_v", "z_m"):
        out[k] = torch.cat(out[k], dim=0)
    if len(set(out["image_id"])) != len(out["image_id"]):
        raise RuntimeError("Duplicate image_id in export")
    return out


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run-dir", type=Path, required=True)
    p.add_argument("--data-dir", type=Path, default=PROJECT_ROOT / "data")
    p.add_argument("--splits-csv", type=Path, default=PROJECT_ROOT / "data/processed/splits.csv")
    p.add_argument("--splits", nargs="+", default=["val"], choices=["train", "val", "test"])
    p.add_argument("--field-masks", nargs="+", default=["111"])
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--num-workers", type=int, default=2)
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg, meta_proc, model, _ = load_trained_run(args.run_dir, device)
    if not hasattr(model, "meta_prior_net"):
        raise SystemExit("export_logits.py requires a decoupled_ugf run (needs vis/meta logits).")
    model.eval()
    masks = ALL_FIELD_MASKS if args.field_masks == ["all"] else args.field_masks

    splits_df = pd.read_csv(args.splits_csv)
    img_size = int(cfg.get("data", {}).get("img_size", 224))
    tf = build_transforms(img_size=img_size, is_train=False)
    provenance = {
        "run_dir": str(args.run_dir),
        "checkpoint_sha256": sha256_file(args.run_dir / "best.pt"),
        "processor_sha256": sha256_file(args.run_dir / "metadata_processor.json"),
        "splits_sha256": sha256_file(args.splits_csv),
        "class_order": CLASS_NAMES,
        "logits": "raw branch logits, FP32, no prior adjustment",
        "device": str(device),
    }
    args.out_dir.mkdir(parents=True, exist_ok=True)
    for split in args.splits:
        df = splits_df[splits_df["split"] == split].reset_index(drop=True)
        for fmask in masks:
            ds = HAM10000Dataset(df, args.data_dir, meta_proc, tf, eval_field_mask=fmask)
            cache = export_one(model, ds, device, args.batch_size, args.num_workers)
            cache.update({"split": split, "field_mask": fmask, "provenance": provenance})
            path = args.out_dir / f"{split}_mask{fmask}.pt"
            torch.save(cache, path)
            print(f"[EXPORT] {path} n={len(cache['image_id'])}", flush=True)
    (args.out_dir / "provenance.json").write_text(json.dumps(provenance, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
