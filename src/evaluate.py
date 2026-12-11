"""Evaluation script for trained HAM10000 checkpoints and missing-metadata stress tests."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import pandas as pd
import torch
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.dataset import ALL_FIELD_MASKS, HAM10000Dataset, build_transforms  # noqa: E402
from src.losses import build_loss  # noqa: E402
from src.metrics import measure_efficiency  # noqa: E402
from src.train import evaluate_loader  # noqa: E402
from src.utils import compute_train_class_counts, load_trained_run  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate a trained HAM10000 run directory.")
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--split", type=str, default="test", choices=["val", "test"])
    parser.add_argument("--data-dir", type=Path, default=PROJECT_ROOT / "data")
    parser.add_argument(
        "--splits-csv", type=Path, default=PROJECT_ROOT / "data/processed/splits.csv"
    )
    parser.add_argument(
        "--missing-meta-rates",
        type=float,
        nargs="*",
        default=None,
        help="Optional missing metadata rates to evaluate, e.g. 0.0 0.25 0.5 1.0",
    )
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--measure-efficiency", action="store_true")
    parser.add_argument(
        "--field-masks",
        type=str,
        nargs="*",
        default=None,
        help=(
            "Per-field allowed masks in (age, sex, loc) order, e.g. 000 100 111 or 'all'. "
            "Effective presence = natural presence AND allowed. Logged separately from "
            "whole-record missing rates."
        ),
    )
    parser.add_argument(
        "--efficiency-precision", type=str, default="fp32", choices=["fp32", "fp16"]
    )
    parser.add_argument("--fp32", action="store_true", help="Evaluate baseline predictions without autocast")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg, meta_proc, model, ckpt = load_trained_run(args.run_dir, device)
    if ckpt.get("val_metrics", {}).get("decoupled_details", {}).get("gate_status") == "unfitted":
        raise ValueError("Branch checkpoint has no fitted gate. Use export_logits and offline fusion.")
    use_amp = not args.fp32 and bool(cfg.get("train", {}).get("amp", True)) and device.type == "cuda"

    splits_df = pd.read_csv(args.splits_csv)
    train_df = splits_df[splits_df["split"] == "train"].reset_index(drop=True)
    eval_df = splits_df[splits_df["split"] == args.split].reset_index(drop=True)

    train_class_counts = compute_train_class_counts(train_df)
    criterion = build_loss(cfg["loss"], train_class_counts).to(device)

    img_size = int(cfg.get("data", {}).get("img_size", 224))
    eval_transform = build_transforms(img_size=img_size, is_train=False)

    rates = args.missing_meta_rates if args.missing_meta_rates else [0.0]
    all_results: dict[str, Any] = {
        "run_dir": str(args.run_dir),
        "split": args.split,
        "checkpoint_epoch": int(ckpt.get("epoch", -1)),
        "results_by_missing_rate": {},
    }

    for rate in rates:
        ds = HAM10000Dataset(
            eval_df,
            args.data_dir,
            meta_proc,
            eval_transform,
            eval_missing_meta_rate=float(rate),
        )
        loader = DataLoader(
            ds,
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=args.num_workers,
            pin_memory=(device.type == "cuda"),
        )
        metrics, records = evaluate_loader(
            model=model,
            loader=loader,
            criterion=criterion,
            device=device,
            use_amp=use_amp,
        )
        rate_key = f"missing_{rate:.2f}"
        all_results["results_by_missing_rate"][rate_key] = metrics

        if float(rate) == 0.0:
            pred_df = pd.DataFrame(records)
            pred_df.to_csv(args.run_dir / f"{args.split}_predictions.csv", index=False)

        print(
            f"[EVAL {args.split} | {rate_key}] macro_f1={metrics['macro_f1']:.4f} | "
            f"bal_acc={metrics['balanced_accuracy']:.4f} | "
            f"mal_rec={metrics['malignant_mean_recall']:.4f} | "
            f"acc={metrics['accuracy']:.4f} | ece={metrics['ece']:.4f}",
            flush=True,
        )

    if args.field_masks:
        masks = ALL_FIELD_MASKS if args.field_masks == ["all"] else args.field_masks
        all_results["results_by_field_mask"] = {}
        for fmask in masks:
            ds = HAM10000Dataset(
                eval_df,
                args.data_dir,
                meta_proc,
                eval_transform,
                eval_field_mask=fmask,
            )
            loader = DataLoader(
                ds,
                batch_size=args.batch_size,
                shuffle=False,
                num_workers=args.num_workers,
                pin_memory=(device.type == "cuda"),
            )
            metrics, records = evaluate_loader(
                model=model,
                loader=loader,
                criterion=criterion,
                device=device,
                use_amp=use_amp,
            )
            all_results["results_by_field_mask"][f"allowed_{fmask}"] = metrics
            pd.DataFrame(records).to_csv(
                args.run_dir / f"{args.split}_predictions_fieldmask_{fmask}.csv", index=False
            )
            print(
                f"[EVAL {args.split} | field_mask={fmask}] macro_f1={metrics['macro_f1']:.4f} | "
                f"bal_acc={metrics['balanced_accuracy']:.4f}",
                flush=True,
            )

    if args.measure_efficiency:
        eff = measure_efficiency(
            model=model,
            img_size=img_size,
            meta_dim=meta_proc.meta_dim,
            device=device,
            batch_size=1,
            precision=args.efficiency_precision,
        )
        all_results["efficiency"] = eff
        print(
            f"[EFFICIENCY] params={eff['total_params']:,} | "
            f"latency={eff['latency_ms_per_image']:.2f} ms/img | "
            f"peak_vram={eff['peak_vram_mb']:.2f} MB | device={eff['device']}",
            flush=True,
        )

    out_json = args.run_dir / f"{args.split}_metrics.json"
    with out_json.open("w", encoding="utf-8") as f:
        json.dump(all_results, f, indent=2)
    print(f"[SAVED] {out_json}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
