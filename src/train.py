"""Training script for HAM10000 baselines, proposed gated fusion, and ablations."""

from __future__ import annotations

import hashlib
import random
import argparse
import json
import math
import platform
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import timm
import torch
import torch.nn as nn
import yaml
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.dataset import (  # noqa: E402
    CLASS_NAMES,
    HAM10000Dataset,
    MetadataProcessor,
    build_transforms,
)
from src.losses import build_loss  # noqa: E402
from src.metrics import compute_classification_metrics  # noqa: E402
from src.models import build_model  # noqa: E402
from src.utils import compute_train_class_counts, set_seed  # noqa: E402


def build_cosine_warmup_scheduler(
    optimizer: torch.optim.Optimizer,
    total_steps: int,
    warmup_steps: int,
) -> torch.optim.lr_scheduler.LambdaLR:
    total_steps = max(1, total_steps)
    warmup_steps = max(0, min(warmup_steps, total_steps - 1))

    def lr_lambda(step: int) -> float:
        if warmup_steps > 0 and step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    aux_criterion: nn.Module | None,
    aux_weight: float,
    meta_loss_weight: float,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LambdaLR,
    scaler: torch.amp.GradScaler,
    device: torch.device,
    use_amp: bool,
    grad_accum_steps: int,
    max_batches: int | None = None,
) -> dict[str, float]:
    model.train()
    total_loss = 0.0
    total_samples = 0
    gate_values: list[float] = []
    clip_events = {"vis": 0, "meta": 0, "steps": 0}

    optimizer.zero_grad(set_to_none=True)
    num_batches = len(loader) if max_batches is None else min(len(loader), max_batches)

    for step_idx, batch in enumerate(loader):
        if max_batches is not None and step_idx >= max_batches:
            break

        images = batch["image"].to(device, non_blocking=True)
        meta = batch["meta"].to(device, non_blocking=True)
        meta_mask = batch["meta_mask"].to(device, non_blocking=True)
        targets = batch["label"].to(device, non_blocking=True)

        with torch.amp.autocast("cuda", enabled=use_amp):
            outputs = model(images, meta, meta_mask)
            if "vis_logits" in outputs and "meta_logits" in outputs:
                loss = criterion(outputs["vis_logits"], targets) + meta_loss_weight * criterion(
                    outputs["meta_logits"], targets
                )
            else:
                loss = criterion(outputs["logits"], targets)
                if aux_criterion is not None and "aux_logits" in outputs and aux_weight > 0.0:
                    loss = loss + aux_weight * aux_criterion(outputs["aux_logits"], targets)
            scaled_loss = loss / grad_accum_steps

        scaler.scale(scaled_loss).backward()

        is_accum_step = ((step_idx + 1) % grad_accum_steps == 0) or ((step_idx + 1) == num_batches)
        if is_accum_step:
            scaler.unscale_(optimizer)
            if hasattr(model, "meta_prior_net") and hasattr(model, "visual_encoder"):
                # Decoupled model: clip each branch on its own norm so the visual
                # update scale never depends on metadata gradients.
                vis_norm = torch.nn.utils.clip_grad_norm_(model.visual_encoder.parameters(), max_norm=1.0)
                meta_norm = torch.nn.utils.clip_grad_norm_(model.meta_prior_net.parameters(), max_norm=1.0)
                clip_events["vis"] += int(float(vis_norm) > 1.0)
                clip_events["meta"] += int(float(meta_norm) > 1.0)
                clip_events["steps"] += 1
            else:
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            old_scale = scaler.get_scale()
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)
            if not use_amp or scaler.get_scale() >= old_scale:
                scheduler.step()

        bsz = targets.size(0)
        total_loss += float(loss.item()) * bsz
        total_samples += bsz
        if "gate_mean" in outputs:
            gate_values.append(float(outputs["gate_mean"].detach().item()))

    return {
        "train_loss": round(total_loss / max(1, total_samples), 6),
        "train_gate_mean": round(float(np.mean(gate_values)), 4) if gate_values else None,
        "clip_frac_vis": round(clip_events["vis"] / clip_events["steps"], 4) if clip_events["steps"] else None,
        "clip_frac_meta": round(clip_events["meta"] / clip_events["steps"], 4) if clip_events["steps"] else None,
    }


@torch.no_grad()
def evaluate_loader(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    use_amp: bool,
    max_batches: int | None = None,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    model.eval()
    total_loss = 0.0
    total_samples = 0
    all_targets: list[int] = []
    all_probs: list[np.ndarray] = []
    records: list[dict[str, Any]] = []
    gate_values: list[float] = []

    for step_idx, batch in enumerate(loader):
        if max_batches is not None and step_idx >= max_batches:
            break

        images = batch["image"].to(device, non_blocking=True)
        meta = batch["meta"].to(device, non_blocking=True)
        meta_mask = batch["meta_mask"].to(device, non_blocking=True)
        targets = batch["label"].to(device, non_blocking=True)

        with torch.amp.autocast("cuda", enabled=use_amp):
            outputs = model(images, meta, meta_mask)
            loss = criterion(outputs["logits"], targets)

        probs = torch.softmax(outputs["logits"].float(), dim=1).cpu().numpy()
        targets_np = targets.cpu().numpy()

        bsz = targets.size(0)
        total_loss += float(loss.item()) * bsz
        total_samples += bsz
        all_targets.extend(targets_np.tolist())
        all_probs.append(probs)
        if "gate_mean" in outputs:
            gate_values.append(float(outputs["gate_mean"].detach().item()))

        preds = np.argmax(probs, axis=1)
        for i in range(bsz):
            rec: dict[str, Any] = {
                "image_id": batch["image_id"][i],
                "lesion_id": batch["lesion_id"][i],
                "target": int(targets_np[i]),
                "pred": int(preds[i]),
            }
            for c_idx, c_name in enumerate(CLASS_NAMES):
                rec[f"prob_{c_name}"] = round(float(probs[i, c_idx]), 6)
            records.append(rec)

    prob_mat = np.concatenate(all_probs, axis=0) if all_probs else np.zeros((0, len(CLASS_NAMES)))
    metrics = compute_classification_metrics(all_targets, prob_mat, class_names=CLASS_NAMES)
    metrics["loss"] = round(total_loss / max(1, total_samples), 6)
    if gate_values:
        metrics["gate_mean"] = round(float(np.mean(gate_values)), 4)
    return metrics, records


@torch.no_grad()
def collect_decoupled_val(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    use_amp: bool,
    max_batches: int | None = None,
) -> tuple[
    dict[str, Any],
    dict[str, Any],
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
]:
    """Evaluate visual and metadata branches separately on validation split in one pass."""
    model.eval()
    vis_logits_all: list[torch.Tensor] = []
    meta_logits_all: list[torch.Tensor] = []
    meta_masks_all: list[torch.Tensor] = []
    targets_all: list[torch.Tensor] = []
    total_vis_loss = 0.0
    total_samples = 0

    for step_idx, batch in enumerate(loader):
        if max_batches is not None and step_idx >= max_batches:
            break

        images = batch["image"].to(device, non_blocking=True)
        meta = batch["meta"].to(device, non_blocking=True)
        meta_mask = batch["meta_mask"].to(device, non_blocking=True)
        targets = batch["label"].to(device, non_blocking=True)

        with torch.amp.autocast("cuda", enabled=use_amp):
            outputs = model(images, meta, meta_mask)
            vis_loss = criterion(outputs["vis_logits"], targets)

        bsz = targets.size(0)
        total_vis_loss += float(vis_loss.item()) * bsz
        total_samples += bsz
        vis_logits_all.append(outputs["vis_logits"].float())
        meta_logits_all.append(outputs["meta_logits"].float())
        meta_masks_all.append(meta_mask.float())
        targets_all.append(targets)

    vis_logits_cat = torch.cat(vis_logits_all, dim=0)
    meta_logits_cat = torch.cat(meta_logits_all, dim=0)
    meta_masks_cat = torch.cat(meta_masks_all, dim=0)
    targets_cat = torch.cat(targets_all, dim=0)

    targets_np = targets_cat.cpu().numpy()
    vis_probs = torch.softmax(vis_logits_cat, dim=1).cpu().numpy()
    meta_probs = torch.softmax(meta_logits_cat, dim=1).cpu().numpy()

    vis_metrics = compute_classification_metrics(targets_np, vis_probs, class_names=CLASS_NAMES)
    vis_metrics["loss"] = round(total_vis_loss / max(1, total_samples), 6)
    meta_metrics = compute_classification_metrics(targets_np, meta_probs, class_names=CLASS_NAMES)

    return vis_metrics, meta_metrics, vis_logits_cat, meta_logits_cat, meta_masks_cat, targets_cat


def calibrate_decoupled_gate(
    model: nn.Module,
    val_vis_logits: torch.Tensor,
    val_meta_logits: torch.Tensor,
    val_meta_mask: torch.Tensor,
    val_targets: torch.Tensor,
    criterion: nn.Module,
    steps: int = 300,
    lr: float = 0.05,
) -> dict[str, Any]:
    """Calibrate only the 6 scalar uncertainty-gate parameters on validation logits."""
    model.eval()
    gate_params = [model.gate_w_u, model.gate_w_mask, model.gate_bias, model.raw_alpha]
    opt = torch.optim.Adam(gate_params, lr=lr)

    vis_det = val_vis_logits.detach().float()
    meta_det = val_meta_logits.detach().float()
    mask_det = val_meta_mask.detach().float()

    for _ in range(steps):
        opt.zero_grad(set_to_none=True)
        fused_logits, _ = model.fuse_logits(vis_det, meta_det, mask_det)
        loss = criterion(fused_logits.float(), val_targets) + 1e-3 * (model.raw_alpha ** 2)
        loss.backward()
        opt.step()

    with torch.no_grad():
        alpha_val = float(torch.sigmoid(model.raw_alpha).item())
        return {
            "gate_w_u": round(float(model.gate_w_u.item()), 4),
            "gate_w_mask": [round(float(x), 4) for x in model.gate_w_mask.detach().cpu().tolist()],
            "gate_bias": round(float(model.gate_bias.item()), 4),
            "alpha": round(alpha_val, 4),
        }


def main() -> int:
    parser = argparse.ArgumentParser(description="Train HAM10000 model from YAML config.")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, default=PROJECT_ROOT / "data")
    parser.add_argument(
        "--splits-csv", type=Path, default=PROJECT_ROOT / "data/processed/splits.csv"
    )
    parser.add_argument("--output-root", type=Path, default=PROJECT_ROOT / "runs")
    parser.add_argument("--run-name", type=str, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--grad-accum-steps", type=int, default=None)
    parser.add_argument("--num-workers", type=int, default=None)
    parser.add_argument("--max-batches", type=int, default=None)
    parser.add_argument("--branches-only", action="store_true",
                        help="Save restored P2 branches for offline gate fitting; skip in-sample calibration.")
    parser.add_argument("--checkpoint-each-epoch", action="store_true", help="Save and resume last.pt in this run directory")
    args = parser.parse_args()

    with args.config.open("r", encoding="utf-8") as f:
        cfg: dict[str, Any] = yaml.safe_load(f)

    seed = int(args.seed if args.seed is not None else cfg.get("train", {}).get("seed", 42))
    epochs = int(args.epochs if args.epochs is not None else cfg.get("train", {}).get("epochs", 20))
    batch_size = int(
        args.batch_size if args.batch_size is not None else cfg.get("train", {}).get("batch_size", 16)
    )
    grad_accum_steps = max(
        1,
        int(
            args.grad_accum_steps
            if args.grad_accum_steps is not None
            else cfg.get("train", {}).get("grad_accum_steps", 1)
        ),
    )
    num_workers = int(
        args.num_workers
        if args.num_workers is not None
        else cfg.get("train", {}).get("num_workers", 2)
    )

    cfg.setdefault("train", {})
    cfg["train"]["seed"] = seed
    cfg["train"]["epochs"] = epochs
    cfg["train"]["batch_size"] = batch_size
    cfg["train"]["grad_accum_steps"] = grad_accum_steps
    cfg["train"]["num_workers"] = num_workers

    run_name = args.run_name or f"{args.config.stem}_s{seed}"
    run_dir = args.output_root / run_name
    run_dir.mkdir(parents=True, exist_ok=True)

    set_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = bool(cfg["train"].get("amp", True)) and device.type == "cuda"

    splits_df = pd.read_csv(args.splits_csv)
    train_df = splits_df[splits_df["split"] == "train"].reset_index(drop=True)
    val_df = splits_df[splits_df["split"] == "val"].reset_index(drop=True)

    # Fit metadata processor strictly on train split (zero leakage).
    meta_proc = MetadataProcessor().fit(train_df)
    meta_proc.save(run_dir / "metadata_processor.json")

    img_size = int(cfg.get("data", {}).get("img_size", 224))
    train_ds = HAM10000Dataset(
        train_df, args.data_dir, meta_proc, build_transforms(img_size=img_size, is_train=True)
    )
    val_ds = HAM10000Dataset(
        val_df, args.data_dir, meta_proc, build_transforms(img_size=img_size, is_train=False)
    )

    pin_memory = device.type == "cuda"
    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=False,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )

    model = build_model(
        cfg["model"],
        meta_dim=meta_proc.meta_dim,
        unknown_meta_vec=meta_proc.unknown_vector(),
        meta_blocks=meta_proc.field_blocks,
    ).to(device)

    train_class_counts = compute_train_class_counts(train_df, num_classes=len(CLASS_NAMES))
    criterion = build_loss(cfg["loss"], train_class_counts).to(device)

    aux_weight = float(cfg["model"].get("aux_visual_weight", 0.0))
    meta_loss_weight = float(cfg["model"].get("meta_loss_weight", 0.5))
    is_decoupled = str(cfg["model"].get("arch", "")).lower() == "decoupled_ugf"
    aux_criterion = (
        build_loss(cfg["loss"], train_class_counts).to(device)
        if (aux_weight > 0 and not is_decoupled)
        else None
    )

    lr = float(cfg["train"].get("lr", 1e-4))
    weight_decay = float(cfg["train"].get("weight_decay", 1e-2))
    grad_accum_steps = max(1, int(cfg["train"].get("grad_accum_steps", 1)))
    warmup_epochs = int(cfg["train"].get("warmup_epochs", 2))
    patience = int(cfg["train"].get("patience", 6))

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    batches_per_epoch = (
        len(train_loader) if args.max_batches is None else min(len(train_loader), args.max_batches)
    )
    opt_steps_per_epoch = max(1, math.ceil(batches_per_epoch / grad_accum_steps))
    total_steps = epochs * opt_steps_per_epoch
    warmup_steps = warmup_epochs * opt_steps_per_epoch
    scheduler = build_cosine_warmup_scheduler(optimizer, total_steps=total_steps, warmup_steps=warmup_steps)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    with (run_dir / "config.yaml").open("w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f, sort_keys=False)

    run_meta = {
        "run_name": run_name,
        "python": platform.python_version(),
        "torch": torch.__version__,
        "timm": timm.__version__,
        "device": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
        "use_amp": use_amp,
        "seed": seed,
        "train_samples": len(train_ds),
        "val_samples": len(val_ds),
        "train_class_counts": train_class_counts,
        "meta_dim": meta_proc.meta_dim,
        "max_batches": args.max_batches,
    }
    with (run_dir / "run_meta.json").open("w", encoding="utf-8") as f:
        json.dump(run_meta, f, indent=2)

    print(
        f"[TRAIN] run={run_name} arch={cfg['model']['arch']} loss={cfg['loss']['name']} "
        f"device={run_meta['device']} amp={use_amp} batch={batch_size}x{grad_accum_steps}",
        flush=True,
    )

    best_macro_f1 = -1.0
    best_metrics: dict[str, Any] = {}
    best_vis_state: dict[str, torch.Tensor] | None = None
    best_meta_state: dict[str, torch.Tensor] | None = None
    best_vis_epoch = 0
    best_meta_epoch = 0
    best_meta_macro_f1 = -1.0
    epochs_no_improve = 0
    history: list[dict[str, Any]] = []
    val_max_batches = max(1, args.max_batches // 2) if args.max_batches is not None else None

    last = run_dir / "last.pt"
    start_epoch = 1
    if args.checkpoint_each_epoch:
        signature = (cfg, hashlib.sha256(args.splits_csv.read_bytes()).hexdigest(), args.max_batches, args.branches_only, use_amp)
        if last.is_file():
            state = torch.load(last, map_location="cpu", weights_only=False)
            if state["signature"] != signature:
                raise ValueError("Resume checkpoint configuration or manifest differs")
            model.load_state_dict(state["model"])
            optimizer.load_state_dict(state["optimizer"])
            scheduler.load_state_dict(state["scheduler"])
            scaler.load_state_dict(state["scaler"])
            history = state["history"]
            best_macro_f1, best_metrics, best_vis_state, best_meta_state, best_vis_epoch, best_meta_epoch, best_meta_macro_f1, epochs_no_improve = state["selection"]
            random.setstate(state["python_rng"])
            np.random.set_state(state["numpy_rng"])
            torch.set_rng_state(state["torch_rng"])
            if state["cuda_rng"] is not None:
                torch.cuda.set_rng_state(state["cuda_rng"])
            start_epoch = history[-1]["epoch"] + 1
            del state
            print(f"[RESUME] Next epoch {start_epoch}", flush=True)
    for epoch in range(start_epoch, epochs + 1):
        t0 = time.perf_counter()
        train_stats = train_one_epoch(
            model=model,
            loader=train_loader,
            criterion=criterion,
            aux_criterion=aux_criterion,
            aux_weight=aux_weight,
            meta_loss_weight=meta_loss_weight,
            optimizer=optimizer,
            scheduler=scheduler,
            scaler=scaler,
            device=device,
            use_amp=use_amp,
            grad_accum_steps=grad_accum_steps,
            max_batches=args.max_batches,
        )
        if is_decoupled:
            val_metrics, val_meta_metrics, _, _, _, _ = collect_decoupled_val(
                model=model,
                loader=val_loader,
                criterion=criterion,
                device=device,
                use_amp=use_amp,
                max_batches=val_max_batches,
            )
        else:
            val_metrics, _ = evaluate_loader(
                model=model,
                loader=val_loader,
                criterion=criterion,
                device=device,
                use_amp=use_amp,
                max_batches=val_max_batches,
            )
            val_meta_metrics = None
        elapsed = round(time.perf_counter() - t0, 2)

        row_log: dict[str, Any] = {
            "epoch": epoch,
            "elapsed_s": elapsed,
            **train_stats,
            "val_loss": val_metrics["loss"],
            "val_macro_f1": val_metrics["macro_f1"],
            "val_bal_acc": val_metrics["balanced_accuracy"],
            "val_mal_recall": val_metrics["malignant_mean_recall"],
            "val_acc": val_metrics["accuracy"],
        }
        if val_meta_metrics is not None:
            row_log["val_meta_macro_f1"] = val_meta_metrics["macro_f1"]
        history.append(row_log)

        meta_msg = (
            f" | val_meta_f1={val_meta_metrics['macro_f1']:.4f}"
            if val_meta_metrics is not None
            else ""
        )
        print(
            f"Epoch {epoch:02d}/{epochs:02d} ({elapsed:.1f}s) | "
            f"train_loss={train_stats['train_loss']:.4f} | "
            f"val_loss={val_metrics['loss']:.4f} | "
            f"val_macro_f1={val_metrics['macro_f1']:.4f} | "
            f"val_bal_acc={val_metrics['balanced_accuracy']:.4f} | "
            f"val_mal_rec={val_metrics['malignant_mean_recall']:.4f}{meta_msg}",
            flush=True,
        )

        if is_decoupled and val_meta_metrics is not None:
            if val_meta_metrics["macro_f1"] > best_meta_macro_f1:
                best_meta_macro_f1 = val_meta_metrics["macro_f1"]
                best_meta_epoch = epoch
                best_meta_state = {
                    k: v.detach().cpu().clone()
                    for k, v in model.meta_prior_net.state_dict().items()
                }

        if val_metrics["macro_f1"] > best_macro_f1:
            best_macro_f1 = val_metrics["macro_f1"]
            best_metrics = val_metrics
            best_vis_epoch = epoch
            epochs_no_improve = 0
            if is_decoupled:
                best_vis_state = {
                    k: v.detach().cpu().clone()
                    for k, v in model.visual_encoder.state_dict().items()
                }
            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "val_metrics": val_metrics,
                    "config": cfg,
                    "class_names": CLASS_NAMES,
                },
                run_dir / "best.tmp",
            )
            (run_dir / "best.tmp").replace(run_dir / "best.pt")
        else:
            epochs_no_improve += 1
        if args.checkpoint_each_epoch:
            state = dict(signature=signature, model=model.state_dict(), optimizer=optimizer.state_dict(),
                         scheduler=scheduler.state_dict(), scaler=scaler.state_dict(), history=history,
                         selection=(best_macro_f1, best_metrics, best_vis_state, best_meta_state, best_vis_epoch,
                                    best_meta_epoch, best_meta_macro_f1, epochs_no_improve),
                         torch_rng=torch.get_rng_state(), numpy_rng=np.random.get_state(),
                         python_rng=random.getstate(), cuda_rng=torch.cuda.get_rng_state() if device.type == "cuda" else None)
            temp = last.with_suffix(".tmp")
            torch.save(state, temp)
            temp.replace(last)
            del state
        if epochs_no_improve >= patience:
            print(
                f"[EARLY STOP] No val_macro_f1 improvement for {patience} epochs.",
                flush=True,
            )
            break

    if is_decoupled:
        if best_vis_state is not None:
            model.visual_encoder.load_state_dict(best_vis_state)
        if best_meta_state is not None:
            model.meta_prior_net.load_state_dict(best_meta_state)

        if args.branches_only:
            best_metrics["decoupled_details"] = {
                "best_vis_epoch": best_vis_epoch,
                "best_meta_epoch": best_meta_epoch,
                "val_vis_macro_f1": best_macro_f1,
                "val_meta_macro_f1": best_meta_macro_f1,
                "gate_status": "unfitted",
            }
        else:
            vis_m, meta_m, v_logits, m_logits, m_masks, v_targets = collect_decoupled_val(
                model=model,
                loader=val_loader,
                criterion=criterion,
                device=device,
                use_amp=use_amp,
                max_batches=val_max_batches,
            )
            gate_info = calibrate_decoupled_gate(
                model=model,
                val_vis_logits=v_logits,
                val_meta_logits=m_logits,
                val_meta_mask=m_masks,
                val_targets=v_targets,
                criterion=criterion,
                steps=300,
                lr=0.05,
            )
            calibrated_val_metrics, _ = evaluate_loader(
                model=model,
                loader=val_loader,
                criterion=criterion,
                device=device,
                use_amp=use_amp,
                max_batches=val_max_batches,
            )
            calibrated_val_metrics["decoupled_details"] = {
                "best_vis_epoch": best_vis_epoch,
                "best_meta_epoch": best_meta_epoch,
                "val_vis_macro_f1": vis_m["macro_f1"],
                "val_meta_macro_f1": meta_m["macro_f1"],
                "val_fused_macro_f1": calibrated_val_metrics["macro_f1"],
                **gate_info,
            }
            best_metrics = calibrated_val_metrics
            best_macro_f1 = calibrated_val_metrics["macro_f1"]
            print(
                f"[GATE CALIBRATED] vis_ep={best_vis_epoch} (vis_f1={vis_m['macro_f1']:.4f}) | "
                f"meta_ep={best_meta_epoch} (meta_f1={meta_m['macro_f1']:.4f}) | "
                f"fused_f1={best_macro_f1:.4f} | w_u={gate_info['gate_w_u']} "
                f"bias={gate_info['gate_bias']} alpha={gate_info['alpha']}",
                flush=True,
            )
        torch.save(
            {
                "epoch": best_vis_epoch,
                "model_state_dict": model.state_dict(),
                "val_metrics": best_metrics,
                "config": cfg,
                "class_names": CLASS_NAMES,
            },
            run_dir / "best.pt",
        )

    with (run_dir / "history.json").open("w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)
    with (run_dir / "val_best_metrics.json").open("w", encoding="utf-8") as f:
        json.dump(best_metrics, f, indent=2)

    print(f"[DONE] Best val_macro_f1={best_macro_f1:.4f} saved to {run_dir / 'best.pt'}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
