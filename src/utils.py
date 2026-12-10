"""Shared reproducibility, class-count, and checkpoint-loading helpers."""

from __future__ import annotations

import random
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import yaml

from src.dataset import MetadataProcessor
from src.models import build_model

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def set_seed(seed: int) -> None:
    """Fix Python, NumPy, and PyTorch random seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def compute_train_class_counts(train_df: pd.DataFrame, num_classes: int = 7) -> list[int]:
    """Count class frequencies strictly on the training split."""
    counts = [0] * num_classes
    for idx in train_df["dx_idx"].astype(int).tolist():
        counts[idx] += 1
    return counts


def load_trained_run(
    run_dir: Path,
    device: torch.device,
) -> tuple[dict[str, Any], MetadataProcessor, nn.Module, dict[str, Any]]:
    """Load config, train-fitted MetadataProcessor, and best checkpoint weights."""
    cfg: dict[str, Any] = yaml.safe_load((run_dir / "config.yaml").read_text(encoding="utf-8"))
    meta_proc = MetadataProcessor.load(run_dir / "metadata_processor.json")
    ckpt: dict[str, Any] = torch.load(
        run_dir / "best.pt", map_location="cpu", weights_only=False
    )

    model_cfg = dict(cfg["model"])
    model_cfg["pretrained"] = False
    model = build_model(
        model_cfg,
        meta_dim=meta_proc.meta_dim,
        unknown_meta_vec=meta_proc.unknown_vector(),
        meta_blocks=meta_proc.field_blocks,
    ).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    return cfg, meta_proc, model, ckpt
