"""Classification metrics, calibration error, and inference efficiency measurement."""

from __future__ import annotations

import time
from typing import Any, Sequence

import numpy as np
import torch
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
    roc_auc_score,
)

from src.dataset import CLASS_NAMES, MALIGNANT_INDICES


def compute_ece(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 15) -> float:
    """Compute 15-bin Expected Calibration Error (ECE)."""
    confidences = np.max(y_prob, axis=1)
    predictions = np.argmax(y_prob, axis=1)
    accuracies = (predictions == y_true).astype(np.float64)

    bin_boundaries = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    total = float(len(y_true))
    if total == 0:
        return 0.0

    for i in range(n_bins):
        low, high = bin_boundaries[i], bin_boundaries[i + 1]
        if i == 0:
            in_bin = (confidences >= low) & (confidences <= high)
        else:
            in_bin = (confidences > low) & (confidences <= high)
        count = int(np.sum(in_bin))
        if count > 0:
            avg_conf = float(np.mean(confidences[in_bin]))
            avg_acc = float(np.mean(accuracies[in_bin]))
            ece += (count / total) * abs(avg_acc - avg_conf)
    return float(ece)


def compute_classification_metrics(
    y_true: Sequence[int] | np.ndarray,
    y_prob: np.ndarray,
    class_names: Sequence[str] = CLASS_NAMES,
) -> dict[str, Any]:
    """Compute primary and supporting metrics for 7-class HAM10000 evaluation."""
    y_true_arr = np.asarray(y_true, dtype=np.int64)
    y_prob_arr = np.asarray(y_prob, dtype=np.float64)
    y_pred_arr = np.argmax(y_prob_arr, axis=1)
    num_classes = len(class_names)
    labels = list(range(num_classes))

    macro_f1 = float(f1_score(y_true_arr, y_pred_arr, labels=labels, average="macro", zero_division=0))
    bal_acc = float(balanced_accuracy_score(y_true_arr, y_pred_arr))
    acc = float(accuracy_score(y_true_arr, y_pred_arr))

    precision, recall, f1, support = precision_recall_fscore_support(
        y_true_arr, y_pred_arr, labels=labels, zero_division=0
    )

    per_class: dict[str, dict[str, float | int]] = {}
    for idx, name in enumerate(class_names):
        per_class[name] = {
            "precision": round(float(precision[idx]), 6),
            "recall": round(float(recall[idx]), 6),
            "f1": round(float(f1[idx]), 6),
            "support": int(support[idx]),
        }

    malignant_recalls = [
        float(recall[idx]) for idx in MALIGNANT_INDICES if int(support[idx]) > 0
    ]
    malignant_mean_recall = (
        float(np.mean(malignant_recalls)) if malignant_recalls else 0.0
    )

    macro_auroc: float | None = None
    if len(np.unique(y_true_arr)) == num_classes:
        try:
            macro_auroc = float(
                roc_auc_score(y_true_arr, y_prob_arr, multi_class="ovr", average="macro")
            )
        except ValueError:
            macro_auroc = None

    ece = compute_ece(y_true_arr, y_prob_arr, n_bins=15)
    cm = confusion_matrix(y_true_arr, y_pred_arr, labels=labels).tolist()

    return {
        "macro_f1": round(macro_f1, 6),
        "balanced_accuracy": round(bal_acc, 6),
        "accuracy": round(acc, 6),
        "macro_auroc": round(macro_auroc, 6) if macro_auroc is not None else None,
        "ece": round(ece, 6),
        "malignant_mean_recall": round(malignant_mean_recall, 6),
        "per_class": per_class,
        "confusion_matrix": cm,
    }


@torch.inference_mode()
def measure_efficiency(
    model: torch.nn.Module,
    img_size: int,
    meta_dim: int,
    device: torch.device,
    batch_size: int = 1,
    num_warmup: int = 10,
    num_iters: int = 30,
    precision: str = "fp32",
) -> dict[str, Any]:
    """Measure parameter counts, per-image inference latency, and peak VRAM.

    Protocol: model.eval() + inference_mode, synthetic input already on device
    (excludes data loading, preprocessing, host-device transfer and model load),
    explicit precision (fp32, or fp16 autocast on CUDA), GPU synchronised around
    every timed forward. Mean and median per-image latency are reported.
    """
    model.eval()
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    dummy_img = torch.randn(batch_size, 3, img_size, img_size, device=device)
    dummy_meta = torch.zeros(batch_size, meta_dim, device=device)
    dummy_mask = torch.ones(batch_size, 3, device=device)

    use_cuda = device.type == "cuda"
    use_fp16 = precision == "fp16" and use_cuda
    if use_cuda:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)

    def _forward() -> None:
        with torch.autocast("cuda", dtype=torch.float16, enabled=use_fp16):
            _ = model(dummy_img, dummy_meta, dummy_mask)

    for _ in range(num_warmup):
        _forward()
    if use_cuda:
        torch.cuda.synchronize(device)

    times_ms: list[float] = []
    for _ in range(num_iters):
        if use_cuda:
            torch.cuda.synchronize(device)
        t0 = time.perf_counter()
        _forward()
        if use_cuda:
            torch.cuda.synchronize(device)
        times_ms.append((time.perf_counter() - t0) * 1000.0 / batch_size)

    latency_ms_per_image = float(np.mean(times_ms))
    latency_median = float(np.median(times_ms))
    peak_vram_mb = (
        float(torch.cuda.max_memory_allocated(device) / (1024.0 * 1024.0))
        if use_cuda
        else 0.0
    )

    return {
        "total_params": int(total_params),
        "trainable_params": int(trainable_params),
        "latency_ms_per_image": round(latency_ms_per_image, 3),
        "latency_ms_per_image_median": round(latency_median, 3),
        "precision": "fp16_autocast" if use_fp16 else "fp32",
        "num_warmup": int(num_warmup),
        "num_iters": int(num_iters),
        "timing_scope": "model forward only, input resident on device",
        "peak_vram_mb": round(peak_vram_mb, 2),
        "device": torch.cuda.get_device_name(device) if use_cuda else "cpu",
        "batch_size": int(batch_size),
        "img_size": int(img_size),
    }
