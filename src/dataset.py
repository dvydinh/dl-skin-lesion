"""Dataset, transforms, and leakage-free metadata processor for HAM10000."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms

CLASS_NAMES = ["akiec", "bcc", "bkl", "df", "mel", "nv", "vasc"]
MALIGNANT_INDICES = [0, 1, 4]  # akiec, bcc, mel
MISSING_TOKENS = {"", "na", "nan", "null", "none", "unknown"}

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def _is_missing(val: Any) -> bool:
    if val is None:
        return True
    if isinstance(val, float) and math.isnan(val):
        return True
    return str(val).strip().lower() in MISSING_TOKENS


ALL_FIELD_MASKS = ["000", "100", "010", "001", "110", "101", "011", "111"]


def parse_field_mask(mask: str | None) -> tuple[bool, bool, bool] | None:
    """Parse an (age, sex, localization) allowed-field bitstring such as "101"."""
    if mask is None:
        return None
    mask = str(mask).strip()
    if len(mask) != 3 or any(ch not in "01" for ch in mask):
        raise ValueError(f"Field mask must be a 3-char bitstring like '101', got {mask!r}")
    return (mask[0] == "1", mask[1] == "1", mask[2] == "1")


class MetadataProcessor:
    """Leakage-free clinical metadata encoder fit strictly on training rows."""

    def __init__(
        self,
        age_median: float = 50.0,
        age_mean: float = 50.0,
        age_std: float = 15.0,
        sex_vocab: list[str] | None = None,
        loc_vocab: list[str] | None = None,
    ) -> None:
        self.age_median = float(age_median)
        self.age_mean = float(age_mean)
        self.age_std = max(float(age_std), 1e-6)
        self.sex_vocab = sex_vocab or ["female", "male", "unknown"]
        self.loc_vocab = loc_vocab or ["unknown"]
        self._sex_to_idx = {k: i for i, k in enumerate(self.sex_vocab)}
        self._loc_to_idx = {k: i for i, k in enumerate(self.loc_vocab)}

    @property
    def meta_dim(self) -> int:
        return 2 + len(self.sex_vocab) + len(self.loc_vocab)

    @property
    def field_blocks(self) -> tuple[tuple[int, int], tuple[int, int], tuple[int, int]]:
        """Column ranges [start, stop) of (age, sex, localization) in meta_vec."""
        sex_start = 2
        loc_start = sex_start + len(self.sex_vocab)
        return ((0, 2), (sex_start, loc_start), (loc_start, self.meta_dim))

    def fit(self, train_df: pd.DataFrame) -> "MetadataProcessor":
        """Fit age statistics and categorical vocabularies on train_df only."""
        ages: list[float] = []
        for raw_age in train_df["age"].tolist():
            if not _is_missing(raw_age):
                try:
                    age = float(raw_age)
                    if math.isfinite(age):
                        ages.append(age)
                except (TypeError, ValueError):
                    continue

        if ages:
            age_arr = np.asarray(ages, dtype=np.float64)
            self.age_median = float(np.median(age_arr))
            self.age_mean = float(np.mean(age_arr))
            self.age_std = max(float(np.std(age_arr)), 1e-6)

        sex_vals = {"unknown"}
        for v in train_df["sex"].tolist():
            if not _is_missing(v):
                sex_vals.add(str(v).strip().lower())
        self.sex_vocab = sorted(sex_vals)

        loc_vals = {"unknown"}
        for v in train_df["localization"].tolist():
            if not _is_missing(v):
                loc_vals.add(str(v).strip().lower())
        self.loc_vocab = sorted(loc_vals)

        self._sex_to_idx = {k: i for i, k in enumerate(self.sex_vocab)}
        self._loc_to_idx = {k: i for i, k in enumerate(self.loc_vocab)}
        return self

    def transform_row(
        self,
        age_val: Any,
        sex_val: Any,
        loc_val: Any,
        drop_age: bool = False,
        drop_sex: bool = False,
        drop_loc: bool = False,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Encode a single row into (meta_vec, meta_mask) float32 arrays."""
        has_age = not drop_age and not _is_missing(age_val)
        age_z = 0.0
        if has_age:
            try:
                age_f = float(age_val)
            except (TypeError, ValueError):
                age_f = float("nan")
            if math.isfinite(age_f):
                age_z = (age_f - self.age_mean) / self.age_std
            else:
                has_age = False

        # Out-of-vocabulary categories are mapped to "unknown" AND flagged absent.
        has_sex = not drop_sex and not _is_missing(sex_val)
        sex_key = str(sex_val).strip().lower() if has_sex else "unknown"
        if sex_key not in self._sex_to_idx or sex_key == "unknown":
            sex_key = "unknown"
            has_sex = False

        has_loc = not drop_loc and not _is_missing(loc_val)
        loc_key = str(loc_val).strip().lower() if has_loc else "unknown"
        if loc_key not in self._loc_to_idx or loc_key == "unknown":
            loc_key = "unknown"
            has_loc = False

        meta_vec = np.zeros(self.meta_dim, dtype=np.float32)
        meta_vec[0] = np.float32(age_z)
        meta_vec[1] = np.float32(0.0 if has_age else 1.0)
        sex_offset = 2
        meta_vec[sex_offset + self._sex_to_idx[sex_key]] = 1.0
        loc_offset = sex_offset + len(self.sex_vocab)
        meta_vec[loc_offset + self._loc_to_idx[loc_key]] = 1.0

        meta_mask = np.asarray(
            [1.0 if has_age else 0.0, 1.0 if has_sex else 0.0, 1.0 if has_loc else 0.0],
            dtype=np.float32,
        )
        return meta_vec, meta_mask

    def unknown_vector(self) -> np.ndarray:
        """Return the canonical neutral vector when all metadata fields are missing."""
        vec, _ = self.transform_row(None, None, None, drop_age=True, drop_sex=True, drop_loc=True)
        return vec

    def to_dict(self) -> dict[str, Any]:
        return {
            "age_median": self.age_median,
            "age_mean": self.age_mean,
            "age_std": self.age_std,
            "sex_vocab": self.sex_vocab,
            "loc_vocab": self.loc_vocab,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "MetadataProcessor":
        return cls(
            age_median=data["age_median"],
            age_mean=data["age_mean"],
            age_std=data["age_std"],
            sex_vocab=list(data["sex_vocab"]),
            loc_vocab=list(data["loc_vocab"]),
        )

    def save(self, path: str | Path) -> None:
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with out_path.open("w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, indent=2)

    @classmethod
    def load(cls, path: str | Path) -> "MetadataProcessor":
        with Path(path).open("r", encoding="utf-8") as f:
            return cls.from_dict(json.load(f))


def build_transforms(img_size: int = 224, is_train: bool = True) -> transforms.Compose:
    """Build torchvision image transforms for training or evaluation."""
    if is_train:
        return transforms.Compose(
            [
                transforms.Resize((img_size, img_size)),
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.RandomVerticalFlip(p=0.5),
                transforms.RandomRotation(degrees=20),
                transforms.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.15, hue=0.02),
                transforms.ToTensor(),
                transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
            ]
        )
    return transforms.Compose(
        [
            transforms.Resize((img_size, img_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )


class HAM10000Dataset(Dataset):
    """PyTorch Dataset returning image tensor, encoded metadata, mask, and label."""

    def __init__(
        self,
        df: pd.DataFrame,
        data_dir: str | Path,
        meta_processor: MetadataProcessor,
        transform: transforms.Compose,
        eval_missing_meta_rate: float = 0.0,
        eval_mask_seed: int = 42,
        eval_field_mask: str | None = None,
    ) -> None:
        self.df = df.reset_index(drop=True)
        self.data_dir = Path(data_dir)
        self.meta_processor = meta_processor
        self.transform = transform
        self.eval_missing_meta_rate = float(eval_missing_meta_rate)
        self.eval_mask_seed = int(eval_mask_seed)
        # Allowed-field bitmask in (age, sex, localization) order, e.g. "101".
        # Effective presence is m' = m_natural * allowed; dropped fields are
        # encoded exactly as unknown. None means keep natural metadata.
        self.eval_allowed = parse_field_mask(eval_field_mask)
        self._image_index: dict[str, Path] | None = None
        if len(self.df) > 0 and not (self.data_dir / str(self.df.iloc[0]["rel_path"])).is_file():
            image_exts = {".jpg", ".jpeg", ".png"}
            self._image_index = {}
            for path in self.data_dir.rglob("*"):
                if "processed" in path.parts:
                    continue
                if path.is_file() and path.suffix.lower() in image_exts:
                    self._image_index[path.stem] = path

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        row = self.df.iloc[idx]
        if self._image_index is not None:
            img_path = self._image_index[str(row["image_id"])]
        else:
            img_path = self.data_dir / str(row["rel_path"])
        with Image.open(img_path) as img:
            image = self.transform(img.convert("RGB"))

        drop_all = False
        if self.eval_missing_meta_rate >= 1.0:
            drop_all = True
        elif self.eval_missing_meta_rate > 0.0:
            rng = np.random.default_rng(self.eval_mask_seed + idx)
            drop_all = bool(rng.random() < self.eval_missing_meta_rate)

        drop_age = drop_sex = drop_loc = drop_all
        if self.eval_allowed is not None:
            drop_age = drop_age or not self.eval_allowed[0]
            drop_sex = drop_sex or not self.eval_allowed[1]
            drop_loc = drop_loc or not self.eval_allowed[2]

        meta_vec, meta_mask = self.meta_processor.transform_row(
            row.get("age"),
            row.get("sex"),
            row.get("localization"),
            drop_age=drop_age,
            drop_sex=drop_sex,
            drop_loc=drop_loc,
        )

        return {
            "image": image,
            "meta": torch.from_numpy(meta_vec),
            "meta_mask": torch.from_numpy(meta_mask),
            "label": int(row["dx_idx"]),
            "image_id": str(row["image_id"]),
            "lesion_id": str(row["lesion_id"]),
        }
