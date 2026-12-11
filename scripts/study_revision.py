"""Build the A/B manifest or validate one revision export against its frozen inputs."""
from __future__ import annotations

import argparse
import hashlib
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.dataset import CLASS_NAMES, MetadataProcessor

def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as file:
        for block in iter(lambda: file.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()

def audit(df):
    fields = ["image_id", "lesion_id", "dx", "dx_idx", "split"]
    if df[fields].isna().any().any() or df.image_id.duplicated().any():
        raise ValueError("Empty identifier, label or role, or duplicate image")
    for col in ("dx", "split"):
        if df.groupby("lesion_id")[col].nunique().max() != 1:
            raise ValueError(f"Lesion has conflicting {col}")
    if not df.dx.map(dict(zip(CLASS_NAMES, range(7)))).equals(df.dx_idx):
        raise ValueError("Class order mismatch")
    for role, rows in df.groupby("split"):
        if set(rows.dx) != set(CLASS_NAMES):
            raise ValueError(f"{role} lacks a class")

def split(source, dest):
    df = pd.read_csv(source)
    audit(df)
    if set(df.split) != {"train", "val", "test"}:
        raise ValueError("Expected original train/val/test")
    val = df[df.split == "val"][["dx", "lesion_id"]].drop_duplicates()
    # Stable ordering even if pandas row order changes; odd class gives A one more lesion.
    chosen = []
    for _, rows in val.groupby("dx"):
        ids = sorted(rows.lesion_id, key=lambda x: hashlib.sha256(("study42|" + x).encode()).digest())
        chosen.extend(ids[:len(ids)//2])
    df.loc[df.lesion_id.isin(chosen), "split"] = "calib"
    audit(df)
    Path(dest).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(dest, index=False, lineterminator="\n")
    print(df.groupby(["split","dx"]).agg(images=("image_id","size"),lesions=("lesion_id","nunique")))
    print(digest(dest))

def validate_caches(run, manifest, cache_dir, role, masks):
    if role not in {"calib","val","test"}:
        raise ValueError(f"Unknown role {role}")
    df = pd.read_csv(manifest)
    audit(df)
    truth = df[df.split == role].set_index("image_id")
    if truth.empty:
        raise ValueError(f"No data for {role}")
    proc = MetadataProcessor.load(run / "metadata_processor.json")
    provenance = dict(checkpoint_sha256=digest(run / "best.pt"),
                      splits_sha256=digest(manifest), processor_sha256=digest(run / "metadata_processor.json"),
                      class_order=CLASS_NAMES)
    ref = None
    for m in masks:
        c = torch.load(cache_dir / f"{role}_mask{m}.pt", map_location="cpu", weights_only=False)
        if c["split"] != role or c["field_mask"] != m or any(c["provenance"][k] != v for k,v in provenance.items()):
            raise ValueError(f"Wrong export origin for {role}/{m}")
        ids = c["image_id"]
        if len(ids) != len(set(ids)) or set(ids) != set(truth.index):
            raise ValueError("Cache does not match manifest images")
        rows = truth.loc[ids]
        if rows.lesion_id.tolist() != c["lesion_id"] or rows.dx_idx.tolist() != c["label"].tolist():
            raise ValueError("Cache targets or lesion IDs disagree")
        natural = np.stack([proc.transform_row(r.age,r.sex,r.localization)[1] for r in rows.itertuples()])
        if not np.array_equal(natural * np.array(list(m),dtype=int), c["presence"].numpy()):
            raise ValueError("Effective mask disagrees with source fields")
        for key in ("z_v","z_m"):
            if c[key].shape != (len(ids),7) or not torch.isfinite(c[key]).all():
                raise ValueError("Invalid branch logits")
        sorted_visual = c["z_v"][np.argsort(ids)]
        if ref is None:
            ref = sorted_visual
        elif not torch.allclose(ref, sorted_visual, atol=1e-6, rtol=1e-5):
            raise ValueError("Visual logits vary across metadata masks")

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("destination", type=Path)
    args = p.parse_args()
    split(args.source, args.destination)
