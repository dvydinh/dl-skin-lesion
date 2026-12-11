"""Lesion-clustered, class-stratified paired bootstrap for a metric difference A - B.

Input: one or more predictions CSVs (one per seed) containing at least
variant, image_id, lesion_id, target, pred (e.g. output of fit_fusion_variants.py).
Rows are joined on image_id (+ field_mask if present). For each bootstrap draw,
lesions are resampled with replacement within each class; every image of a drawn
lesion is kept, with multiplicity. The same draw is used for every seed and both
variants. The reported interval is conditional on the trained seeds.

Example:
    python scripts/paired_bootstrap.py --preds s42/predictions.csv s123/predictions.csv \
        --a U --b F --field-mask 111 --metric balanced_accuracy --B 5000 --seed 2026
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score, f1_score

METRICS = {
    "balanced_accuracy": lambda y, p: balanced_accuracy_score(y, p),
    "macro_f1": lambda y, p: f1_score(y, p, average="macro", zero_division=0),
}


def paired_table(df: pd.DataFrame, a: str, b: str) -> pd.DataFrame:
    keys = ["image_id"] + (["field_mask"] if "field_mask" in df.columns else [])
    da = df[df["variant"] == a].set_index(keys)
    db = df[df["variant"] == b].set_index(keys)
    for name, d in ((a, da), (b, db)):
        if d.index.duplicated().any():
            raise ValueError(f"Duplicate keys for variant {name}")
    if set(da.index) != set(db.index):
        raise ValueError("Variants do not cover the same rows")
    db = db.loc[da.index]
    if da.empty or not da["lesion_id"].equals(db["lesion_id"]):
        raise ValueError("Empty pair or lesion ids disagree between variants")
    if not (da["target"].to_numpy() == db["target"].to_numpy()).all():
        raise ValueError("Targets disagree between variants")
    return pd.DataFrame(
        {
            "lesion_id": da["lesion_id"].to_numpy(),
            "target": da["target"].to_numpy(),
            "pred_a": da["pred"].to_numpy(),
            "pred_b": db["pred"].to_numpy(),
        },
        index=da.index,
    )


def lesion_index(tab: pd.DataFrame) -> tuple[dict[int, np.ndarray], dict[str, np.ndarray]]:
    les_label = tab.groupby("lesion_id")["target"].nunique()
    if (les_label > 1).any():
        raise ValueError("A lesion has more than one label")
    rows_of = {lid: np.asarray(idx) for lid, idx in tab.reset_index(drop=True).groupby("lesion_id").indices.items()}
    first = tab.reset_index(drop=True).groupby("lesion_id")["target"].first()
    by_class = {int(c): np.asarray(first[first == c].index) for c in sorted(first.unique())}
    return by_class, rows_of


def bootstrap_rows(by_class, rows_of, rng) -> np.ndarray:
    picked = [rng.choice(ids, size=len(ids), replace=True) for ids in by_class.values()]
    lesions = np.concatenate(picked)
    return np.concatenate([rows_of[l] for l in lesions])


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--preds", nargs="+", type=Path, required=True, help="One CSV per seed")
    ap.add_argument("--a", required=True)
    ap.add_argument("--b", required=True)
    ap.add_argument("--field-mask", default=None)
    ap.add_argument("--metric", default="balanced_accuracy", choices=list(METRICS))
    ap.add_argument("--B", type=int, default=5000)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    metric = METRICS[args.metric]
    tables = []
    for path in args.preds:
        df = pd.read_csv(path, dtype={"field_mask": str})
        if args.field_mask is not None:
            df = df[df["field_mask"] == args.field_mask]
        tables.append(paired_table(df, args.a, args.b))
    ref_index = tables[0].index
    if any(set(t.index) != set(ref_index) for t in tables):
        raise ValueError("Seeds cover different rows")
    tables = [t.loc[ref_index] for t in tables]
    for t in tables[1:]:
        if not t["target"].equals(tables[0]["target"]):
            raise ValueError("Seeds disagree on targets")
        if not (t["lesion_id"].to_numpy() == tables[0]["lesion_id"].to_numpy()).all():
            raise ValueError("Seeds disagree on lesion ids")

    y = tables[0]["target"].to_numpy()
    per_seed = [metric(y, t["pred_a"].to_numpy()) - metric(y, t["pred_b"].to_numpy()) for t in tables]
    point = float(np.mean(per_seed))

    by_class, rows_of = lesion_index(tables[0])
    rng = np.random.default_rng(args.seed)
    deltas = np.empty(args.B)
    for b in range(args.B):
        rows = bootstrap_rows(by_class, rows_of, rng)
        deltas[b] = np.mean(
            [metric(y[rows], t["pred_a"].to_numpy()[rows]) - metric(y[rows], t["pred_b"].to_numpy()[rows]) for t in tables]
        )
    lo, hi = np.quantile(deltas, [0.025, 0.975])
    sd_seed = float(np.std(per_seed, ddof=1)) if len(per_seed) > 1 else None
    result = {
        "contrast": f"{args.a} - {args.b}",
        "metric": args.metric,
        "field_mask": args.field_mask,
        "n_images": int(len(y)),
        "n_lesions": int(tables[0]["lesion_id"].nunique()),
        "n_seeds": len(tables),
        "per_seed_delta": per_seed,
        "mean_delta": point,
        "sd_delta_across_seeds_ddof1": sd_seed,
        "ci95_lesion_bootstrap": [float(lo), float(hi)],
        "B": args.B,
        "rng_seed": args.seed,
        "note": "CI resamples lesions (class-stratified) conditional on trained seeds.",
    }
    print(json.dumps(result, indent=2))
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())

