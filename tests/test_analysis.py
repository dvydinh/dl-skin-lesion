"""Sanity tests for the analysis pipeline (guide step 9) and fusion fitting (step 6)."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import paired_bootstrap as pb  # noqa: E402


def _preds(n_les=30, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for li in range(n_les):
        label = li % 3
        for k in range(1 + li % 2):
            for v in ("U", "F"):
                rows.append(
                    dict(variant=v, image_id=f"img{li}_{k}", lesion_id=f"L{li}", target=label,
                         pred=int(rng.integers(0, 3)), field_mask="111")
                )
    return pd.DataFrame(rows)


def test_identical_predictions_give_zero(tmp_path: Path) -> None:
    df = _preds()
    f = df[df.variant == "F"].copy()
    u = f.copy()
    u["variant"] = "U"
    path = tmp_path / "p.csv"
    pd.concat([u, f]).to_csv(path, index=False)
    out = tmp_path / "r.json"
    subprocess.run([sys.executable, str(ROOT / "scripts/paired_bootstrap.py"), "--preds", str(path),
                    "--a", "U", "--b", "F", "--B", "200", "--out", str(out)], check=True,
                   capture_output=True)
    import json
    r = json.loads(out.read_text())
    assert r["mean_delta"] == 0.0 and r["ci95_lesion_bootstrap"] == [0.0, 0.0]


def test_lesion_drawn_twice_keeps_multiplicity() -> None:
    tab = pd.DataFrame({"lesion_id": ["A", "A", "B"], "target": [0, 0, 1], "pred_a": 0, "pred_b": 0})
    by_class, rows_of = pb.lesion_index(tab)

    class FixedRng:
        def choice(self, ids, size, replace):
            return np.asarray([ids[0]] * size)

    by_class = {0: np.asarray(["A", "A"])}
    rows = pb.bootstrap_rows(by_class, rows_of, FixedRng())
    assert len(rows) == 4


def test_duplicate_id_raises() -> None:
    df = _preds()
    df = pd.concat([df, df.iloc[[0]]])
    with pytest.raises(ValueError):
        pb.paired_table(df, "U", "F")


def test_row_order_does_not_matter() -> None:
    df = _preds()
    t1 = pb.paired_table(df, "U", "F")
    t2 = pb.paired_table(df.sample(frac=1, random_state=3), "U", "F").loc[t1.index]
    assert (t1.values == t2.values).all()


def _fake_cache(path: Path, ids, ckpt="abc", fmask="111", seed=0):
    g = torch.Generator().manual_seed(seed)
    n = len(ids)
    pres = torch.ones(n, 3) if fmask == "111" else torch.zeros(n, 3)
    torch.save(
        {
            "image_id": list(ids), "lesion_id": [f"L{i}" for i in ids],
            "label": torch.randint(0, 7, (n,), generator=g),
            "presence": pres, "z_v": torch.randn(n, 7, generator=g), "z_m": torch.randn(n, 7, generator=g),
            "split": "x", "field_mask": fmask, "provenance": {"checkpoint_sha256": ckpt},
        },
        path,
    )


def test_fit_fusion_variants_end_to_end(tmp_path: Path) -> None:
    run = tmp_path / "run"
    run.mkdir()
    (run / "config.yaml").write_text(yaml.safe_dump({"loss": {"name": "logit_adjusted_focal", "tau": 1.0, "gamma": 1.5}}))
    calib = [tmp_path / "c111.pt", tmp_path / "c000.pt"]
    _fake_cache(calib[0], [f"a{i}" for i in range(200)], fmask="111")
    _fake_cache(calib[1], [f"a{i}" for i in range(200)], fmask="000", seed=1)
    ev = [tmp_path / "e111.pt", tmp_path / "e000.pt"]
    _fake_cache(ev[0], [f"b{i}" for i in range(100)], fmask="111", seed=2)
    _fake_cache(ev[1], [f"b{i}" for i in range(100)], fmask="000", seed=3)
    out = tmp_path / "out"
    subprocess.run(
        [sys.executable, str(ROOT / "scripts/fit_fusion_variants.py"), "--calib", *map(str, calib),
         "--eval", *map(str, ev), "--run-dir", str(run), "--out", str(out), "--steps", "20",
         "--splits-csv", str(ROOT / "data/processed/splits.csv")],
        check=True, capture_output=True,
    )
    preds = pd.read_csv(out / "predictions.csv", dtype={"field_mask": str})
    # With every field absent all variants must reproduce V exactly.
    p000 = preds[preds.field_mask == "000"]
    probs = [c for c in preds.columns if c.startswith("prob_")]
    v = p000[p000.variant == "V"].set_index("image_id")[probs]
    for name in ("F", "M", "U"):
        other = p000[p000.variant == name].set_index("image_id")[probs].loc[v.index]
        assert np.array_equal(v.to_numpy(), other.to_numpy()), name


def test_fit_rejects_mixed_checkpoints(tmp_path: Path) -> None:
    run = tmp_path / "run"
    run.mkdir()
    (run / "config.yaml").write_text(yaml.safe_dump({"loss": {"name": "ce"}}))
    _fake_cache(tmp_path / "c.pt", ["a"], ckpt="x")
    _fake_cache(tmp_path / "e.pt", ["b"], ckpt="y")
    res = subprocess.run(
        [sys.executable, str(ROOT / "scripts/fit_fusion_variants.py"), "--calib", str(tmp_path / "c.pt"),
         "--eval", str(tmp_path / "e.pt"), "--run-dir", str(run), "--out", str(tmp_path / "o"),
         "--splits-csv", str(ROOT / "data/processed/splits.csv")],
        capture_output=True,
    )
    assert res.returncode != 0

