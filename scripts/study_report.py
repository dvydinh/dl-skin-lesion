"""Build descriptive revision tables and paired contrasts from completed evaluation files."""
from pathlib import Path
import argparse
import json
import subprocess
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.dataset import CLASS_NAMES
from src.metrics import compute_classification_metrics

def build(root, manifest, seeds, draws=5000):
    out = root / "tables"
    out.mkdir(exist_ok=True)
    df = pd.read_csv(manifest)
    target = df[df.split == "test"].set_index("image_id").sort_index()
    rows, classes, files = [], [], []
    def add(data, seed, variant, mask):
        data = data.set_index("image_id").sort_index()
        if not data.index.equals(target.index) or not data.target.equals(target.dx_idx) or not data.lesion_id.equals(target.lesion_id):
            raise ValueError("Evaluation rows disagree with the manifest")
        probs = data[[f"prob_{c}" for c in CLASS_NAMES]].to_numpy()
        if not np.isfinite(probs).all() or not np.allclose(probs.sum(1), 1, atol=1e-5):
            raise ValueError("Invalid probabilities")
        m = compute_classification_metrics(data.target, probs)
        # Predictions in B2's CSV are rounded. Use original full precision evaluation for B2 metrics.
        if variant == "B2":
            m = json.loads((root / "runs" / f"b2_s{seed}" / "test_metrics.json").read_text())["results_by_missing_rate"]["missing_0.00"]
        rows.append(dict(seed=seed, variant=variant, mask=mask,
                         **{k:v for k,v in m.items() if k not in {"per_class","confusion_matrix","loss","gate_mean"}}))
        for name, metrics in m["per_class"].items():
            classes.append(dict(seed=seed, variant=variant, mask=mask, diagnosis=name,
                                lesions=target.loc[target.dx == name,"lesion_id"].nunique(), **metrics))
    for seed in seeds:
        f = root / "fusion" / f"p2_s{seed}" / "predictions.csv"
        files.append(str(f))
        raw = pd.read_csv(f, dtype={"field_mask":str})
        for (var,mask), group in raw.groupby(["variant","field_mask"]):
            add(group,seed,var,mask)
        add(pd.read_csv(root / "runs" / f"b2_s{seed}" / "test_predictions.csv"),seed,"B2","111")
    all_rows = pd.DataFrame(rows)
    all_rows.to_csv(out / "per_seed.csv", index=False)
    pd.DataFrame(classes).to_csv(out / "per_class.csv", index=False)
    numeric = ["balanced_accuracy","macro_f1","macro_auroc","ece","malignant_mean_recall","accuracy"]
    all_rows.groupby(["variant","mask"])[numeric].agg(["mean","std"]).to_csv(out / "across_seeds.csv")
    for other in ("F","M"):
        subprocess.run([sys.executable,str(ROOT / "scripts/paired_bootstrap.py"),"--preds",*files,
                        "--a","U","--b",other,"--field-mask","111","--metric","balanced_accuracy",
                        "--B",str(draws),"--seed","2026","--out",str(out / f"U_minus_{other}.json")],check=True)

    commands = []
    for v in ("F","M"):
        result = json.loads((out / f"U_minus_{v}.json").read_text())
        lo, hi = result["ci95_lesion_bootstrap"]
        for suffix, value in (("Delta",result["mean_delta"]),("Low",lo),("High",hi)):
            commands.append(r"\newcommand{\DugU" + v + suffix + "}{" + f"{100*value:+.2f}" + "}")
    commands.append(r"\newcommand{\DugSeeds}{" + str(len(seeds)) + "}")
    (out / "revision_numbers.tex").write_text("\n".join(commands) + "\n", encoding="utf-8")

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,required=True)
    p.add_argument("--manifest",type=Path,required=True)
    p.add_argument("--seeds",type=int,nargs="+",required=True)
    p.add_argument("--draws",type=int,default=5000)
    args = p.parse_args()
    if len(set(args.seeds)) != len(args.seeds):
        p.error("Repeated seed")
    build(args.root,args.manifest,args.seeds,args.draws)
