import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from src.dataset import MetadataProcessor
from scripts.paired_bootstrap import paired_table

def test_nonfinite_fit_age():
    p = MetadataProcessor().fit(pd.DataFrame({"age":[42,float("inf")],"sex":["male"]*2,"localization":["back"]*2}))
    assert p.age_mean == 42

def test_mismatched_variant_lesions():
    df = pd.DataFrame(dict(image_id=["a","a"],lesion_id=["x","y"],variant=["U","F"],target=[0,0],pred=[0,0]))
    with pytest.raises(ValueError, match="lesion"):
        paired_table(df,"U","F")

def test_same_lesion_different_images(tmp_path):
    (tmp_path/"config.yaml").write_text(yaml.safe_dump({"loss":{"name":"ce"}}))
    for k in ("a","b"):
        torch.save(dict(image_id=[k],lesion_id=["shared"],label=torch.tensor([0]),presence=torch.ones(1,3),
                        z_v=torch.zeros(1,7),z_m=torch.zeros(1,7),field_mask="111",
                        provenance={"checkpoint_sha256":"same"}),tmp_path/f"{k}.pt")
    result = subprocess.run([sys.executable,str(ROOT/"scripts/fit_fusion_variants.py"),"--run-dir",str(tmp_path),
        "--calib",str(tmp_path/"a.pt"),"--eval",str(tmp_path/"b.pt"),"--out",str(tmp_path/"out")],capture_output=True,text=True)
    assert result.returncode != 0 and "share lesion_ids" in result.stderr
