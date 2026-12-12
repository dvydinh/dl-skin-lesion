## Earlier fusion benchmark

The following documentation and legacy summary tables refer to the earlier fusion study with its own selection protocol.

<div align="center">

# 🔬 HAM10000 Skin Lesion Classification

### Decoupled Uncertainty-Gated Clinical Prior Fusion on Imbalanced Dermoscopy

[![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)](#quickstart)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.6%2Bcu124-EE4C2C?logo=pytorch&logoColor=white)](#models--architecture)
[![timm](https://img.shields.io/badge/timm-1.0.31-FF8C00)](#models--architecture)
[![Experiments](https://img.shields.io/badge/runs-18%20%2F%203%20seeds-2EA44F)](#results)
[![Best Bal. Acc](https://img.shields.io/badge/best%20bal.%20acc-0.7739-7C3AED)](#results)
[![License: MIT](https://img.shields.io/badge/License-MIT-F1C40F.svg)](LICENSE)

*Course Research Project · Faculty of Computer Science & Engineering · HCMUT*

</div>

> **TL;DR:** Reproducible PyTorch benchmark across **18 controlled runs** for 7-class skin lesion diagnosis on **HAM10000** (`10,015` images, `7,470` lesions) under a strict lesion-grouped split. Replacing cross-entropy with **Logit-Adjusted Focal Loss (`B2`)** boosts Balanced Accuracy by `+5.86%`, while joint end-to-end FiLM gating (`P1`, `+419,911` params) hurts test Macro-F1. Our **Decoupled Uncertainty-Gated Clinical Prior Fusion (`P2: DUG-CPF`, `+2,189` params)** reaches the best 3-seed **Balanced Accuracy (`0.7739 ± 0.0065`)**, steady **Malignant Recall (`0.7342 ± 0.0073`)**, and holds `0.7254 ± 0.0067` Macro-F1 even when 100% of patient metadata is dropped.

## Course Information

| Item | Details |
|---|---|
| Course | Deep Learning and Applications: Project Assignment (Deep Learning Bootcamp) |
| Course Code | CO3133 |
| Semester / Academic Year | Semester I, 2026–2027 |
| Institution | Faculty of Computer Science & Engineering, HCMUT |

### Project Objectives

1. Audit HAM10000 (`10,015` dermoscopic images + clinical metadata) for class skew, missing attributes, and multi-image lesion duplication.
2. Enforce a leakage-free `70 / 15 / 15` lesion-grouped split and train-only metadata scaling across all baselines, ablations, and proposed models.
3. Diagnose why joint multimodal fusion degrades generalization on `5,230` training lesions and design a decoupled uncertainty-gated alternative (`P2`).
4. Evaluate generalization across three random seeds, `0%–100%` missing-metadata stress tests, synthetic clinical image corruptions, and Grad-CAM error analysis.

### Author

| Name | Student ID | Email |
|---|---:|---|
| Dương Lê Nhật Duy | 2352171 | @hcmut.edu.vn |
| Trần Thiên Lộc    | 2352715 | @hcmut.edu.vn |
| Đinh Đoàn Vy      | 2353350 | @hcmut.edu.vn |

## Highlights

| | |
|---|---|
| 📦 **Audited dataset** | Verified all `10,015` RGB images (`600×450`) and `7,470` unique lesions with `0` missing files and `0` conflicting labels; `58.3x` image-level (`74.01x` lesion-level) class skew. |
| 🛡️ **Leakage-free splits** | `26.18%` of lesions (`1,956 / 7,470`) have 2–6 photographs; grouped stratified splitting guarantees `0` `lesion_id` or `image_id` overlap across `train`, `val`, and `test`. |
| 🧪 **Disciplined evaluation** | Metadata statistics, `LA-Focal` class priors, early stopping, and `P2`'s 6-parameter gate are fit/calibrated strictly on `train`/`val`; `test` (`1,485` images) stays locked until evaluation. |
| 🧠 **Fair multi-seed comparison** | All 8 configurations (`B1–B3`, `P1`, `A1–A3`, `P2`) share `convnext_tiny`, identical augmentations, optimizer, effective batch size `32`, and 3 seeds (`42, 123, 2026`) for main models. |
| 🔎 **Interpretable & stress-tested** | Evaluated under `0%–100%` missing metadata, synthetic blur/lighting/hair-vignette noise, 15-bin calibration error (ECE), and `ConvNeXt` Grad-CAM overlays. |
| ✅ **Reproducible** | Modular `src/` package, resumable orchestrator (`run_experiments.py`), unit tests (`verify_pipeline.py`), Kaggle notebook, and complete report logs. |

## Results

Evaluated on the held-out `1,485`-image lesion-grouped test set across **three random seeds** (`42`, `123`, `2026`, reported as `mean ± std`):

| Model | Loss | Added Params | Macro-F1 | Balanced Acc. | Malignant Recall | ECE ($\downarrow$) | F1 @ 100% Missing Meta | T4 Latency |
|---|---|--:|--:|--:|--:|--:|--:|--:|
| **B1** (`ImageOnlyNet`) | CE | `0` | `0.7290 ± 0.0101` | `0.7127 ± 0.0160` | `0.6876 ± 0.0086` | `0.1335` | `0.7290 ± 0.0101` | `6.07–6.14 ms` |
| **B2** (`ImageOnlyNet`) | LA-Focal | `0` | **`0.7406 ± 0.0301`** | `0.7713 ± 0.0367` | `0.7120 ± 0.0546` | **`0.0871`** | **`0.7406 ± 0.0301`** | `6.34–6.74 ms` |
| **B3** (`NaiveConcatFusionNet`) | LA-Focal | `+6,208` | `0.7235 ± 0.0180` | `0.7582 ± 0.0217` | **`0.7397 ± 0.0136`** | `0.0920` | `0.7132 ± 0.0193` | `6.14–6.34 ms` |
| **P1** (`ReliabilityGatedFusionNet`, V1) | LA-Focal | `+419,911` | `0.7177 ± 0.0043` | `0.7443 ± 0.0046` | `0.6974 ± 0.0262` | `0.1009` | `0.7105 ± 0.0102` | `6.41–6.68 ms` |
| **P2** (`DecoupledUncertaintyGatedNet`, V2) | LA-Focal | **`+2,189`** | `0.7269 ± 0.0131` | **`0.7739 ± 0.0065`** | `0.7342 ± 0.0073` | `0.0946` | `0.7254 ± 0.0067` | `6.53–6.88 ms` |

- **Main trade-off:** Image-only `B2` gets the highest 3-seed average Macro-F1 (`0.7406`), but fluctuates heavily across seeds (`seed=2026` drops to `0.7058` Macro-F1 and `0.6506` Malignant Recall). `P2` reaches the best Balanced Accuracy (`0.7739 ± 0.0065`, `5.6x` lower std than `B2`), steady Malignant Recall (`0.7342 ± 0.0073`, `7.5x` lower std than `B2`), and loses only `-0.0015` Macro-F1 at `100%` missing metadata (vs. `-0.0103` for `B3`).
- **Clinical image corruptions (`seed=42`, Macro-F1 / Balanced Acc.):**

| Model | Clean | Blur (`sigma=1.5`) | Illum. Shift | Hair + Vignette |
|---|--:|--:|--:|--:|
| **B1** (`Image + CE`) | `0.7352 / 0.7113` | `0.5462 / 0.5425` | `0.7152 / 0.6812` | `0.6912 / 0.6597` |
| **B2** (`Image + LA-Focal`) | **`0.7587`** / `0.7767` | `0.6268 / 0.6589` | **`0.7305 / 0.7374`** | **`0.7043`** / `0.7103` |
| **B3** (`Naive Concat`) | `0.7088 / 0.7393` | `0.5898 / 0.5960` | `0.7059 / 0.7147` | `0.7003 / 0.7046` |
| **P1** (`Gated FiLM V1`) | `0.7226 / 0.7459` | **`0.6450 / 0.6680`** | `0.7250 / 0.7312` | `0.7005 / 0.7234` |
| **P2** (`Decoupled UGF`) | `0.7377` / **`0.7783`** | `0.6007 / 0.6388` | `0.7092 / 0.7264` | `0.6992` / **`0.7309`** |

- **Grad-CAM rescue:** On ambiguous melanoma `ISIC_0025891` (female, 65y, lower extremity), both `B1` and `P2`'s visual-only branch predicted `nv`, whereas `P2`'s gated clinical prior recovered `mel`.

<p align="center">
  <img src="paper/figures/fig2_robustness_multiseed.png" alt="3-Seed Comparison and Missing Metadata Stress Test" width="49%" />
  <img src="paper/figures/fig3_confusion_perclass.png" alt="Confusion Matrix and Per-Class Recall" width="49%" />
</p>
<p align="center">
  <img src="paper/figures/fig5_gradcam_error_analysis.png" alt="Grad-CAM Error Analysis" width="85%" />
</p>

## Pipeline

```mermaid
flowchart LR
    A[HAM10000<br/>10,015 imgs · 7,470 lesions] --> B[Audit integrity<br/>0 missing · 0 label conflicts]
    B --> C[Group by lesion_id<br/>26.18% multi-view lesions]
    C --> D[Train / Val / Test<br/>7,027 / 1,503 / 1,485]
    D --> E[Fit metadata scaler<br/>on train split only]
    E --> F[B1-B3 · P1 · A1-A3 · P2<br/>18 runs on ConvNeXt-Tiny]
    F --> G[Select best ckpt & fit<br/>6-param gate on val]
    G --> H[Locked test eval<br/>0-100% missing meta]
    H --> I[Corruptions · Calibration<br/>Grad-CAM · LNCS Paper]
```

| Split | Images | Unique Lesions | Purpose |
|---|--:|--:|---|
| Train (`70.0%`) | 7,027 | 5,230 | Fit metadata encoders, class priors, and model weights |
| Validation (`15.0%`) | 1,503 | 1,120 | Early stopping, independent `e_v`/`e_m` selection, and 6-param gate calibration |
| Test (`14.8%`) | 1,485 | 1,120 | Final held-out evaluation, missing-metadata sweep, and corruption tests |

Inputs use the `224×224` RGB dermoscopic image and three screening attributes (`age`, `sex`, `localization`). Post-hoc workflow metadata (`dx_type`) is excluded from features.

## Models & Architecture

![Architecture Comparison P1 vs P2](paper/figures/fig0_architecture.png)

- **V1 Diagnosis (`P1`):** Adding a 768-d FiLM gate (`+419,911` params) on `5,230` lesions perturbed pretrained `ConvNeXt-Tiny` representations, saturated near `g ≈ 0.51`, and increased validation-to-test overfitting.
- **V2 Solution (`P2: Decoupled UGF`):** Separates the visual encoder (`z_vis`) and regularized 2-layer metadata MLP (`z_meta`, Modality Dropout `p=0.3`, `+2,189` params) under decoupled `LA-Focal` losses (`L_vis + 0.5 * L_meta`), keeps independent best checkpoints (`e_v`, `e_m`), and calibrates 6 scalar gate parameters on validation logits so `z_fused == z_vis` whenever metadata is absent (`m = 0`).

| ID | Config | Architecture | Loss | ModDrop | Gate | +Params | Seeds |
|---|---|---|---|--:|---|--:|---|
| **B1** | [`configs/b1_convnext_ce.yaml`](configs/b1_convnext_ce.yaml) | `ImageOnlyNet` | Cross-Entropy | `0.0` | No | `0` | `42, 123, 2026` |
| **B2** | [`configs/b2_convnext_la_focal.yaml`](configs/b2_convnext_la_focal.yaml) | `ImageOnlyNet` | LA-Focal | `0.0` | No | `0` | `42, 123, 2026` |
| **B3** | [`configs/b3_naive_concat.yaml`](configs/b3_naive_concat.yaml) | `NaiveConcatFusionNet` | LA-Focal | `0.0` | No | `+6,208` | `42, 123, 2026` |
| **P1** | [`configs/p1_proposed_rgf.yaml`](configs/p1_proposed_rgf.yaml) | `ReliabilityGatedFusionNet` | LA-Focal | `0.3` | `768-d` | `+419,911` | `42, 123, 2026` |
| **A1** | [`configs/a1_no_moddrop.yaml`](configs/a1_no_moddrop.yaml) | `ReliabilityGatedFusionNet` | LA-Focal | `0.0` | `768-d` | `+419,911` | `42` |
| **A2** | [`configs/a2_ce_loss.yaml`](configs/a2_ce_loss.yaml) | `ReliabilityGatedFusionNet` | Cross-Entropy | `0.3` | `768-d` | `+419,911` | `42` |
| **A3** | [`configs/a3_no_gate.yaml`](configs/a3_no_gate.yaml) | `ReliabilityGatedFusionNet` | LA-Focal | `0.3` | Off | `+111,175` | `42` |
| **P2** | [`configs/p2_dug_cpf.yaml`](configs/p2_dug_cpf.yaml) | `DecoupledUncertaintyGatedNet` | LA-Focal | `0.3` | `6-param` | **`+2,189`** | `42, 123, 2026` |

## Quickstart

### Local Windows / Linux

Download `HAM10000_metadata.csv`, `HAM10000_images_part_1.zip`, and `HAM10000_images_part_2.zip` from [Kaggle](https://www.kaggle.com/datasets/kmader/skin-cancer-mnist-ham10000) or [Harvard Dataverse](https://dataverse.harvard.edu/dataset.xhtml?persistentId=doi:10.7910/DVN/DBW86T) and extract into `data/`. Tested with Python `3.11.9`, PyTorch `2.6.0+cu124`, and `timm 1.0.31`:

```powershell
git clone https://github.com/duty00/dl-skin-lesion.git
cd dl-skin-lesion

python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt

# Step 1 & 2: Audit data and verify lesion-grouped splits
python scripts/inspect_ham10000.py --data-dir data --out reports/eda_summary.json
python scripts/create_splits.py --data-dir data --out-csv data/processed/splits.csv --report reports/split_summary.json --seed 42

# Step 3: Train & evaluate (example on 4 GB VRAM; use --suite main/multiseed/v2 for full sweeps)
python src/train.py --config configs/p2_dug_cpf.yaml --seed 42 --batch-size 16 --grad-accum-steps 2
python src/evaluate.py --run-dir runs/p2_dug_cpf_s42 --split test --missing-meta-rates 0.0 0.25 0.5 1.0 --measure-efficiency
```

### Kaggle GPU (`T4 x2` / `P100`)

1. Open [`notebooks/legacy/kaggle_run_ham10000.ipynb`](notebooks/legacy/kaggle_run_ham10000.ipynb) on Kaggle and attach `kmader/skin-cancer-mnist-ham10000`.
2. Enable **GPU**, **Internet ON**, and **Persistence: Files only**.
3. Run Cells 1–6 (resumable via `scripts/run_experiments.py`; completed checkpoints and metric JSONs are skipped automatically).

## Verification & Artifacts

```powershell
# Unit checks (all 5 architectures, CE & LA-Focal losses, AMP backward, exact 0%-meta fallback)
python scripts/verify_pipeline.py

# Recompute all 18-run summary tables from saved runs/
python scripts/run_experiments.py --summarize-only

# Evaluate synthetic corruptions & regenerate paper figures (requires seed-42 best.pt)
python scripts/eval_corruptions.py
python scripts/generate_arch_diagram.py
python scripts/generate_paper_figures.py
python scripts/generate_dynamics_figure.py
```

| Artifact | Contents |
|---|---|
| [`reports/eda_summary.json`](reports/eda_summary.json) | Image-CSV alignment, class skew, missing metadata counts |
| [`reports/split_summary.json`](reports/split_summary.json) | Train/val/test counts and `leakage_check: PASSED` |
| [`reports/summary_main.csv`](reports/summary_main.csv) | Test metrics, params, T4 latency, and VRAM across all 18 runs |
| [`reports/summary_missing_meta.csv`](reports/summary_missing_meta.csv) | `0% / 25% / 50% / 100%` missing-metadata stress-test scores |
| [`reports/summary_multiseed.csv`](reports/summary_multiseed.csv) | 3-seed `mean ± std` across `B1–B3`, `P1`, and `P2` |
| [`reports/corruption_summary.csv`](reports/corruption_summary.csv) | Clean, blur, illumination-shift, and hair+vignette scores |
| [`reports/gradcam_cases.json`](reports/gradcam_cases.json) | Selected test Grad-CAM success/failure case records |

## Revision in progress (`study/dug-cpf-revision`)

> [!WARNING]
> The loss gradient and partial-metadata masking were fixed after commit `a3a4a22`.
> All numbers in `reports/` and `paper/` come from that commit and are **not yet
> regenerated**. See [`experiments/CHANGELOG.md`](experiments/CHANGELOG.md) and the
> draft protocol [`experiments/protocol.md`](experiments/protocol.md).

```bash
# Unit tests: loss gradient, field-masking leakage, m=000 fallback, analysis & revision checks
python -m pytest -q tests

# Rebuild lesion-grouped A/B study manifest (train / val A / calib B / historical test)
python scripts/study_revision.py data/processed/splits.csv data/processed/study_splits.csv

# Train P2 branches only (no in-sample gate fit on val A) and independent B2 baseline
python src/train.py --config configs/p2_dug_cpf.yaml --splits-csv data/processed/study_splits.csv --branches-only --run-name p2_s42 --seed 42
python src/train.py --config configs/b2_convnext_la_focal.yaml --splits-csv data/processed/study_splits.csv --run-name b2_s42 --seed 42

# Offline V / F / M / U comparison on frozen FP32 logits (fit on calib B, evaluate on target role)
python scripts/export_logits.py --run-dir <p2_run> --splits-csv data/processed/study_splits.csv --splits calib test --field-masks all --out-dir artifacts/revision/cache/<p2_run>
python scripts/fit_fusion_variants.py --calib artifacts/revision/cache/<p2_run>/calib_mask*.pt --eval artifacts/revision/cache/<p2_run>/test_mask*.pt --run-dir <p2_run> --splits-csv data/processed/study_splits.csv --out artifacts/revision/fusion/<p2_run>
python src/evaluate.py --run-dir <b2_run> --split test --splits-csv data/processed/study_splits.csv --fp32

# Build per-seed, per-class, paired lesion-bootstrap CI, and LaTeX macro outputs
python scripts/study_report.py --root <study_root> --manifest data/processed/study_splits.csv --seeds 42 123 2026
```

Colab execution notebook: [`notebooks/Colab-DUG-CPF.ipynb`](notebooks/Colab-DUG-CPF.ipynb) (paired with [`experiments/colab_protocol.txt`](experiments/colab_protocol.txt) and [`paper/revision_slots.tex`](paper/revision_slots.tex)).

## Repository Structure

```text
├── configs/                        # Experiment YAML configs (B1-B3, P1, A1-A3, P2)
├── data/
│   └── processed/splits.csv        # Fixed lesion-grouped 70/15/15 split (seed=42)
├── notebooks/
│   └── legacy/kaggle_run_ham10000.ipynb   # Resumable Kaggle GPU runner
├── paper/
│   ├── figures/                    # 300-DPI paper figures (fig0..fig6)
│   ├── main.tex                    # Springer LNCS manuscript
│   └── references.bib
├── reports/                        # EDA, split check, 18-run summaries, corruption & Grad-CAM logs
├── scripts/                        # Audit, split, verification, orchestrator, corruptions, figures
├── src/                            # Dataset, losses, models, metrics, utils, train, evaluate
├── .gitignore
├── LICENSE
├── README.md
└── requirements.txt
```

Raw HAM10000 images, `.venv/`, binary checkpoints (`runs/*/best.pt`, ~106 MB each), and per-run logs are excluded from Git via `.gitignore` and reproduced locally or on Kaggle when running the pipeline.

## Limitations & Responsible Use

- **Skin-tone bias:** HAM10000 originates mainly from Austrian and Australian clinics with lighter skin phototypes; generalization to darker skin tones requires external benchmarks such as Fitzpatrick17k.
- **Single-cohort scope & weak metadata:** Only three coarse fields (`age`, `sex`, `localization`) are available (`val_meta_f1 = 0.05–0.08` alone), capping metadata upside compared with richer clinical histories.
- **Trade-off & gate saturation:** Image-only `B2` has higher 3-seed mean Macro-F1 (`0.7406` vs. `0.7269`), whereas `P2` achieves higher Balanced Accuracy, much lower cross-seed variance, and stronger hair/vignette Balanced Accuracy; `P2`'s gate also saturated near `0.73` on `seed=42`.
- **Decision-support only:** Models can still miss melanoma (`ISIC_0033717`, `ISIC_0024962`) and are strictly research/decision-support prototypes, not standalone clinical diagnostics.

## References & Credits

1. Tschandl et al. (2018), *The HAM10000 dataset*. [DOI](https://doi.org/10.1038/sdata.2018.161) (CC-BY-NC 4.0)
2. Liu et al. (2022), *A ConvNet for the 2020s* (`ConvNeXt-Tiny` via [`timm`](https://github.com/huggingface/pytorch-image-models), Apache-2.0)
3. Menon et al. (2021), *Long-Tail Learning via Logit Adjustment* (ICLR 2021) · Lin et al. (2017), *Focal Loss* (ICCV 2017)
4. Selvaraju et al. (2017), *Grad-CAM* (via [`pytorch-grad-cam`](https://github.com/jacobgil/pytorch-grad-cam), MIT)
5. Original codebase licensed under the [MIT License](LICENSE).

---

<div align="center"><sub>Built for CO3133 Deep Learning and Applications. Reproduce the splits, verify the logs, and inspect failure cases before relying on any predictions.</sub></div>
