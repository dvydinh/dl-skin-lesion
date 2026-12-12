# Experiment protocol: DUG-CPF revision

> Status: **DRAFT (not locked).** Fill every `###`, commit, and record the lock
> commit/date below *before* looking at any confirmation-cohort result.
> After locking, changes go only into the Amendments table.

| Field | Value |
|---|---|
| Lock commit | ### |
| Lock date | ### |
| Owner | ### |
| Baseline code (pre-revision) | `a3a4a22` |

## 1. Question and hypotheses

Central question: when age, sex and localization may be missing, does visual
predictive entropy help choose how much metadata to add, better than a fixed weight?

- **H1 (primary).** BA(U) > BA(F) on the confirmation cohort, same frozen checkpoints,
  natural metadata.
- **H2 (secondary).** BA(U) > BA(M): entropy adds value once the presence mask is known.
- **H3 (unit property).** With no field present, fused logits equal visual logits
  (verified by `tests/test_masking.py`; does not substitute for H1).

## 2. Endpoints

| Item | Choice |
|---|---|
| Primary endpoint | Δ = BA(U) − BA(F), reported as 100Δ percentage points |
| Unit of analysis | image (CI resampled by lesion); lesion-level endpoint: ### |
| Minimum effect of interest δ | ### (not a clinical threshold) |
| Secondary metrics | Macro-F1, per-class recall (with lesion counts), malignant-group recall, macro AUROC, ECE (15 equal-width bins) |
| Primary mask condition | natural metadata (`111`) |
| Multiplicity | One confirmatory contrast; everything else descriptive. Family/Holm: ### |

## 3. Data and splits

| Item | Value |
|---|---|
| Cohort | HAM10000, 10,015 images / 7,470 lesions |
| Original split + SHA-256 | `data/processed/splits.csv` (`8b18e4196b8b8ef2c87858305fdfc96dd14fe23f467668bc3bb0fb0779f4230d`) |
| Study A/B split + SHA-256 | `data/processed/study_splits.csv` (`91593fc5b09d33d3607c2042d2a7a481ba02ae755ac130b21ce3efe3e5d4945d`) |
| Train | learns branch parameters, metadata processor, and class priors (7,027 images / 5,230 lesions) |
| Validation A (`val`) | selects epoch per branch by Macro-F1; early stopping tracks visual branch (751 images / 562 lesions; `df`: 10 images / 6 lesions) |
| Calibration B (`calib`) | fits F / M / U fusion parameters offline on frozen branch logits (752 images / 558 lesions; `df`: 7 images / 5 lesions) |
| Historical test (`test`) | exploratory re-analysis on the historical HAM10000 test set (1,485 images / 1,120 lesions; `df`: 15 images / 11 lesions) |
| Exclusions | ### |
| `dx_type` | never used as a feature |

> [!NOTE]
> The old test split already influenced the P1 → P2 design decision (paper §5.3).
> Unless the timeline proves otherwise, results on it must be labelled **exploratory**.

## 4. Models and fusion variants

- For each seed, V/F/M/U share the restored P2 visual and metadata branches (`--branches-only`, `gate_status=unfitted`, per-branch gradient clipping, shared optimizer step schedule, patience 6 on visual A Macro-F1, independent best-epoch selection within visited epochs). B2 is trained independently with the same train/A split and budget.
- Export and final evaluation run in FP32 without autocast (`export_logits.py`, `evaluate.py --fp32`).
- Loss: logit-adjusted focal, τ = 1, γ = 1.5, label smoothing 0, **non-detached** focal weight (P2 total loss: L_v + 0.5 L_m).
- Metadata dropout: p = 0.3; half of dropped rows lose all fields, half lose 1–2 fields
  (uniform over the six non-trivial patterns).
- Fusion fitting (`scripts/fit_fusion_variants.py`):
  - F: grid c ∈ [0, 1] step 0.01, smallest c on ties.
  - M / U: Adam, lr 0.05, 300 steps, identical init; penalty 1e-3·t².
  - Records augmented with several masks are weighted to total weight 1.
- Permutation control: shuffle u within mask group, seed 2026.

## 5. Runs

| Item | Value |
|---|---|
| Seeds | 42, 123, 2026 (###) |
| Max runs / budget | ### |
| Failure rule | preserve failed run/logs; rerun same seed once on technical failure |
| Hardware / precision | ### (AMP fp16 train, FP32 eval) |

## 6. Statistics

- Per-seed paired differences d_s, mean d̄, SD with ddof = 1, min/max.
- 95% CI: class-stratified lesion bootstrap, B = 5000, RNG seed 2026
  (`scripts/paired_bootstrap.py`), conditional on trained seeds.
- If the CI includes both benefit and harm of size δ, say so explicitly.
- Equivalence claims only with a pre-registered margin.

## 7. Amendments

| Date | Change | Reason | Data already seen |
|---|---|---|---|
| | | | |

