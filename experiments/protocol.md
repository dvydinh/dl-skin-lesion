# Experiment protocol — DUG-CPF revision

> Status: **DRAFT — not locked.** Fill every `[...]`, commit, and record the lock
> commit/date below *before* looking at any confirmation-cohort result.
> After locking, changes go only into the Amendments table.

| Field | Value |
|---|---|
| Lock commit | `[sha]` |
| Lock date | `[YYYY-MM-DD]` |
| Owner | `[name]` |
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
| Unit of analysis | `[image]` (CI resampled by lesion); lesion-level endpoint `[yes/no]` |
| Minimum effect of interest δ | `[e.g. 1 pp]` — justification: `[...]` (not a clinical threshold) |
| Secondary metrics | Macro-F1, per-class recall (with lesion counts), malignant-group recall, macro AUROC, ECE (`[15]` equal-width bins) |
| Primary mask condition | `[natural metadata]` |
| Multiplicity | One confirmatory contrast; everything else descriptive. If more: family `[...]`, Holm |

## 3. Data and splits

| Item | Value |
|---|---|
| Cohort | HAM10000, 10,015 images / 7,470 lesions |
| Split file + SHA-256 | `data/processed/splits.csv` `[sha256]` |
| Train | learns branch parameters |
| Validation A | selects epoch per branch (tie-break: earliest epoch) |
| Calibration B | fits F / M / U fusion parameters `[or: grouped cross-fitting on development set]` |
| Confirmation | `[old test split → exploratory only / external cohort]` |
| Exclusions | `[...]` |
| `dx_type` | never used as a feature |

> [!NOTE]
> The old test split already influenced the P1 → P2 design decision (paper §5.3).
> Unless the timeline proves otherwise, results on it must be labelled **exploratory**.

## 4. Models and fusion variants

- Visual branch: ConvNeXt-Tiny B2 per seed, trained once and **frozen**; same weights for every V/F/M/U row.
- Metadata branch: MLP trained separately on the same train split.
- Loss: logit-adjusted focal, τ = 1, γ = 1.5, label smoothing 0, **non-detached** focal weight.
- Metadata dropout: p = 0.3; half of dropped rows lose all fields, half lose 1–2 fields
  (uniform over the six non-trivial patterns).
- Fusion fitting (`scripts/fit_fusion_variants.py`):
  - F: grid c ∈ [0, 1] step 0.01, smallest c on ties.
  - M / U: Adam, lr 0.05, 300 steps, identical init; penalty 1e-3·t² `[keep / drop for all]`.
  - Records augmented with several masks are weighted to total weight 1.
- Permutation control: shuffle u within mask group, seed `[2026]`.

## 5. Runs

| Item | Value |
|---|---|
| Seeds | `[42, 123, 2026, 314, 2718]` |
| Max runs / budget | `[...]` GPU-hours (from pilot timing) |
| Failure rule | `[NaN loss, crash → rerun once with new run name; log both]` |
| Hardware / precision | `[GPU, AMP fp16, batch 16 × accum 2]` |

## 6. Statistics

- Per-seed paired differences d_s, mean d̄, SD with ddof = 1, min/max.
- 95% CI: class-stratified lesion bootstrap, B = 5000, RNG seed `[2026]`
  (`scripts/paired_bootstrap.py`), conditional on trained seeds.
- If the CI includes both benefit and harm of size δ, say so explicitly.
- Equivalence claims only with a pre-registered margin.

## 7. Amendments

| Date | Change | Reason | Data already seen |
|---|---|---|---|
| | | | |
