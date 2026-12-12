# Revision change log

Every change below invalidates numbers produced before it. Numbers in the current
paper/reports come from commit `a3a4a22` and must be labelled as the old version
until regenerated.

| # | Change | Files | Affects | Evidence |
|---|---|---|---|---|
| 1 | Focal weight was computed under `torch.no_grad()`, dropping the term −γ p (1−p)^(γ−1) log p from the gradient. Now non-detached; half-precision inputs are upcast to FP32; γ < 0 rejected. | `src/losses.py` | B2, B3, P1, P2 and every LA-Focal ablation (train + gate calibration) → all must be retrained | `tests/test_loss.py`: 4 fail on old code, pass on new (binary gradient −0.360575 vs old −0.176777) |
| 2 | Partial metadata dropout only cleared presence bits for sex/localization, leaving the one-hot value visible to the MLP. Now whole field blocks are replaced by the unknown encoding and presence is cleared (m′ = m ⊙ (1−d)). Block layout comes from `MetadataProcessor.field_blocks`. | `src/models.py`, `src/dataset.py`, `src/train.py`, `src/utils.py` | P1, P2 training with dropout; any per-field stress test | `tests/test_masking.py` |
| 3 | Partial dropout forced-a-field fix updated every row when any row needed it; now samples uniformly from the six 1–2-field patterns (definition change, documented in protocol). | `src/models.py` | P1, P2 training | `test_partial_dropout_patterns` |
| 4 | Out-of-vocabulary sex/localization and non-finite age now set presence = 0. | `src/dataset.py` | external data, any OOV category | `test_missing_or_oov_categories_flag_absent`, `test_nonfinite_age_absent` |
| 5 | Decoupled model: gradient clipping per branch (visual / metadata) instead of a shared norm; clip fraction logged per epoch. | `src/train.py` | P2 | `history.json` → `clip_frac_vis`, `clip_frac_meta` |
| 6 | Fusion variants F (global c), M (mask-only gate), U (full gate) share one implementation; `gate_variant` config key. | `src/models.py` | new experiments | `test_mask_only_ignores_entropy`, `test_all_missing_returns_visual_logits_exactly` |
| 7 | Per-field mask evaluation (`--field-masks 000 … 111` / `all`), separate from whole-record missing rates. | `src/dataset.py`, `src/evaluate.py` | new tables | - |
| 8 | Latency benchmark: `inference_mode`, explicit precision, per-iteration sync, mean + median, protocol fields saved. | `src/metrics.py`, `src/evaluate.py` | efficiency table → re-measure all models | - |
| 9 | New scripts: `export_logits.py` (FP32 branch logits + hashes, supports `calib`), `fit_fusion_variants.py` (V/F/M/U + entropy permutation control + manifest/lesion-disjoint validation), `paired_bootstrap.py` (lesion-stratified paired CI with cross-seed row/target/lesion checks). | `scripts/` | analysis | `tests/test_analysis.py`, `tests/test_revision_checks.py` |
| 10 | Split validation lesions by class into selection A (`val`: 751/562) and calibration B (`calib`: 752/558) via `scripts/study_revision.py` → `data/processed/study_splits.csv` (SHA-256 `91593fc5...`). | `scripts/study_revision.py`, `data/processed/study_splits.csv` | epoch selection vs offline gate fitting | `audit()`, `validate_caches()` |
| 11 | Added `--branches-only` to `src/train.py` (saves restored best visual/meta branches with `gate_status=unfitted`, skipping in-sample gate fit on A) and `--fp32` + unfitted-gate guard to `src/evaluate.py`. | `src/train.py`, `src/evaluate.py` | P2 branch checkpointing & FP32 B2 eval | CPU integration run |
| 12 | Rejected non-finite `age` inside `MetadataProcessor.fit` as well as `transform_row`. | `src/dataset.py` | metadata stats | `tests/test_revision_checks.py::test_nonfinite_fit_age` |
| 13 | Added `scripts/study_report.py` (generates `per_seed.csv`, `per_class.csv`, `across_seeds.csv`, `U_minus_F.json`, `U_minus_M.json`, `revision_numbers.tex`), `paper/revision_slots.tex`, `experiments/colab_protocol.txt`, and `notebooks/Colab-DUG-CPF.ipynb`. | `scripts/`, `paper/`, `experiments/`, `notebooks/` | reporting & Colab execution | CPU integration run |

