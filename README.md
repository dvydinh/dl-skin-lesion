# Dermoscopy calibration study

The [LNCS manuscript](paper/main.tex) evaluates a seven-class calibrator that retains scalar temperature scaling's probability for nevus and allocates the remaining mass using vector scaling. The main experiment uses batch-32 B2/P2 checkpoints and frozen logits. On 1,485 historical HAM test images, combined minus TS mean NLL was −0.01856 nats/image (95% paired lesion-bootstrap interval −0.03424 to −0.00039). Full Vector achieved lower overall NLL. On 164 melanoma images from 92 lesions, combined minus Vector was −0.31222 (−0.37810 to −0.24596). The method was selected after exploratory calibration OOF analyses and prior exposure to HAM test results.

- Training code revision — `fd7ff7b95226a88c80b6b782145aa4766d5caf2a`.
- Archived disagreement notebook SHA-256 — `7d932191858f34828349437efd3ea52d9eb3a2bc4ff650096d020069346d518c`.
- Three fixed training seeds — `42`, `123`, `2026`.
- Study root on Colab — `/content/drive/MyDrive/DUG-CPF`.

## Notebook entry points

| Task | Notebooks |
| --- | --- |
| Main historical HAM test | [Final test](notebooks/HAM-TS-Vector-final-test.ipynb), then [melanoma interval](notebooks/HAM-melanoma-lesion-bootstrap.ipynb) |
| Calibration-fold ablation | [Calibration pilot](notebooks/HAM-directional-pair-calibration-pilot.ipynb), then [decomposition](notebooks/HAM-nevus-decomposition.ipynb) |
| Report images | [HAM image export](notebooks/HAM-report-images.ipynb) |
| Batch-32 training and earlier calibration analyses | [Training](notebooks/Colab-DUG-CPF.ipynb) and [archived analyses](notebooks/Calibration-study-source.ipynb) |
| Auxiliary training experiments | [Same-lesion notebooks](notebooks/same-lesion/) and [earlier fusion benchmark](LEGACY-FUSION.md) |

## Reproduce the primary HAM tables

Use a CPU Colab session and mount the study Drive. The notebooks below use three fixed seeds. They write timestamped outputs. Paths here are relative to `MyDrive/DUG-CPF/`. The original study filenames and the recorded output directories identify the published numbers; for replays, pass the new upstream output directory to the next notebook as indicated below.

1. For the OOF ablation, run [the calibration pilot](notebooks/HAM-directional-pair-calibration-pilot.ipynb), then [the nevus probability decomposition](notebooks/HAM-nevus-decomposition.ipynb). The pilot fits the heads within the three lesion-grouped calibration folds. The decomposition reads its saved parameters and replays each held-out TS and Vector prediction before exchanging the two probability components. In the decomposition cell set `src` to the pilot's printed output directory for a fresh replay. The original directories are `results/ham-pair-calibration-oof/20261213T110321613635Z` and `results/ham-nv-factor-oof/20261213T110635516606Z`. The pilot needs the pinned code checkout, training configs, manifest, calibration caches and the original fold assignments specified in the notebook.
2. For the main test table, run [the historical HAM evaluation](notebooks/HAM-TS-Vector-final-test.ipynb). It fits TS and Vector on 752 calibration images, constructs the combined probabilities, checks archived TS predictions image by image, and computes the paired overall intervals. Inputs are `results/ham-fixed20-01/manifest.csv`, the three `s{seed}/calib_mask111.pt` caches under `results/ham-fixed20-01-b2-fusion/20261212T110304402959Z/`, and `protocol.json`, `fit_parameters.json`, and `test_predictions.csv` from `results/b2-fusion-calibration-test/20261212T114307731616Z/`. If input artifacts are regenerated, preserve the original relative paths or update the input directories in the cell. The earlier pilot protocol is checked when present. Recorded run: `results/ham-ts-mass-vector-cond-test/20261213T112443401005Z/`. Read `per_seed.csv`, `contrasts.json`, and `test_predictions.csv`.
3. Run [the secondary melanoma analysis](notebooks/HAM-melanoma-lesion-bootstrap.ipynb). Set `run` to the directory printed in step 2, or keep its default to use the recorded predictions. The cell verifies the stored true-class log losses, pairs methods within image and seed, and resamples 92 whole lesions 5,000 times. Recorded output under the test run: `melanoma-lesion-bootstrap/20261213T113044216513Z/contrast.json`. The seeds are fixed in both bootstrap analyses.

The supplementary batch-200 [same-lesion training notebooks](notebooks/same-lesion/) run A/B/C per seed with their saved `results/ham-same-lesion-abc-v1/` design and schedules. Their test notebook scores nine checkpoints. These runs form a separate classification experiment. The BCN/HIBA tables and figures evaluate the earlier disagreement-based heads.

## Reproduce the supplementary disagreement results


Cell numbers are one-based notebook positions including Markdown. The snapshot includes interactive overlap review and earlier model training. Select the analysis cells below in the listed dependency order. Each evaluation writes a fresh timestamped directory. Historical downstream paths point to the original frozen artifacts even after replay produces new directories.

Use the pinned checkout at `DUG-CPF/code/fd7ff7b95226a88c80b6b782145aa4766d5caf2a`, add it to Python's import path and use it as the working directory. Install PyTorch with matching torchvision, then the dependencies in `requirements.txt` and SciPy. Record the actual environment alongside the new outputs. Cached-logit fits and bootstrap calculations use CPU. Training and exporting branch logits use a GPU. The model training budget is 20 epochs, batch 32, accumulation 1 and early stopping disabled for the reported revision.

All paths in the following table are relative to the study root. Define these abbreviations when locating artifacts.

- `H = results/ham-fixed20-01`
- `C = results/ham-fixed20-01-b2-fusion/20261212T110304402959Z`
- `P = results/b2-fusion-calibration-pilot/20261212T113318884565Z`
- `F = results/b2-fusion-calibration-test/20261212T114307731616Z`
- `D = results/b2-calibration-disagreement-controls/20261212T114847705719Z`
- `B = external/BCN20000/figshare-v1/ham7-cohort-v1/overlap-audits/20261212T120303734096Z/two-cohort-v1`
- `E = B/external-evaluation/20261212T165044596297Z`
- `I = external/HIBA/doi-587329`

| Manuscript result | Source cells and dependencies | Required inputs | Outputs in each new run |
|---|---|---|---|
| HAM grouped OOF ablation | 20 | `H/manifest.csv`, B2 configs in `H/runs/`, `C/s{seed}/calib_mask111.pt`, `results/b2-conditional-pilot/20261212T111718941498Z/folds.csv` | `results/b2-fusion-calibration-pilot/<timestamp>/per_seed.csv`, `fold_parameters.csv`, `oof_predictions.csv`, `protocol.json` |
| HAM historical test table and NLL interval | 21 after 20 in the same kernel | Inputs above, `H/runs/`, `H/cache/p2_s{seed}/test_mask111.pt`, `C/s{seed}/fusion_params.json` and `test_predictions.csv` | `results/b2-fusion-calibration-test/<timestamp>/per_seed.csv`, `fit_parameters.json`, `test_predictions.csv`, `primary_contrast.json` |
| HAM image-entropy and uniform-prior controls | 22 after 20 | `P/folds.csv`, `fold_parameters.csv`, `oof_predictions.csv`, `protocol.json`, and calibration logits in `C` | `results/b2-calibration-disagreement-controls/<timestamp>/nll_summary.csv`, `paired_differences.csv`, `fit_parameters.csv`, `oof_nll.csv` |
| BCN seven-class scores and paired interval | 34 | `F/fit_parameters.json`, `F/protocol.json`, `D/protocol.json`, `H/manifest.csv`, calibration logits in `C`, `B/inference_manifest.csv`, `B/branch-logits/fd7ff7b952-c7871e50c955/s{seed}.pt` | `B/external-evaluation/<timestamp>/metrics_per_seed.csv`, `primary_paired_deltas.csv`, `primary_contrast.csv`, `locked_parameters.json` |
| BCN exploratory class effects | 35 | `E/primary_paired_deltas.csv`, `E/primary_contrast.csv` | `E/posthoc_per_class_delta_nll.csv` |
| HIBA seven-class metrics and planned patient contrast | 43, standalone after mounting Drive and installing dependencies | `I/analysis_plan_v1.json`, `I/two-cohort-v1/overlap_policy.json`, `inference_manifest.csv`, `branch-logits/fd7ff7b952-8486c2715473/batch32/s{seed}.pt`, `E/locked_parameters.json`, `F/fit_parameters.json` | `I/two-cohort-v1/external-evaluation/<timestamp>/metrics_per_seed.csv`, `paired_image_deltas.csv`, `patient_bootstrap_contrasts.csv` |

### Supplementary comparisons after the archived notebook

These follow-up Colab cells postdate the pinned notebook snapshot. Paths below are relative to the study root.

| Analysis | Saved output |
|---|---|
| Historical HAM test, locked JS versus locked image entropy, natural mask | `results/ham-test-locked-image-entropy-control/20261213T042708872118Z/{per_seed.csv,paired_image_deltas.csv,contrast.json}` |
| Class-weighted HAM calibration, three grouped folds and three seeds | `results/ham-class-balanced-calibration-oof/20261213T042402872106Z/` (design, fold parameters, out-of-fold NLL and per-seed scores) |
| Paired bootstrap for class weighting | `paired-lesion-bootstrap/20261213T042540639677Z/` inside the preceding run |
| Class-specific fusion heads, HAM calibration OOF | `results/ham-class-specific-fusion-oof/20261213T042938520834Z/` (design, fold parameters, OOF predictions and per-seed scores) |
| Class-specific fusion BA contrasts and diagnosis-level changes | `paired-class-analysis/20261213T043037882399Z/` inside the preceding run (paired BA intervals, per-seed counts and class contributions) |

The three earlier supplementary calibration cells are preserved in `code/notebook-exports/ham-supplement-58742d48bf2bae5b.ipynb` on Drive (SHA-256 `58742d48bf2bae5b18c2195a6bffae95289b9932d760ac3ad7f1a0bceb891548`). The two class-specific fusion analyses were run after that export.

The locked comparison reads the B2 visual test predictions in `C`, P2 test cache in `H`, HAM JS reference in `F` and four-coefficient weights from `E/locked_parameters.json`. JS NLL matched the archived reference for all 1,485 images per seed. The supplementary contrast uses a class-stratified paired lesion bootstrap with 5,000 draws and seed 2026.

### Replay records

HAM refitting and historical test evaluation reproduced all 15 seed–method rows with zero observed difference in NLL, Brier and ECE. The primary estimate and bootstrap interval also matched. The replay output is `results/b2-fusion-calibration-test/20261213T040657385550Z`.

HIBA replay matched all 1,159 paired image rows, 24 seed–method–cohort metric rows and six patient-bootstrap contrasts, using numerical tolerances `rtol=1e-7`, `atol=1e-9`. The replay output is `I/two-cohort-v1/external-evaluation/20261213T040943928438Z`. The original reference is `I/two-cohort-v1/external-evaluation/20261213T010235255449Z`. This verifies evaluation from cached logits and locked HAM parameters.

### Checkpoints and artifact access

The reported B2 and P2 checkpoints are `H/runs/b2_s{seed}/best.pt` and `H/runs/p2_s{seed}/best.pt` for each of the three seeds. Preserve configs, histories, design records, metadata processor state, manifests, cache provenance and parameter files together. The evaluation checks checkpoint hashes and manifest/class ordering. Training scripts and the Colab training notebook describe how to create the models and caches. Use the study's recorded runtime config to reproduce batch 32 and disabled early stopping, since base YAML defaults can differ.

**Evaluation archive.** The earlier archive for the batch-32 study is `DUG-CPF-evaluation.zip` (0.63 GiB). Its location in the authors' Drive is `MyDrive/DUG-CPF/submission/20261213T043337295240Z/DUG-CPF-evaluation.zip`. The reviewer download link is pending. Packaging verified six checkpoint hashes, three source exports and the checksum of the completed Drive copy.

After downloading the ZIP, run the following command from the download directory on Linux or Colab. It should print `DUG-CPF-evaluation.zip: OK`.

```bash
echo '66340d40c2386da3029c8ba6bca31ab34cf6a20c119f3d8c5140864380964e05  DUG-CPF-evaluation.zip' | sha256sum --check
```

Extract into the reviewer's MyDrive so the archive creates `MyDrive/DUG-CPF/`. Read `DUG-CPF/EVALUATION_README.txt` for setup and cell order. The archive includes a per-file checksum manifest at `DUG-CPF/SHA256SUMS.json`.

## Data sources and cohort policy

| Source release | Access and conditions | Study selection |
|---|---|---|
| HAM10000 | Harvard Dataverse, CC BY-NC 4.0, attribution and noncommercial use | 10,015 images, seven classes, lesion-grouped train/selection/calibration/test |
| BCN20000 Figshare v1 | CC BY 4.0, attribution | 12,413 labeled images; exclude 431 SCC images, retain 11,982; conservative cohort excludes 149 unresolved lesions |
| HIBA DOI collection | CC BY 4.0, attribution | 1,616 source images; select 1,270 dermoscopic images, exclude 111 SCC images; conservative cohort excludes 67 unresolved lesions |

Download images under the source release's terms. The BCN and HIBA analysis uses frozen HAM-fitted parameters. Candidate perceptual overlaps are unresolved until verified. The conservative cohorts omit flagged lesions as a sensitivity analysis. Original source descriptions and data releases are linked below.

- HAM data and description. [Harvard Dataverse](https://doi.org/10.7910/DVN/DBW86T), [data descriptor](https://doi.org/10.1038/sdata.2018.161).
- BCN v1 data and description. [Figshare v1](https://doi.org/10.6084/m9.figshare.24140028.v1), [data descriptor](https://doi.org/10.1038/s41597-024-03387-w).
- HIBA data and description. [ISIC collection](https://doi.org/10.34970/587329), [data descriptor](https://doi.org/10.1038/s41597-023-02630-0).

## Manuscript figures

Run [the HAM image export](notebooks/HAM-report-images.ipynb) on CPU with the original images, manifest and saved test predictions. Copy `ham_training_examples.pdf` and `ham_case_examples.pdf` from the printed output directory into `paper/figures/` for the submission PDF. The notebook also saves the selected IDs and attribution.

`paper/figures/hiba_class_nll.csv` transcribes the six-decimal HIBA bootstrap summaries from the original evaluation output. Regenerate the vector PDF using `python scripts/plot_hiba_class_nll.py` after installing ReportLab. The manuscript includes the PDF. The paired contrast CI is taken directly from the joint patient bootstrap. The plotting script reads this summary without fitting a model or computing new intervals.
