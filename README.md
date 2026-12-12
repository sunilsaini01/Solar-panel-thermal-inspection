# Solar-panel thermal inspection

[![tests](https://github.com/sunilsaini01/Solar-panel-thermal-inspection/actions/workflows/tests.yml/badge.svg)](https://github.com/sunilsaini01/Solar-panel-thermal-inspection/actions/workflows/tests.yml)
[![Python 3.11](https://img.shields.io/badge/python-3.11-3776AB?logo=python&logoColor=white)](https://www.python.org/downloads/release/python-3110/)
[![License: MIT](https://img.shields.io/github/license/sunilsaini01/Solar-panel-thermal-inspection)](LICENSE)
[![scikit-learn 1.9](https://img.shields.io/badge/scikit--learn-1.9-F7931E?logo=scikitlearn&logoColor=white)](https://scikit-learn.org/)
[![PyTorch 2.15](https://img.shields.io/badge/PyTorch-2.15-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Streamlit 1.68](https://img.shields.io/badge/Streamlit-1.68-FF4B4B?logo=streamlit&logoColor=white)](https://streamlit.io/)
[![Last commit](https://img.shields.io/github/last-commit/sunilsaini01/Solar-panel-thermal-inspection)](https://github.com/sunilsaini01/Solar-panel-thermal-inspection/commits/main)

This project ranks thermal (infrared) images of individual solar PV modules so a technician can review the likeliest faults first. Each crop (24 px wide × 40 px high) gets an anomaly score: the queue is sorted by that score, and a crop is flagged for review when it reaches a threshold fixed in advance on validation data. The model is a gradient-boosting classifier on 52 hand-crafted thermal features; a small CNN was trained for comparison.

The frozen model was scored once on 794 test images never used during development. Every one of the 20 highest-ranked crops was a real fault, and at the review threshold it caught about 90% of faults (350 of 390) with 12 false alerts per 100 normal modules (AP 0.963). Recall is lower for Hot-Spot, Offline-Module and Shadowing faults. The test set is about half faults, far more than a real inspection would see, so expect more false alerts per batch in the field. Details are in the [model card](reports/v3/final_test/model_card.md).

A local [Streamlit app](#reviewer-app) lets you upload crops, review the ranked queue, open each image enlarged and download the results as CSV.

![Reviewer app: the ranked queue after uploading the 47-file validation demo folder](docs/images/app_queue.png)

## Project layout

```text
.
├── plan.md                         Six-week implementation guide
├── solar_inspection_workflow.pdf   One-page workflow and checkpoints
├── requirements.txt                Pinned data and baseline dependencies (PyTorch installed separately)
├── app.py                          Local Streamlit reviewer for the frozen release
├── .streamlit/config.toml          Reviewer listens on localhost only; no usage statistics
├── scripts/
│   ├── audit_data.py               Manifest and exclusion log
│   ├── preview_classes.py          One enlarged crop per class
│   ├── near_duplicates.py          Closest cross-partition pairs + review galleries
│   ├── make_splits.py              Duplicate- and group-aware 60/20/20 split
│   ├── apply_duplicate_policy.py   Split v3: policy exclusions on the frozen split, cohort flags
│   ├── eda.py                      Training-split EDA figures and report
│   ├── make_demo_folder.py         Mixed folder of validation crops and invalid files (never deletes foreign files)
│   ├── verify_app.py               Reviewer app vs CLI on the same folder
│   ├── verify_scorer.py            Scorer vs saved validation scores + mixed-folder checks
│   ├── compare_models.py           Bundles compared on one split's validation cohorts
│   └── test_overlap.py             Current test set vs historical development sets
├── src/
│   ├── preprocess.py               Shared input contract, normalisation, image cache
│   ├── features.py                 52 hand-crafted features in 8 groups
│   ├── train_baseline.py           Logistic regression / gradient boosting baseline
│   ├── predict.py                  Folder-to-CSV batch scorer for baseline and CNN bundles
│   ├── train_cnn.py                Compact grayscale CNN trainer (--dry-run available)
│   ├── evaluate.py                 Validation threshold selection and release freeze
│   ├── reviewer.py                 Reviewer logic (no Streamlit): scoring via src.predict, queue, CSV, preview
│   └── final_eval.py               One-time test evaluation of the frozen release
├── data/
│   ├── raw/                        Source ZIP, provenance and extracted crops (git-ignored)
│   ├── processed/                  Manifest, splits, caches, features; split_v3/ (git-ignored)
│   └── reviewed/                   Review decisions, groups, pending pairs, exclusions_v3.csv
├── artifacts/
│   ├── baseline/, cnn/, cnn_e60/   Split-v2 models (kept for comparison)
│   ├── baseline_v3/, cnn_e60_v3/   Split-v3 models
│   ├── baseline_split_v1/          Previous baseline and split, kept for comparison
│   └── release/                    Frozen releases (r1-baseline_v3) and LATEST.json
├── docs/images/                    App screenshots used in this README
├── reports/                        EDA, galleries, validation results; v3/ for the revised split, v3/final_test/ for the test evaluation
└── tests/                          Split, preprocessing, inference, baseline and CNN checks
```

## Get the dataset

Use **Raptor Maps InfraredSolarModules**. Each JPEG is a thermal crop of one module. The publisher describes about 20,000 images at 24 × 40 pixels. Its class table totals 20,006, so use the audit on your copy for the exact usable counts. The accompanying `module_metadata.json` maps each image ID to an image path and its original class. Keep the archive's directory layout so those paths resolve. [Publisher's dataset and class definitions](https://github.com/RaptorMaps/InfraredSolarModules)

From the project root in PowerShell, download the archive and record its source and SHA-256 hash. For a manual download, save the ZIP to `data/raw/` with its original filename and run the same block. [Download the official ZIP](https://raw.githubusercontent.com/RaptorMaps/InfraredSolarModules/master/2020-02-14_InfraredSolarModules.zip)

```powershell
$archive = "data/raw/2020-02-14_InfraredSolarModules.zip"
$source = "https://raw.githubusercontent.com/RaptorMaps/InfraredSolarModules/master/2020-02-14_InfraredSolarModules.zip"
if (!(Test-Path -LiteralPath $archive)) {
    Invoke-WebRequest -Uri $source -OutFile "$archive.part" -ErrorAction Stop
    Move-Item -LiteralPath "$archive.part" -Destination $archive
}
$source | Set-Content -Encoding ascii data/raw/source-url.txt
Get-FileHash -LiteralPath $archive -Algorithm SHA256 |
    Format-List | Out-File data/raw/archive-sha256.txt
Expand-Archive -LiteralPath $archive -DestinationPath data/raw/raptormaps -Force
```

## Setup

Use Python 3.11. On a fresh checkout create the environment, install the pinned packages, then install
CPU PyTorch from the official index (needed only for the CNN). Run every command from the project root.

```powershell
py -3.11 -m venv .venv
$py = ".\.venv\Scripts\python.exe"
& $py -m pip install -r requirements.txt
& $py -m pip install torch --index-url https://download.pytorch.org/whl/cpu
```

Tested with Python 3.11.9 and torch 2.15.0+cpu on Windows 11.

## Pipeline commands

Each command below has been run end to end on this project. Set `$py` as above first. Split v3 is the
current revised split; earlier splits and models are kept unchanged for comparison.

```powershell
# 1. Audit and preview
& $py scripts/audit_data.py                 # data/processed/manifest.csv, audit_errors.csv
& $py scripts/preview_classes.py            # reports/class_examples.png

# 2. Base split (v2, 84d60a2b) with reviewed near-duplicate groups
& $py scripts/make_splits.py --manifest data/processed/manifest.csv --out data/processed/splits.csv --groups data/reviewed/near_duplicate_groups.csv --seed 42
& $py -m src.preprocess                     # base image cache + training-only stats

# 3. Near-duplicate candidates on the base split (review input; recheck output used for pending pairs)
& $py scripts/near_duplicates.py --out reports/near_duplicates_recheck_split84d60a2b

# 4. Split v3: apply the duplicate policy to the frozen split (no reshuffle)
& $py scripts/apply_duplicate_policy.py --unreviewed data/reviewed/unreviewed_candidates_split84d60a2b.csv

# 5. Split-v3 caches, features and EDA (grouped CV), training-only statistics
& $py -m src.preprocess --splits data/processed/split_v3/splits.csv --out data/processed/split_v3/images.npz
& $py -m src.features --cache data/processed/split_v3/images.npz --out data/processed/split_v3/features.csv
& $py scripts/eda.py --cache data/processed/split_v3/images.npz --features data/processed/split_v3/features.csv --splits data/processed/split_v3/splits.csv --out reports/v3/eda

# 6. Baseline (grouped CV on train, selection on validation; about 7 minutes)
& $py -m src.train_baseline --splits data/processed/split_v3/splits.csv --cache data/processed/split_v3/images.npz --out artifacts/baseline_v3 --report reports/v3/baseline_validation.md

# 7. CNN (60-epoch candidate; checkpoint by validation AP; about 3 minutes on CPU)
& $py -m src.train_cnn --splits data/processed/split_v3/splits.csv --cache data/processed/split_v3/images.npz --stats data/processed/split_v3/pixel_stats.json --out artifacts/cnn_e60_v3 --epochs 60 --patience 10
& $py -m src.train_cnn --splits data/processed/split_v3/splits.csv --cache data/processed/split_v3/images.npz --stats data/processed/split_v3/pixel_stats.json --out artifacts/cnn_e60_v3 --dry-run

# 8. Score a folder (baseline or CNN bundle; model_type is read from bundle.json)
& $py scripts/make_demo_folder.py --splits data/processed/split_v3/splits.csv --out data/demo_crops_v3
& $py -m src.predict --bundle artifacts/cnn_e60_v3 --input data/demo_crops_v3 --out reports/v3/cnn_e60_v3_queue_sample.csv
& $py -m src.predict --bundle artifacts/baseline_v3 --input data/demo_crops_v3 --out reports/v3/baseline_v3_queue_sample.csv

# 9. Verification, comparison and test-set planning (no test scoring)
& $py scripts/verify_scorer.py --bundles artifacts/baseline_v3 artifacts/cnn_e60_v3 --splits data/processed/split_v3/splits.csv --folder data/demo_crops_v3 --report reports/v3/scorer_verification.md
& $py scripts/verify_scorer.py --bundles artifacts/cnn artifacts/cnn_e60 artifacts/baseline --splits data/processed/splits.csv --report reports/scorer_verification_split84d60a2b.md
& $py scripts/compare_models.py --splits data/processed/split_v3/splits.csv --bundles artifacts/baseline artifacts/cnn artifacts/cnn_e60 artifacts/baseline_v3 artifacts/cnn_e60_v3 --out reports/v3/comparison.md
& $py scripts/test_overlap.py               # reports/v3/test_overlap.md and .csv

# 10. Validation threshold and release freeze (validation only; about 2 minutes).
#     Releases are immutable: rerunning with an existing --release-id is refused (exit 1); pick a new id.
& $py -m src.evaluate --splits data/processed/split_v3/splits.csv --candidate artifacts/baseline_v3 --comparator artifacts/cnn_e60_v3 --expect-counts 1795 235 1764 198 --dry-run
& $py -m src.evaluate --splits data/processed/split_v3/splits.csv --candidate artifacts/baseline_v3 --comparator artifacts/cnn_e60_v3 --release-id r1-baseline_v3 --expect-counts 1795 235 1764 198
& $py -m src.predict --bundle artifacts/release/r1-baseline_v3 --input data/demo_crops_v3 --out reports/v3/release_r1_queue_sample.csv

# 11. Final test evaluation (run once: verifies release and split hashes, saves cohorts, scores the test set once).
#     Rerunning never rescores: it checks the saved predictions' hashes and regenerates the reports from them.
& $py -m src.final_eval

# 12. Reviewer app: verify it against the CLI on the demo folder, then launch it (see "Reviewer app" below)
& $py scripts/verify_app.py --folder data/demo_crops_v3 --report reports/v3/app_verification.md
& $py -m streamlit run app.py

# 13. Tests
& $py -m pytest -q
```

GitHub Actions (`.github/workflows/tests.yml`) runs the tests on every push and pull request to `main`. The dataset, processed splits and frozen release are git-ignored, so the tests that need them skip there; run the full suite locally after the pipeline.

### Batch scorer output

`src.predict` loads a bundle according to its `model_type`:
- **baseline:** joblib model, features in the bundle's order.
- **cnn:** `build_model()` with `model.pt`, the bundle's preprocessing and training mean/std, `eval()`, `inference_mode()` and sigmoid.

It writes one row per input file: `image_id, file_name, anomaly_score, review_flag, model_version, status`.
- **Ranking:** valid crops are ranked by full-precision score, highest first, with ties broken by image ID.
- **Review flag:** stays blank until a bundle stores a threshold.
- **Errors:** unreadable files (`decode_error`) and crops that are neither 24 px wide × 40 px high nor 40 px wide × 24 px high (landscape, rotated for scoring) (`wrong_size`) become error rows at the end, and the rest of the batch is still scored.
- **Model version:** always ends in `-w` plus the first 12 hex characters of the weights file's SHA-256, so distinct checkpoints never share a version.

## Duplicate policy (split v3)

Decisions come only from `data/reviewed/`. The exclusion log is `data/reviewed/exclusions_v3.csv` (columns include image ID, group ID and reason).

| Case | Policy |
| --- | --- |
| Exact duplicates, same label (16) | Keep the lowest ID; log the other copy. |
| Confirmed near-duplicates, same binary label (1 pair: 15821/16113) | Keep both in one partition and one CV fold; evaluation scores one representative per group (lowest ID). |
| Confirmed near-duplicates, conflicting binary labels (4 pairs) | Publisher labels kept; both members excluded from training and primary metrics pending adjudication. |
| Uncertain pairs (26) | Not grouped. Validation images linked to a training image are flagged for a sensitivity analysis. |
| Unreviewed candidates on the base split (27, `data/reviewed/unreviewed_candidates_split84d60a2b.csv`) | Not decided; flagged like uncertain links. |

Every retained image keeps its split-v2 partition.

## Release r1-baseline_v3 (validation freeze)

`src.evaluate` scores the primary validation cohort of split v3 through `src.predict` at full precision. It then chooses a threshold:
- **Rule:** highest precision among thresholds with at least 90% anomaly recall; ties go to higher recall, then the higher threshold.
- **Candidate thresholds:** every distinct validation score, with flag = score >= threshold.

`--expect-counts` stops before freezing if the confusion counts differ. Before the release is renamed into `artifacts/release/<id>`, it is staged and checked through the CLI: identical scores, flags following the rule, and the same counts. Existing releases are never overwritten, and `artifacts/release/LATEST.json` points to the newest.

| Item | Value |
| --- | --- |
| Release version | `release-r1-baseline_v3-baseline-hgb_all-20261211-split1f884f69-w68ce3de7a947` |
| Threshold | `0.15863836880606363` |
| Validation (3,992 images, 1,993 anomalies) | TP 1,795 · FP 235 · TN 1,764 · FN 198 · precision 0.884 · recall 0.901 · 11.8 false alerts per 100 normal |
| Ranking | AP 0.963 · ROC-AUC 0.956 · 20/20 anomalies in the top 20 |
| Comparator (CNN v3, same rule) | threshold 0.2521 · TP 1,794 · FP 655 · precision 0.733 (recorded only) |
| Weakest recall at the threshold | Offline-Module 0.70 · Shadowing 0.79 · Hot-Spot 0.80 |

`release.json` also records the weights hash, split hash, preprocessing, feature order and verification. `reports/v3/release_validation.md` is the readable summary. To load the release in code, use `src.evaluate.load_release()`.

## Final test evaluation (release r1, scored once)

`src.final_eval` first verifies the release's weights and split hashes. It then saves the cohort IDs and definitions, scores all 3,992 test images once through `src.predict`, and derives every cohort's metrics from that one file. The model and threshold are fixed.

| Cohort | n (faults) | AP | ROC-AUC | Top 20 | TP / FP / TN / FN | Precision | Recall | False alerts /100 normal |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **Primary:** never in a development set | 794 (390) | 0.963 | 0.957 | 20/20 | 350 / 49 / 355 / 40 | 0.877 | 0.897 | 12.1 |
| Sensitivity: primary without gallery-viewed, uncertain or pending links | 787 (390) | 0.963 | 0.957 | 20/20 | 350 / 49 / 348 / 40 | 0.877 | 0.897 | 12.3 |
| Secondary: all test (3,198 were in v1 development; optimistic) | 3,992 (1,993) | 0.961 | 0.956 | 20/20 | 1,803 / 247 / 1,752 / 190 | 0.880 | 0.905 | 12.4 |

Primary-cohort classes are small: Soiling 3, Diode-Multi 6, Hot-Spot-Multi 8, Hot-Spot 15. The weakest classes are Hot-Spot (8/15), Offline-Module (30/39) and Shadowing (33/42). Reports: `final_evaluation.md`, `model_card.md`, `metrics.json`, `predictions.csv`, `cohorts.csv/.json` and `error_gallery_primary.png` in `reports/v3/final_test/`.

## Reviewer app

Launch from the project folder in PowerShell. It opens http://localhost:8501 and listens on this machine only.

```powershell
& .\.venv\Scripts\python.exe -m streamlit run app.py
```

The app loads the release named in `artifacts/release/LATEST.json` (r1-baseline_v3) and shows its model version. Uploads are scored with `src.predict.load_bundle` and `score_sources`, the same code the CLI uses, so preprocessing, ranking, per-file errors and the threshold are identical.
- **Queue:** files are ranked by full-precision inspection priority (the anomaly score), with ties going to the lower image ID.
- **Preview:** any crop can be opened enlarged with nearest-neighbour interpolation, alongside its rank and review flag.
- **Errors:** files that can't be read, or are the wrong size, are listed with the reason and get no score.
- **Download:** the CSV is byte-for-byte the file `python -m src.predict` writes.
- **Top 20 vs threshold:** "Top 20" is a fixed-size shortlist of the first 20 rows. "Above the review threshold" means score >= 0.15863836880606363, and how many crops pass varies from batch to batch.
- **Demo:** the sidebar option "Demo folder (validation crops)" loads `data/demo_crops_v3`.

![Opening a crop: the original image enlarged with nearest-neighbour interpolation, with its rank, inspection priority and review flag](docs/images/app_crop.png)

`scripts/make_demo_folder.py` never deletes a folder tree. It replaces only files it wrote before, which are listed in `.demo_manifest.json`. If `--out` holds anything else, it stops and changes nothing.

`reports/v3/app_verification.md` records the check of the app against the CLI on the demo folder (47 files: 42 scored, 5 errors, 22 above the threshold). Matching items: download bytes, file order, ranks, exact scores, flags, top-20 membership, error rows and the model version shown.

## Current state

| Item | Value |
| --- | --- |
| Images | 20,000 records → 19,988 after audit → 19,964 in split v3 (24 logged exclusions) |
| Split v3 | `data/processed/split_v3/splits.csv`, SHA-256 `1f884f699b80c179bddc005572c9682e9afe2a5f5792d58d20eccb1cdfae44ec` |
| Split v3 sizes | train 11,980 · validation 3,992 · test 3,992; all 12 labels in every split; zero group or pixel-hash overlap |
| Baseline v3 | `baseline-hgb_all-20261211-split1f884f69-w68ce3de7a947`: validation AP 0.963, ROC-AUC 0.956, 20/20 anomalies in the top 20 |
| CNN v3 (60 epochs) | `cnn-conv16-conv32-gap-linear-20261211-split1f884f69-waf98023b0048`: validation AP 0.926, ROC-AUC 0.907, 20/20 |
| Release | `artifacts/release/r1-baseline_v3` (validation-frozen threshold 0.15863836880606363) |
| Test split | Scored once by release r1 on 2026-12-12 (`reports/v3/final_test/`). Primary cohort (794 never in development): AP 0.963, precision 0.877, recall 0.897, 12.1 false alerts per 100 normal |

Earlier versions are kept for comparison:
- Split v1 and its baseline: `artifacts/baseline_split_v1/`
- Split v2 (`84d60a2b`) models: `artifacts/baseline`, `artifacts/cnn`, `artifacts/cnn_e60`

`reports/v3/comparison.md` compares all five models on the same split-v3 validation cohorts.

### Open decisions

- **Label conflicts:** four confirmed duplicate pairs are excluded pending adjudication: 5687/15571, 1448/16999, 1594/13046 and 4616/10147. In each pair, the `No-Anomaly` copy shows the same hot spot as its anomalous twin.
- **Unresolved pairs:** 26 uncertain pairs and 27 unreviewed candidate pairs. Excluding their linked validation images changes validation AP by at most 0.0002.

## Next steps

1. Decide the label conflicts and review the 27 pending pairs.
2. The test set is now spent for r1. A claim about other plants, cameras or field prevalence needs a labelled sample from a new inspection site (see `reports/v3/final_test/model_card.md`).
3. Try the reviewer with a technician on real batches and collect their feedback on the queue and the threshold.

## Contributing

Issues and pull requests are welcome. See [CONTRIBUTING.md](CONTRIBUTING.md) for setup, tests and the project rules, such as not rescoring the test set.

## License

The code in this repository is released under the [MIT License](LICENSE).
The Raptor Maps InfraredSolarModules dataset is not included and is not covered by this license. It stays under its publisher's terms, and that includes the example crops shown in `reports/`.
