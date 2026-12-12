<div align="center">

# Solar-Panel Thermal Inspection

**Ranks thermal (infrared) images of solar PV modules so a technician reviews the likeliest faults first, with a review threshold fixed in advance and a local app for working through the queue.**

[![tests](https://github.com/sunilsaini01/Solar-panel-thermal-inspection/actions/workflows/tests.yml/badge.svg)](https://github.com/sunilsaini01/Solar-panel-thermal-inspection/actions/workflows/tests.yml)
[![Python 3.11](https://img.shields.io/badge/Python-3.11-3776AB?style=flat-square&logo=python&logoColor=white)](https://www.python.org/downloads/release/python-3110/)
[![scikit-learn 1.9](https://img.shields.io/badge/scikit--learn-1.9-F7931E?style=flat-square&logo=scikitlearn&logoColor=white)](https://scikit-learn.org/)
[![PyTorch 2.15](https://img.shields.io/badge/PyTorch-2.15-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Streamlit 1.68](https://img.shields.io/badge/Streamlit-1.68-FF4B4B?style=flat-square&logo=streamlit&logoColor=white)](https://streamlit.io/)
[![License: MIT](https://img.shields.io/github/license/sunilsaini01/Solar-panel-thermal-inspection?style=flat-square)](LICENSE)
[![Last commit](https://img.shields.io/github/last-commit/sunilsaini01/Solar-panel-thermal-inspection?style=flat-square)](https://github.com/sunilsaini01/Solar-panel-thermal-inspection/commits/main)

[Overview](#overview) · [Features](#key-features) · [Screenshots](#screenshots) · [How it works](#how-it-works) · [Dataset](#dataset) · [EDA](#exploratory-data-analysis) · [Models](#models) · [Results](#results) · [Getting started](#getting-started) · [Tests](#testing) · [Limitations](#limitations) · [Docs](#documentation)

</div>

---

## Overview

A drone thermal survey of a solar farm produces thousands of small images, one per module. Most modules are healthy, and a technician has to find the few that are not: hot cells, failed bypass diodes, cracked glass, soiling, vegetation, shadows and modules that are offline.

This project turns those images into a **review queue**:

1. Every crop gets an **anomaly score**. The queue is sorted by that score, so the likeliest faults come first.
2. A crop is **flagged for review** when its score reaches a threshold. The threshold was chosen on validation data before the test set was used, to catch about 90% of faults.
3. The **model** is gradient boosting on 52 hand-crafted thermal features. A compact CNN was trained as a comparison and scored lower.
4. The frozen model was **evaluated once** on test images that were never used during development. It is reported with honest per-class results and limits.
5. A **local Streamlit app** lets a technician upload crops, work through the ranked queue, open each image enlarged and download the results as CSV.

**Headline result.** The frozen model was evaluated on 794 test images never used during development:
- All 20 of the highest-ranked crops were real faults.
- At the review threshold, it caught **about 90% of faults (350 of 390)**, with **12 false alerts per 100 normal modules** (AP 0.963).
- Recall is lower for Hot-Spot, Offline-Module and Shadowing faults.

> **Data notice.** The images come from the public **Raptor Maps InfraredSolarModules** dataset. It isn't included in this repository; see [Dataset](#dataset). The benchmark is about half faults, far more than a real inspection would see, so expect more false alerts per batch in the field.

---

## Key features

| Feature | What it does | How it was checked |
|:---|:---|:---|
| **Duplicate-aware splits** | 60/20/20 train/validation/test split that keeps exact and reviewed near-duplicates in one partition | Tests confirm no shared group or pixel hash across partitions, and all 12 labels in every split |
| **Thermal features** | 52 hand-crafted features in 8 groups (contrast, hot blobs, local peaks, row/column profiles, edges and more) | Grouped cross-validation inside the training split; each group's value measured by ablation |
| **Baseline model** | Histogram gradient boosting, selected over logistic regression on validation data | Hyperparameters by 5-fold grouped CV on train only; compared with simple single-feature references |
| **Compact CNN** | Two-layer convolutional network (4,833 parameters), trained for 60 epochs as a comparison | Checkpoint chosen by validation AP; same inference path as the baseline |
| **Batch scorer (CLI)** | Scores a folder of crops and writes a ranked CSV with scores, flags and per-file errors | Reproduces saved validation scores to within 5e-7; bad files become error rows instead of stopping the batch |
| **Frozen release** | Threshold chosen by a written rule on validation, then frozen with weight and split hashes | The CLI must reproduce every score, flag and count before the release is published; releases are immutable |
| **One-time test evaluation** | Scores the test set once and reports three cohorts from the same predictions | Release and split hashes verified first; cohort IDs saved before scoring; reruns reuse the saved predictions |
| **Reviewer app** | Upload, ranked queue, enlarged preview, review flag, CSV download | Its CSV matches the CLI byte for byte; checked in a real browser (Chrome) |

---

## Screenshots

| | |
|:---:|:---:|
| ![Reviewer app: the ranked queue after uploading the 47-file validation demo folder](docs/images/app_queue.png) | ![Opening a crop: the original image enlarged with nearest-neighbour interpolation, with its rank, inspection priority and review flag](docs/images/app_crop.png) |
| **Review queue:** 47 files uploaded, 42 scored, 5 rejected with reasons, 22 above the threshold | **Open a crop:** the original enlarged pixel-for-pixel, with rank, priority and flag |

*Local demo on validation crops plus deliberately invalid files.*

---

## How it works

```mermaid
flowchart LR
    classDef data fill:#e0f2fe,stroke:#0284c7,stroke-width:2px,color:#0c4a6e
    classDef step fill:#ede9fe,stroke:#7c3aed,stroke-width:2px,color:#4c1d95
    classDef gate fill:#fee2e2,stroke:#dc2626,stroke-width:2px,color:#7f1d1d
    classDef out fill:#d1fae5,stroke:#059669,stroke-width:2px,color:#064e3b

    Raw[("Raptor Maps crops<br>20,000 thermal images")]:::data --> Audit["Audit and<br>duplicate review"]:::step
    Audit --> Split["Duplicate-aware split v3<br>train / validation / test"]:::step
    Split --> Feat["52 thermal features<br>+ training-only stats"]:::step
    Feat --> Train["Gradient boosting<br>(CNN for comparison)"]:::step
    Train --> Thr["Threshold rule on validation<br>freeze release r1"]:::gate
    Thr --> Test["Test set scored once<br>three cohorts"]:::gate
    Thr --> CLI["Batch scorer<br>folder to ranked CSV"]:::out
    Thr --> App["Streamlit reviewer<br>same scoring code"]:::out
```

**In short:**
- **One input contract.** Every crop must be 24 px wide × 40 px high and is converted to grayscale. A landscape crop (40 px wide × 24 px high) is rotated back. Any other size is rejected rather than resized, because resampling can erase a one-pixel hot spot.
- **One scoring path.** Training reports, the CLI, the release check, the test evaluation and the app all score through `src.predict.load_bundle` and `score_sources`. Preprocessing, ranking, error handling and the threshold therefore can't drift apart.
- **Validation decides, test confirms.** The model and threshold were chosen on validation data and frozen with SHA-256 hashes of the weights and the split. Only then was the test set scored, once.

---

## Dataset

**Raptor Maps InfraredSolarModules.** These are 20,000 thermal crops of single PV modules, cut from drone imagery, in 12 classes: 11 fault types plus `No-Anomaly`. The accompanying `module_metadata.json` maps each image ID to its path and original class. [Publisher's dataset and class definitions](https://github.com/RaptorMaps/InfraredSolarModules)

| Stage | Images |
|:---|---:|
| Records in the metadata | 20,000 |
| After the audit (12 images in 6 identical-pixel pairs with conflicting labels removed) | 19,988 |
| In split v3 (16 exact duplicates and 8 label conflicts logged and excluded) | 19,964 |
| Train · validation · test | 11,980 · 3,992 · 3,992 |

The binary task is *fault* (any class other than `No-Anomaly`) versus *normal*. Original class names are kept for per-class reporting.

<p align="center">
  <img src="reports/class_examples.png" alt="One enlarged example crop for each of the 12 classes" width="720">
</p>

### Duplicate policy (split v3)

Duplicates inflate scores if copies land on both sides of a split, so they were reviewed by hand. Decisions come only from `data/reviewed/`, and the exclusion log is `data/reviewed/exclusions_v3.csv`.

| Case | Policy |
|:---|:---|
| Exact duplicates, same label (16) | Keep the lowest ID; log the other copy |
| Confirmed near-duplicates, same binary label (1 pair: 15821/16113) | Keep both in one partition and one CV fold; evaluation scores one representative per group (lowest ID) |
| Confirmed near-duplicates, conflicting binary labels (4 pairs) | Publisher labels kept; both members excluded from training and primary metrics pending adjudication |
| Uncertain pairs (26) | Not grouped. Validation images linked to a training image are flagged for a sensitivity analysis |
| Unreviewed candidates on the base split (27, `data/reviewed/unreviewed_candidates_split84d60a2b.csv`) | Not decided; flagged like uncertain links |

Split v3 applies this policy to the frozen split v2 without reshuffling, so every retained image keeps its partition. Split v3's SHA-256 is `1f884f699b80c179bddc005572c9682e9afe2a5f5792d58d20eccb1cdfae44ec`.

---

## Exploratory data analysis

All EDA uses the **training split only**; validation and test were not loaded. Figures and tables are generated by `scripts/eda.py`. The full numbers are in [reports/v3/eda/eda_report.md](reports/v3/eda/eda_report.md), and the decisions they led to are in [reports/eda/FINDINGS.md](reports/eda/FINDINGS.md).

### Class balance

<p align="center">
  <img src="reports/v3/eda/class_counts.png" alt="Training images per label: 5,998 No-Anomaly and 5,982 faults across 11 classes, from Cell 1,125 down to Diode-Multi 105" width="640">
</p>

The data is balanced between normal and faulty overall, but the fault classes are not balanced with each other: Diode-Multi has 105 training images, against 1,125 for Cell. Splits are stratified, recall is reported per class, and small classes are marked as small wherever results are shown.

### What the faults look like

<p align="center">
  <img src="reports/v3/eda/examples_grid.png" alt="Eight random training crops for each label, raw grey levels" width="420">
</p>

<p align="center">
  <img src="reports/v3/eda/mean_images.png" alt="Mean normalised crop per label, and its difference from No-Anomaly" width="860">
</p>

The averaged crops show each fault's typical pattern:
- Diode and Hot-Spot-Multi faults appear as **vertical bands**.
- Cell and Vegetation faults appear as **warm patches at the bottom edge**.
- Shadowing appears as a **cool, low-contrast region**.
- Every class has a cooler 1–2 px frame around the module, so most features are measured on the interior.

### Brightness is relative, contrast is the signal

<p align="center">
  <img src="reports/v3/eda/brightness_vs_contrast.png" alt="Left: absolute median brightness overlaps heavily between normal and anomalous crops. Right: relative contrast (p99 minus median) separates them clearly" width="720">
</p>

Grey levels are relative to each drone frame, not absolute temperatures. Absolute brightness overlaps heavily between normal and faulty crops, while **contrast relative to the module's own median** separates them clearly. Most features are built that way. Absolute-brightness features are kept in their own group and tested with and without (see [Models](#models)).

### Where the hottest pixel falls

<p align="center">
  <img src="reports/v3/eda/hotspot_location.png" alt="Hottest-pixel location heatmaps per label; Cell and Vegetation cluster at the bottom edge, Diode in two vertical bands" width="860">
</p>

Hot pixels are roughly balanced left and right, but Cell and Vegetation faults cluster at the bottom. A horizontal flip is therefore a safe augmentation, and a vertical flip is not.

### Which features separate faults from normal

<p align="center">
  <img src="reports/v3/eda/feature_separation.png" alt="Top 20 single features by separation; contrast_max, contrast_p99 and local_p99 lead" width="640">
</p>

<p align="center">
  <img src="reports/v3/eda/feature_correlation.png" alt="Spearman correlation matrix of the 52 features; the blob families are highly correlated with each other" width="640">
</p>

- **Strongest single features:** `contrast_max` (single-feature AUC 0.851), `contrast_p99` (0.828) and `local_p99` (0.803).
- **Redundancy:** the blob features are highly correlated with each other. That is harmless for tree models, which is one reason gradient boosting beat logistic regression.
- **Hardest classes:** Offline-Module and Shadowing. Offline modules are uniformly warm, so they show little contrast inside the panel, and shadows are cool and low-contrast.

### Feature engineering

| Group | Features | What it captures |
|:---|---:|:---|
| absolute | 5 | Grey-level percentiles, min and max (frame-dependent; tested separately) |
| spread | 4 | Standard deviation, IQR, skew, kurtosis |
| contrast | 6 | Hot and cold extremes relative to the module median, hottest z-score, cold area |
| blob | 18 | Size, shape and count of hot regions at fixed, adaptive and whole-crop thresholds |
| local | 4 | Local peaks against their neighbourhood |
| profile | 7 | Row and column steps, ranges and bands (diode strings show as bands) |
| structure | 4 | Gradients and left/right, top/bottom asymmetry |
| edge | 4 | Bottom, top and side edges against the interior |

Results from 5-fold grouped CV inside the training split (logistic regression):

| Feature set | AP | ROC-AUC |
|:---|---:|---:|
| Single feature `contrast_p95` (plan baseline) | 0.76 | 0.74 |
| Version 1, 42 features | 0.909 | 0.894 |
| **Version 2, all 8 groups (52 features)** | **0.922** | **0.906** |
| Version 2 without absolute brightness (47) | 0.915 | 0.898 |

The first two rows were measured during feature design on split v1 ([FINDINGS.md](reports/eda/FINDINGS.md)); the version 2 rows are from split v3.

---

## Models

### Baseline: gradient boosting on thermal features

Candidates were tuned by 5-fold grouped cross-validation on the training split, then compared once on validation (3,992 crops):

| Model | Validation AP | ROC-AUC | Faults in top 20 | 2% prevalence what-if, P@20 |
|:---|---:|---:|:---:|---:|
| Reference: random | 0.506 | 0.509 | 9/20 | 0.02 |
| Reference: single feature `contrast_max` | 0.876 | 0.853 | 20/20 | 0.71 |
| Logistic regression, 52 features | 0.926 | 0.908 | 20/20 | 0.79 |
| Gradient boosting, 47 features (no absolute brightness) | 0.953 | 0.942 | 20/20 | 0.89 |
| **Gradient boosting, 52 features (selected)** | **0.963** | **0.956** | **20/20** | **0.89** |

The *2% prevalence what-if* keeps every normal validation crop and resamples faults down to 2% of each pool (500 draws). It estimates how the top of the queue would look at field-like fault rates; it is not a measured field result. Validation is about half faults, so even a weak ranking fills the top 20, and P@20 alone can't separate the models.

### Comparison: compact CNN

- **Architecture:** `conv16-conv32-gap-linear`: two convolution blocks, global average pooling and one linear layer. It has 4,833 parameters and takes the whole crop, with pixels standardised using training-split statistics.
- **Training:** binary cross-entropy (`BCEWithLogitsLoss`), Adam with learning rate 1e-3, batch 64, up to 60 epochs. The checkpoint is chosen by validation AP, and pixel statistics come from the training split only.

<p align="center">
  <img src="docs/images/cnn_training.png" alt="CNN validation AP rises from 0.66 to 0.926 by epoch 60, below the gradient-boosting line at 0.963" width="720">
</p>

<p align="center">
  <img src="docs/images/model_comparison.png" alt="Validation AP: gradient boosting 0.963, CNN 0.926, logistic regression 0.926, single feature 0.876" width="720">
</p>

The CNN improved steadily but stayed below gradient boosting: AP 0.926 against 0.963. At the same 90% recall rule, the CNN would raise **655 false alerts** on validation, compared with **235** for gradient boosting. Gradient boosting was selected; the CNN is kept as a recorded comparator. `reports/v3/comparison.md` compares all five saved models on the same validation cohorts.

---

## Results

### Threshold and release (validation only)

`src.evaluate` chooses the review threshold on validation with a rule written in advance: **the highest precision among thresholds with at least 90% fault recall.** Ties go to higher recall, then the higher threshold. The candidate thresholds are the distinct validation scores, and a crop is flagged when score ≥ threshold. The release is staged, checked through the CLI, and only then published. Releases are immutable.

| Item | Value |
|:---|:---|
| Release version | `release-r1-baseline_v3-baseline-hgb_all-20261211-split1f884f69-w68ce3de7a947` |
| Threshold | `0.15863836880606363` |
| Validation (3,992 crops, 1,993 faults) | TP 1,795 · FP 235 · TN 1,764 · FN 198 · precision 0.884 · recall 0.901 · 11.8 false alerts per 100 normal |
| Ranking | AP 0.963 · ROC-AUC 0.956 · 20/20 faults in the top 20 |
| Comparator (CNN, same rule) | threshold 0.2521 · TP 1,794 · FP 655 · precision 0.733 (recorded only) |
| Weakest recall at the threshold | Offline-Module 0.70 · Shadowing 0.79 · Hot-Spot 0.80 |

`release.json` also records the weights hash, split hash, preprocessing, feature order and verification results. The readable summary is [reports/v3/release_validation.md](reports/v3/release_validation.md).

### Final test evaluation (scored once)

`src.final_eval` runs in this order:
1. It verifies the release and split hashes.
2. It saves the cohort IDs and their definitions.
3. It scores all 3,992 test images once.
4. It derives every cohort's metrics from that single prediction file.

The model and threshold stay fixed throughout.

| Cohort | n (faults) | AP | ROC-AUC | Top 20 | TP / FP / TN / FN | Precision | Recall | False alerts /100 normal |
|:---|:---|---:|---:|:---:|:---|---:|---:|---:|
| **Primary:** never in a development set | 794 (390) | **0.963** | 0.957 | 20/20 | 350 / 49 / 355 / 40 | **0.877** | **0.897** | **12.1** |
| Sensitivity: primary without gallery-viewed, uncertain or pending links | 787 (390) | 0.963 | 0.957 | 20/20 | 350 / 49 / 348 / 40 | 0.877 | 0.897 | 12.3 |
| Secondary: all test (partly seen in early design; optimistic) | 3,992 (1,993) | 0.961 | 0.956 | 20/20 | 1,803 / 247 / 1,752 / 190 | 0.880 | 0.905 | 12.4 |

<p align="center">
  <img src="docs/images/test_recall_by_type.png" alt="Primary-cohort recall by fault type: Cracking 33/33 down to Hot-Spot 8/15; Soiling, Diode-Multi, Hot-Spot-Multi and Hot-Spot are small samples" width="720">
</p>

**Small classes.** The primary cohort has only 3 Soiling, 6 Diode-Multi, 8 Hot-Spot-Multi and 15 Hot-Spot cases, so one crop moves their recall by 0.07–0.33. The weakest classes with enough cases are **Offline-Module (30/39)** and **Shadowing (33/42)**.

**Why three cohorts?** Split v1 was used for EDA and feature design, and 3,198 of today's 3,992 test images were in its train or validation sets. The features were therefore shaped partly on them, which makes the all-test number optimistic. The **794 images that were in the test set under every split** are the headline estimate. The sensitivity cohort also drops crops a reviewer looked at, or that may duplicate a training crop. The result barely moves, so those links don't drive it.

<p align="center">
  <img src="reports/v3/final_test/error_gallery_primary.png" alt="Primary-cohort errors: the highest-scoring false alerts and the lowest-scoring missed faults" width="860">
</p>

*Top row:* the most confident false alerts. Several look like real hot stripes and may be mislabelled faults; they were not relabelled. *Bottom row:* the faults the model was most sure were normal.

Full report: [final_evaluation.md](reports/v3/final_test/final_evaluation.md) · [model card](reports/v3/final_test/model_card.md) · [metrics.json](reports/v3/final_test/metrics.json).

---

## Reviewer app

The app loads the release named in `artifacts/release/LATEST.json` (r1-baseline_v3) and shows its model version. Uploads are scored with `src.predict.load_bundle` and `score_sources`, the same code the CLI uses, so preprocessing, ranking, per-file errors and the threshold are identical.

- **Queue:** files are ranked by full-precision inspection priority (the anomaly score), with ties going to the lower image ID.
- **Preview:** any crop can be opened enlarged with nearest-neighbour interpolation, sent as lossless PNG and shown at its exact pixel size, alongside its rank and review flag.
- **Errors:** files that can't be read, or are the wrong size, are listed with the reason and get no score.
- **Download:** the CSV is byte-for-byte the file `python -m src.predict` writes.
- **Top 20 vs threshold:** "Top 20" is a fixed-size shortlist of the first 20 rows. "Above the review threshold" means score >= 0.15863836880606363, and how many crops pass varies from batch to batch.
- **Demo:** the sidebar option "Demo folder (validation crops)" loads `data/demo_crops_v3`.
- **Local only:** `.streamlit/config.toml` binds the app to localhost and turns off usage statistics.

`reports/v3/app_verification.md` records the check of the app against the CLI on the demo folder: 47 files, 42 scored, 5 errors, 22 above the threshold. Download bytes, file order, ranks, exact scores, flags, top-20 membership, error rows and the model version shown all matched.

---

## Getting started

### Requirements

- Python 3.11. Tested with 3.11.9 and torch 2.15.0+cpu on Windows 11. CI runs on Ubuntu.
- About 100 MB of disk space for the dataset and caches.
- Commands below are for **PowerShell**, run from the project root.

### Setup

Create the environment and install the pinned packages. Then install CPU PyTorch from the official index; it's only needed for the CNN.

```powershell
py -3.11 -m venv .venv
$py = ".\.venv\Scripts\python.exe"
& $py -m pip install -r requirements.txt
& $py -m pip install torch --index-url https://download.pytorch.org/whl/cpu
```

### Get the dataset

Download the archive and record its source and SHA-256 hash. For a manual download, save the ZIP to `data/raw/` with its original filename and run the same block. [Download the official ZIP](https://raw.githubusercontent.com/RaptorMaps/InfraredSolarModules/master/2020-02-14_InfraredSolarModules.zip)

The publisher describes about 20,000 images at 24 × 40 pixels. Its class table totals 20,006, so use the audit on your copy for the exact usable counts. Keep the archive's directory layout so the metadata paths resolve.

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

### Pipeline commands

Every command below has been run end to end on this project. Set `$py` as above first. Split v3 is the current split; earlier splits and models are kept unchanged for comparison.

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

# 12. Reviewer app: verify it against the CLI on the demo folder, then launch it
& $py scripts/verify_app.py --folder data/demo_crops_v3 --report reports/v3/app_verification.md
& $py -m streamlit run app.py

# 13. Tests
& $py -m pytest -q

# README figures (drawn from saved results; no training or scoring)
& $py scripts/readme_figures.py --out docs/images
```

### Launch the reviewer app

```powershell
& .\.venv\Scripts\python.exe -m streamlit run app.py
```

It opens **http://localhost:8501** and listens on this machine only.

### Batch scorer output

`src.predict` loads a bundle according to its `model_type`:
- **baseline:** the joblib model, with features in the bundle's order.
- **cnn:** `build_model()` with `model.pt`, the bundle's preprocessing and training mean/std, then `eval()`, `inference_mode()` and sigmoid.

It writes one row per input file: `image_id, file_name, anomaly_score, review_flag, model_version, status`.
- **Ranking:** valid crops are ranked by full-precision score, highest first, with ties broken by image ID.
- **Review flag:** stays blank until a bundle stores a threshold.
- **Errors:** unreadable files (`decode_error`) become error rows at the end, and so do crops that are neither 24 px wide × 40 px high nor 40 px wide × 24 px high (`wrong_size`). The rest of the batch is still scored.
- **Model version:** always ends in `-w` plus the first 12 hex characters of the weights file's SHA-256, so distinct checkpoints never share a version.

`scripts/make_demo_folder.py` never deletes a folder tree. It replaces only files it wrote before, which are listed in `.demo_manifest.json`. If `--out` holds anything else, it stops and changes nothing.

---

## Testing

| Test file | Tests | What it covers |
|:---|---:|:---|
| `test_split_integrity.py` | 7 | Unique IDs, exclusions reconcile, no group or pixel-hash overlap, all labels in every split, reviewed groups kept together |
| `test_split_v3.py` | 7 | Duplicate policy, exclusions, unchanged partitions, cohort flags |
| `test_preprocess_features.py` | 15 | Input contract, rotation, error messages, normalisation, features |
| `test_baseline.py` | 3 | Top-20 tie-breaking by image ID; saved bundle reproduces its validation scores |
| `test_inference.py` | 14 | Batch scorer for baseline and CNN bundles, ranking, flags, errors, version hashes |
| `test_train_cnn.py` | 5 | Model output shape, test rows dropped, train-only statistics, stale caches rejected, dry run writes nothing |
| `test_evaluate.py` | 7 | Threshold rule edge cases; release reload and threshold equality |
| `test_final_eval.py` | 9 | Cohorts, release and split hashes, saved predictions, regenerated metrics, never rescoring |
| `test_app.py` | 11 | App vs CLI, nearest-neighbour preview, demo-folder safety, headless app render |
| **Total** | **78** | |

```powershell
& .\.venv\Scripts\python.exe -m pytest -q
```

GitHub Actions ([tests.yml](.github/workflows/tests.yml)) runs the suite on every push and pull request to `main`. The dataset, processed splits and frozen release are git-ignored, so on GitHub 46 tests run and the 32 that need those files skip. Run the full suite locally after the pipeline.

---

## Project structure

```text
Solar-panel-thermal-inspection/
├── app.py                          # Local Streamlit reviewer for the frozen release
├── src/
│   ├── preprocess.py               # Shared input contract, normalisation, image cache
│   ├── features.py                 # 52 hand-crafted features in 8 groups
│   ├── train_baseline.py           # Logistic regression / gradient boosting baseline
│   ├── train_cnn.py                # Compact grayscale CNN trainer (--dry-run available)
│   ├── predict.py                  # Folder-to-CSV batch scorer for baseline and CNN bundles
│   ├── evaluate.py                 # Validation threshold selection and release freeze
│   ├── final_eval.py               # One-time test evaluation of the frozen release
│   └── reviewer.py                 # Reviewer logic (no Streamlit): scoring via src.predict, queue, CSV, preview
├── scripts/
│   ├── audit_data.py               # Manifest and exclusion log
│   ├── preview_classes.py          # One enlarged crop per class
│   ├── near_duplicates.py          # Closest cross-partition pairs + review galleries
│   ├── make_splits.py              # Duplicate- and group-aware 60/20/20 split
│   ├── apply_duplicate_policy.py   # Split v3: policy exclusions on the frozen split, cohort flags
│   ├── eda.py                      # Training-split EDA figures and report
│   ├── make_demo_folder.py         # Mixed folder of validation crops and invalid files (never deletes foreign files)
│   ├── verify_scorer.py            # Scorer vs saved validation scores + mixed-folder checks
│   ├── verify_app.py               # Reviewer app vs CLI on the same folder
│   ├── compare_models.py           # Bundles compared on one split's validation cohorts
│   ├── test_overlap.py             # Current test set vs historical development sets
│   └── readme_figures.py           # Result figures for this README (from saved outputs)
├── data/
│   ├── raw/                        # Source ZIP, provenance and extracted crops (git-ignored)
│   ├── processed/                  # Manifest, splits, caches, features; split_v3/ (git-ignored)
│   └── reviewed/                   # Review decisions, groups, pending pairs, exclusions_v3.csv
├── artifacts/
│   ├── baseline_v3/, cnn_e60_v3/   # Split-v3 models
│   ├── baseline/, cnn/, cnn_e60/   # Split-v2 models (kept for comparison)
│   ├── baseline_split_v1/          # First baseline and split, kept for comparison
│   └── release/                    # Frozen releases (r1-baseline_v3) and LATEST.json (git-ignored)
├── reports/                        # EDA, galleries, validation results; v3/ for split v3, v3/final_test/ for the test evaluation
├── docs/images/                    # Screenshots and result figures used in this README
├── tests/                          # 78 tests (see Testing)
├── .github/                        # CI workflow, issue and pull request templates
├── .streamlit/config.toml          # Reviewer listens on localhost only; no usage statistics
├── plan.md                         # Six-week implementation guide
├── solar_inspection_workflow.pdf   # One-page workflow and checkpoints
└── requirements.txt                # Pinned dependencies (PyTorch installed separately)
```

---

## Limitations

This is a portfolio project, and its known limits are stated openly:

- **One dataset, no site metadata.** All crops come from one public dataset with no site, camera, date or altitude information, and the test images are random members of the same pool. Nothing here shows the model works on a different plant, camera, flight height, season or module type. That claim, and whether the threshold still gives about 90% recall, needs a labelled sample from a new inspection site.
- **Benchmark prevalence.** The test set is about half faults; a real inspection has far fewer. Precision and false alerts per batch will be worse in the field even if recall holds.
- **Weak classes.** Recall is lowest for Offline-Module, Shadowing and Hot-Spot. Rare classes (Soiling, Diode-Multi, Hot-Spot-Multi, Hot-Spot) rest on very few test cases.
- **Labels.** Labels are the dataset's own and were not re-audited beyond the duplicate review. Four confirmed label-conflict pairs await adjudication (5687/15571, 1448/16999, 1594/13046, 4616/10147). Some high-scoring false alerts may be mislabelled faults.
- **Pending review.** 26 uncertain and 27 unreviewed near-duplicate pairs are not decided. Excluding their linked images changes validation AP by at most 0.0002.
- **Crops are given.** The model assumes crops are already cut out to one module; errors in an upstream detector are not covered.
- **Test set is spent.** Release r1 has used the test set. Any new model or threshold must be chosen on validation data and confirmed on new data.

---

## Documentation

| Document | Contents |
|:---|:---|
| [model_card.md](reports/v3/final_test/model_card.md) | Intended use, test performance, limitations and claims that need a new site |
| [final_evaluation.md](reports/v3/final_test/final_evaluation.md) | Full test report: cohorts, confusion counts, recall by type, error gallery |
| [release_validation.md](reports/v3/release_validation.md) | Threshold selection and release verification on validation |
| [comparison.md](reports/v3/comparison.md) | All five saved models on the same validation cohorts |
| [baseline_validation.md](reports/v3/baseline_validation.md) | Baseline candidates, per-class AUC, top-20 queue |
| [eda_report.md](reports/v3/eda/eda_report.md) · [FINDINGS.md](reports/eda/FINDINGS.md) | EDA numbers and the preprocessing decisions they led to |
| [test_overlap.md](reports/v3/test_overlap.md) | How the test set overlaps with earlier development splits |
| [scorer_verification.md](reports/v3/scorer_verification.md) · [app_verification.md](reports/v3/app_verification.md) | CLI and app reproduce saved scores and each other |
| [plan.md](plan.md) · [workflow PDF](solar_inspection_workflow.pdf) | Original six-week plan and one-page workflow |
| [CONTRIBUTING.md](CONTRIBUTING.md) | Setup, tests and project rules for contributors |

---

## Next steps

1. Decide the four label conflicts and review the 27 pending near-duplicate pairs.
2. Collect a labelled sample from a new inspection site to test whether the model and threshold transfer.
3. Try the reviewer with a technician on real batches and collect their feedback on the queue and the threshold.

---

## Contributing

Issues and pull requests are welcome. See [CONTRIBUTING.md](CONTRIBUTING.md) for setup, tests and the project rules, such as not rescoring the test set.

## Acknowledgements and license

- **InfraredSolarModules** by [Raptor Maps](https://github.com/RaptorMaps/InfraredSolarModules). The dataset is not included and is not covered by this project's license. It stays under its publisher's terms, and that includes the example crops shown in `reports/` and `docs/`.
- The code in this repository is released under the [MIT License](LICENSE).

<div align="center">

Built by [@sunilsaini01](https://github.com/sunilsaini01)

</div>
