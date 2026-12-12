# Release r1-baseline_v3 - validation freeze

Model version `release-r1-baseline_v3-baseline-hgb_all-20261211-split1f884f69-w68ce3de7a947`. Validation only; the test split was not loaded.

* Split `data/processed/split_v3/splits.csv` SHA-256 `1f884f699b80c179bddc005572c9682e9afe2a5f5792d58d20eccb1cdfae44ec`; cohort: validation primary (one representative per reviewed group), 3,992 images (1,993 anomalies).
* Weights `model.joblib` SHA-256 `68ce3de7a9475f4b85f89949ad4a8dbae574b1916629e8cf3bdb9cba5dcd7430`.
* Rule: Highest precision among thresholds with anomaly recall >= 0.9; ties broken by higher recall, then higher threshold. Candidate thresholds are the distinct validation scores; flag = score >= threshold.
* Threshold: `0.15863836880606363`.

| Model | AP | ROC-AUC | Top 20 | Threshold | TP | FP | TN | FN | Precision | Recall | False alerts /100 normal |
|---|---|---|---|---|---|---|---|---|---|---|---|
| artifacts/baseline_v3 (selected) | 0.9634 | 0.9561 | 20/20 | 0.158638 | 1,795 | 235 | 1,764 | 198 | 0.8842 | 0.9007 | 11.76 |
| artifacts/cnn_e60_v3 (comparator) | 0.9256 | 0.9068 | 20/20 | 0.252110 | 1,794 | 655 | 1,344 | 199 | 0.7325 | 0.9002 | 32.77 |

The comparator's threshold applies the same rule to its own scores and is recorded for reference only.

## Recall by anomaly label at the frozen threshold

|                |   n |   recall |   missed |
|:---------------|----:|---------:|---------:|
| Cell           | 375 |    0.933 |       25 |
| Cell-Multi     | 256 |    0.953 |       12 |
| Cracking       | 188 |    0.979 |        4 |
| Diode          | 299 |    0.963 |       11 |
| Diode-Multi    |  35 |    0.857 |        5 |
| Hot-Spot       |  50 |    0.8   |       10 |
| Hot-Spot-Multi |  49 |    0.918 |        4 |
| Offline-Module | 164 |    0.701 |       49 |
| Shadowing      | 209 |    0.794 |       43 |
| Soiling        |  41 |    0.951 |        2 |
| Vegetation     | 327 |    0.899 |       33 |

## Verification

* Saved-score check: max |score - saved 6-decimal score| = 5.00e-07 over 3,992 images.
* CLI (`python -m src.predict`) on the cohort's crops: 3,992 rows, max score difference 0.0e+00, flags follow score >= threshold: True, counts reproduced: True.
