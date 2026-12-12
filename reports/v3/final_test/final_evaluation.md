# Final test evaluation - release r1-baseline_v3

Model `release-r1-baseline_v3-baseline-hgb_all-20261211-split1f884f69-w68ce3de7a947`, threshold `0.15863836880606363` (fixed at validation; flag = score >= threshold).
Scored once on 2026-12-12T04:17:00+00:00 (3,992 images); every number below is derived from `reports/v3/final_test/predictions.csv` (SHA-256 `2faaeccca9f289bb…`).

## Verification before scoring

* Weights SHA-256 `68ce3de7a9475f4b85f89949ad4a8dbae574b1916629e8cf3bdb9cba5dcd7430` equals release.json and bundle.json.
* Split `data/processed/split_v3/splits.csv` SHA-256 `1f884f699b80c179bddc005572c9682e9afe2a5f5792d58d20eccb1cdfae44ec` equals the hash recorded at freeze.
* Cohort IDs and definitions saved before scoring: `reports/v3/final_test/cohorts.csv`, `reports/v3/final_test/cohorts.json` (cohorts.csv SHA-256 `ec0a738fcc480b75…`, recorded in scoring_run.json).

## Results

| Cohort | n (faults / normal) | AP | ROC-AUC | Faults in top 20 | TP | FP | TN | FN | Precision (95% CI) | Recall (95% CI) | False alerts / 100 normal (95% CI) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| **Primary: never in development** | 794 (390 / 404) | 0.9632 | 0.9574 | 20/20 | 350 | 49 | 355 | 40 | 0.877 (0.841-0.906) | 0.897 (0.863-0.924) | 12.1 (9.3-15.7) |
| Sensitivity: primary, no gallery/uncertain/pending links | 787 (390 / 397) | 0.9633 | 0.9569 | 20/20 | 350 | 49 | 348 | 40 | 0.877 (0.841-0.906) | 0.897 (0.863-0.924) | 12.3 (9.5-15.9) |
| Secondary: all current test | 3,992 (1,993 / 1,999) | 0.9607 | 0.9557 | 20/20 | 1,803 | 247 | 1,752 | 190 | 0.880 (0.865-0.893) | 0.905 (0.891-0.917) | 12.4 (11.0-13.9) |
| Validation (threshold chosen here) | 3,992 | 0.9634 | 0.9561 | 20/20 | 1,795 | 235 | 1,764 | 198 | 0.884 | 0.901 | 11.8 |

Intervals are 95% Wilson intervals for proportions; they ignore any correlation between crops from the same array, so treat them as lower bounds on the real uncertainty. AP and ROC-AUC are threshold-free.

## Recall by anomaly type at the frozen threshold

⚠ = fewer than 20 cases; one crop moves recall by 1/n (0.07 for 15 cases, 0.33 for 3). In the primary cohort: Diode-Multi 6, Hot-Spot 15, Hot-Spot-Multi 8, Soiling 3. **Soiling has only 3 primary cases**, so its primary recall says almost nothing.

| Anomaly type | Primary detected / total | Primary recall (95% CI) | Sensitivity detected / total | Secondary detected / total | Secondary recall (95% CI) |
|---|---|---|---|---|---|
| Cell | 67 / 75 | 0.89 (0.80-0.94) | 67 / 75 | 340 / 375 | 0.91 (0.87-0.93) |
| Cell-Multi | 47 / 48 | 0.98 (0.89-1.00) | 47 / 48 | 251 / 257 | 0.98 (0.95-0.99) |
| Cracking | 33 / 33 | 1.00 (0.90-1.00) | 33 / 33 | 187 / 188 | 0.99 (0.97-1.00) |
| Diode | 54 / 55 | 0.98 (0.90-1.00) | 54 / 55 | 287 / 298 | 0.96 (0.94-0.98) |
| Diode-Multi | 6 / 6 ⚠ | 1.00 (0.61-1.00) | 6 / 6 ⚠ | 33 / 35 | 0.94 (0.81-0.98) |
| Hot-Spot | 8 / 15 ⚠ | 0.53 (0.30-0.75) | 8 / 15 ⚠ | 34 / 50 | 0.68 (0.54-0.79) |
| Hot-Spot-Multi | 8 / 8 ⚠ | 1.00 (0.68-1.00) | 8 / 8 ⚠ | 44 / 49 | 0.90 (0.78-0.96) |
| Offline-Module | 30 / 39 | 0.77 (0.62-0.87) | 30 / 39 | 121 / 164 | 0.74 (0.67-0.80) |
| Shadowing | 33 / 42 | 0.79 (0.64-0.88) | 33 / 42 | 167 / 209 | 0.80 (0.74-0.85) |
| Soiling | 3 / 3 ⚠ | 1.00 (0.44-1.00) | 3 / 3 ⚠ | 40 / 41 | 0.98 (0.87-1.00) |
| Vegetation | 61 / 66 | 0.92 (0.83-0.97) | 61 / 66 | 299 / 327 | 0.91 (0.88-0.94) |

## Cohorts

* **primary** (794 images, 390 faults): Current (split v3) test images that were in the test partition of both split v1 and split v2, i.e. never assigned to any earlier training or validation set (never_in_development).
* **secondary** (3,992 images, 1,993 faults): All current (split v3) test images.
* **sensitivity** (787 images, 390 faults): Primary images remaining after removing those shown in a near-duplicate review gallery (viewed_in_review_gallery) and those with an uncertain or pending near-duplicate link to a training image (uncertain_link_to_train, unreviewed_link_to_train).
* Removed for the sensitivity cohort (7): #14059 No-Anomaly (gallery_viewed), #16684 No-Anomaly (pending_link), #17070 No-Anomaly (gallery_viewed), #17813 No-Anomaly (gallery_viewed), #18182 No-Anomaly (gallery_viewed), #18650 No-Anomaly (gallery_viewed), #18666 No-Anomaly (pending_link).

## Historical overlap

* Split v1 was used for EDA, feature design and the first baseline. 3,198 of the 3,992 current test images were then in v1 train or validation, so the 52 features, the feature groups and the HGB candidate set were shaped partly on them. The secondary (all-test) result is therefore optimistic for those design decisions and is reported for completeness only.
* Under split v2/v3 every current test image stayed in test: no released model was fitted on them and the threshold never saw them. The primary cohort was in test under every split and is the headline estimate.
* The sensitivity cohort additionally drops crops that a reviewer looked at in the near-duplicate galleries or that may duplicate a training crop. Primary vs sensitivity differ by 0.0001 AP and 0.000 recall, so those links do not drive the result.

## Error gallery (primary cohort)

![Primary errors](error_gallery_primary.png)

* Highest-scoring false alerts: #14511, #15590, #11955, #13071, #14052, #16418, #16693, #14864.
* Lowest-scoring missed faults: #3477, #2744, #3815, #4990, #6844, #729, #3506, #124.

## Files

* `reports/v3/final_test/cohorts.csv`
* `reports/v3/final_test/cohorts.json`
* `reports/v3/final_test/predictions.csv`
* `reports/v3/final_test/scoring_run.json`
* `reports/v3/final_test/metrics.json`
* `reports/v3/final_test/model_card.md`
* `reports/v3/final_test/error_gallery_primary.png`
