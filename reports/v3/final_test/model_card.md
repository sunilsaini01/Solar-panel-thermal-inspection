# Model card - r1-baseline_v3

| | |
|---|---|
| Model version | `release-r1-baseline_v3-baseline-hgb_all-20261211-split1f884f69-w68ce3de7a947` |
| Type | Histogram gradient boosting on 52 hand-crafted thermal features (`hgb_all`) |
| Input | One grayscale thermal crop of a single PV module, 24 px wide × 40 px high. Landscape crops (40 px wide × 24 px high) are accepted and rotated to portrait for scoring; other sizes are rejected |
| Output | Anomaly score 0-1 and a review flag (score >= threshold) |
| Threshold | `0.15863836880606363`, chosen on validation: highest precision with fault recall >= 0.90 |
| Weights SHA-256 | `68ce3de7a9475f4b85f89949ad4a8dbae574b1916629e8cf3bdb9cba5dcd7430` |
| Training data | Raptor Maps InfraredSolarModules (20,000 crops, 12 classes), split v3 `1f884f69` |

## Intended use

Rank a batch of module crops so a technician reviews the most likely faults first; the flag marks crops worth a look. It is a triage aid: it does not name the fault type, judge severity, or replace an on-site inspection.

## Test performance (one scoring, model and threshold fixed)

* **Primary cohort** (794 images never used in development, 390 faults): AP 0.963, ROC-AUC 0.957, 20/20 faults in the top 20, precision 0.877, recall 0.897 (0.86-0.92), 12.1 false alerts per 100 normal crops.
* Sensitivity cohort (787): AP 0.963, precision 0.877, recall 0.897.
* All current test (3,992; partly seen during early design, optimistic): AP 0.961, precision 0.880, recall 0.905.
* Validation (where the threshold was set): precision 0.884, recall 0.901.
* Weakest classes with at least 20 primary cases: Offline-Module 30/39, Shadowing 33/42, Cell 67/75. Classes with fewer than 20 primary cases: Diode-Multi (6), Hot-Spot (15), Hot-Spot-Multi (8), Soiling (3); Soiling has only 3.

## Limitations and claims that need a new inspection site

* The benchmark is about half faults; real inspections have far fewer. Precision and false alerts per batch will be worse at field prevalence even if recall holds. Precision at a site's real prevalence needs that site's data.
* All crops come from one public dataset with no site, camera, date or altitude metadata, and the test images are random members of the same pool. Nothing here shows the model works on a different plant, camera, flight height, season or module type. That claim, and whether the threshold still gives about 90% recall, needs a labelled sample from a new inspection site.
* Crops are assumed to be already cut out to one module. Errors in an upstream detector are not covered.
* Labels are the dataset's own and were not re-audited beyond the duplicate review: 8 label-conflict duplicates were excluded, 27 near-duplicate pairs are still pending review, and some high-scoring false alerts in the gallery may be mislabelled faults (not relabelled here).
* Recall for rare classes (Diode-Multi, Hot-Spot-Multi, Soiling, Hot-Spot) rests on very few cases.

Full report: `reports/v3/final_test/final_evaluation.md`. Metrics: `reports/v3/final_test/metrics.json`.
