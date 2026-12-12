# Current test set: overlap with historical development sets

Current test partition: 3,992 images (split v3). No test image has been scored by any model.

| Where the current test images were in split v1 | images | share | v1 use |
|---|---|---|---|
| train | 2,391 | 59.9% | EDA, feature design, v1 baseline fitting |
| validation | 807 | 20.2% | v1 model comparison and selection |
| test | 794 | 19.9% | not scored |

In split v2 every current test image was already in test (3,992 of 3,992); v2 models (baseline, CNN 20/60 epochs) never trained or selected on them.

**Never in any development set:** 794 images (390 anomalous, 404 normal).
Test images shown in near-duplicate review galleries: 17 (of which 5 are in the never-in-development subset).
Test images with uncertain / unreviewed links to training images: 2 / 9.

## Implication for the final evaluation

* The hand-crafted features, the feature version and the baseline candidate set were designed while 3,198 of today's test images sat in v1 train or validation. A full-test score is therefore optimistic for anything decided in that phase.
* Plan to report the frozen release on (a) the full current test set and (b) the never-in-development subset, with the class counts below, and treat (b) as the cleaner estimate. Rare classes are small in (b).
* Evaluate once, after model and threshold selection on validation are frozen.

## Class counts

| original_label   |   current test |   never in development |
|:-----------------|---------------:|-----------------------:|
| Cell             |            375 |                     75 |
| Cell-Multi       |            257 |                     48 |
| Cracking         |            188 |                     33 |
| Diode            |            298 |                     55 |
| Diode-Multi      |             35 |                      6 |
| Hot-Spot         |             50 |                     15 |
| Hot-Spot-Multi   |             49 |                      8 |
| No-Anomaly       |           1999 |                    404 |
| Offline-Module   |            164 |                     39 |
| Shadowing        |            209 |                     42 |
| Soiling          |             41 |                      3 |
| Vegetation       |            327 |                     66 |

Per-image detail: `reports/v3/test_overlap.csv`.
