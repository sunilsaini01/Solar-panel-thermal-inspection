# Baseline - validation results

Validation: 3992 crops, anomaly fraction 0.499. Test split not used.
Hyperparameters were chosen by 5-fold grouped CV on the training split; candidates are compared here on validation.

P@20 ranks by score descending, ties broken by image ID. Because validation is about 50% anomalous, even random ranking gets about 10/20, so P@20 saturates here.
The **2% scenario** keeps every normal validation crop and resamples 41 anomalies per pool (500 draws). It is a what-if for field-like prevalence, not a measured field result.

| model                   |   val AP |   val ROC-AUC | P@20   | 2% scenario P@20 (p05-p95)   |   train CV AP |
|:------------------------|---------:|--------------:|:-------|:-----------------------------|--------------:|
| logreg_all              |    0.926 |         0.908 | 20/20  | 0.79 (0.65-0.90)             |         0.922 |
| logreg_no_absolute      |    0.918 |         0.898 | 20/20  | 0.78 (0.65-0.90)             |         0.915 |
| hgb_all (selected)      |    0.963 |         0.956 | 20/20  | 0.89 (0.75-1.00)             |         0.960 |
| hgb_no_absolute         |    0.953 |         0.942 | 20/20  | 0.89 (0.75-1.00)             |         0.953 |
| reference: random       |    0.506 |         0.509 | 9/20   | 0.02 (0.00-0.10)             |       nan     |
| reference: contrast_p95 |    0.791 |         0.766 | 20/20  | 0.47 (0.30-0.60)             |       nan     |
| reference: contrast_max |    0.876 |         0.853 | 20/20  | 0.71 (0.60-0.80)             |       nan     |

## ROC-AUC per anomaly label vs No-Anomaly (validation)

|                |   n (val) |   logreg_all |   logreg_no_absolute |   hgb_all |   hgb_no_absolute |   reference: contrast_p95 |   reference: contrast_max |
|:---------------|----------:|-------------:|---------------------:|----------:|------------------:|--------------------------:|--------------------------:|
| Cell           |   375.000 |        0.939 |                0.934 |     0.968 |             0.952 |                     0.680 |                     0.892 |
| Cell-Multi     |   256.000 |        0.966 |                0.968 |     0.976 |             0.978 |                     0.855 |                     0.951 |
| Cracking       |   188.000 |        0.984 |                0.980 |     0.990 |             0.986 |                     0.951 |                     0.976 |
| Diode          |   299.000 |        0.949 |                0.941 |     0.981 |             0.976 |                     0.923 |                     0.914 |
| Diode-Multi    |    35.000 |        0.911 |                0.896 |     0.931 |             0.925 |                     0.765 |                     0.786 |
| Hot-Spot       |    50.000 |        0.815 |                0.784 |     0.922 |             0.871 |                     0.684 |                     0.740 |
| Hot-Spot-Multi |    49.000 |        0.954 |                0.949 |     0.966 |             0.954 |                     0.824 |                     0.846 |
| Offline-Module |   164.000 |        0.730 |                0.690 |     0.878 |             0.842 |                     0.627 |                     0.632 |
| Shadowing      |   209.000 |        0.766 |                0.743 |     0.908 |             0.877 |                     0.663 |                     0.690 |
| Soiling        |    41.000 |        0.961 |                0.964 |     0.985 |             0.981 |                     0.776 |                     0.929 |
| Vegetation     |   327.000 |        0.927 |                0.921 |     0.957 |             0.945 |                     0.682 |                     0.836 |

## Validation cohorts

primary = one representative per reviewed group; label-conflict pairs are excluded from the split. Sensitivity cohorts drop validation images linked to a training image by an uncertain (and unreviewed) near-duplicate pair.

| model                   | cohort                        |    n |   anomalies |     AP |   ROC-AUC |   top 20 |
|:------------------------|:------------------------------|-----:|------------:|-------:|----------:|---------:|
| hgb_all                 | primary                       | 3992 |        1993 | 0.9634 |    0.9561 |       20 |
| hgb_all                 | omit_uncertain                | 3982 |        1993 | 0.9635 |    0.9559 |       20 |
| hgb_all                 | omit_uncertain_and_unreviewed | 3974 |        1993 | 0.9635 |    0.9557 |       20 |
| reference: contrast_p95 | primary                       | 3992 |        1993 | 0.7909 |    0.7657 |       20 |
| reference: contrast_p95 | omit_uncertain                | 3982 |        1993 | 0.7910 |    0.7649 |       20 |
| reference: contrast_p95 | omit_uncertain_and_unreviewed | 3974 |        1993 | 0.7913 |    0.7645 |       20 |
| reference: contrast_max | primary                       | 3992 |        1993 | 0.8757 |    0.8529 |       20 |
| reference: contrast_max | omit_uncertain                | 3982 |        1993 | 0.8758 |    0.8523 |       20 |
| reference: contrast_max | omit_uncertain_and_unreviewed | 3974 |        1993 | 0.8759 |    0.8520 |       20 |

## Top 20 validation crops for hgb_all (primary cohort)

|   image_id | original_label   |   hgb_all |
|-----------:|:-----------------|----------:|
|       9636 | Vegetation       |    1.0000 |
|       9817 | Vegetation       |    1.0000 |
|       9902 | Vegetation       |    1.0000 |
|       8628 | Vegetation       |    1.0000 |
|       3893 | Cell-Multi       |    1.0000 |
|       9465 | Vegetation       |    1.0000 |
|       9729 | Vegetation       |    1.0000 |
|       6593 | Cell             |    1.0000 |
|       3618 | Cell-Multi       |    1.0000 |
|       5717 | Cell             |    1.0000 |
|       3749 | Cell-Multi       |    1.0000 |
|       9622 | Vegetation       |    1.0000 |
|       4632 | Cell-Multi       |    1.0000 |
|       6332 | Cell             |    1.0000 |
|       9223 | Vegetation       |    1.0000 |
|       3333 | Shadowing        |    1.0000 |
|       5911 | Cell             |    1.0000 |
|       5913 | Cell             |    1.0000 |
|       4503 | Cell-Multi       |    1.0000 |
|       5536 | Cell             |    1.0000 |
