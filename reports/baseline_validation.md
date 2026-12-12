# Baseline - validation results

Validation: 3994 crops, anomaly fraction 0.499. Test split not used.
Hyperparameters were chosen by 5-fold grouped CV on the training split; candidates are compared here on validation.

P@20 ranks by score descending, ties broken by image ID. Because validation is about 50% anomalous, even random ranking gets about 10/20, so P@20 saturates here.
The **2% scenario** keeps every normal validation crop and resamples 41 anomalies per pool (500 draws). It is a what-if for field-like prevalence, not a measured field result.

| model                   |   val AP |   val ROC-AUC | P@20   | 2% scenario P@20 (p05-p95)   |   train CV AP |
|:------------------------|---------:|--------------:|:-------|:-----------------------------|--------------:|
| logreg_all              |    0.923 |         0.908 | 20/20  | 0.76 (0.65-0.85)             |         0.922 |
| logreg_no_absolute      |    0.916 |         0.898 | 20/20  | 0.75 (0.60-0.85)             |         0.916 |
| hgb_all (selected)      |    0.963 |         0.955 | 20/20  | 0.89 (0.75-1.00)             |         0.960 |
| hgb_no_absolute         |    0.953 |         0.942 | 20/20  | 0.90 (0.75-1.00)             |         0.952 |
| reference: random       |    0.506 |         0.508 | 9/20   | 0.02 (0.00-0.10)             |       nan     |
| reference: contrast_p95 |    0.790 |         0.766 | 20/20  | 0.46 (0.30-0.60)             |       nan     |
| reference: contrast_max |    0.874 |         0.853 | 19/20  | 0.69 (0.60-0.80)             |       nan     |

## ROC-AUC per anomaly label vs No-Anomaly (validation)

|                |   n (val) |   logreg_all |   logreg_no_absolute |   hgb_all |   hgb_no_absolute |   reference: contrast_p95 |   reference: contrast_max |
|:---------------|----------:|-------------:|---------------------:|----------:|------------------:|--------------------------:|--------------------------:|
| Cell           |   375.000 |        0.939 |                0.933 |     0.968 |             0.953 |                     0.679 |                     0.892 |
| Cell-Multi     |   257.000 |        0.966 |                0.967 |     0.978 |             0.976 |                     0.856 |                     0.951 |
| Cracking       |   188.000 |        0.984 |                0.980 |     0.990 |             0.983 |                     0.951 |                     0.975 |
| Diode          |   299.000 |        0.949 |                0.941 |     0.979 |             0.976 |                     0.922 |                     0.914 |
| Diode-Multi    |    35.000 |        0.911 |                0.895 |     0.932 |             0.922 |                     0.765 |                     0.786 |
| Hot-Spot       |    50.000 |        0.815 |                0.786 |     0.918 |             0.882 |                     0.683 |                     0.740 |
| Hot-Spot-Multi |    49.000 |        0.954 |                0.949 |     0.965 |             0.957 |                     0.824 |                     0.845 |
| Offline-Module |   164.000 |        0.729 |                0.691 |     0.877 |             0.840 |                     0.627 |                     0.631 |
| Shadowing      |   209.000 |        0.765 |                0.742 |     0.905 |             0.879 |                     0.663 |                     0.689 |
| Soiling        |    41.000 |        0.961 |                0.964 |     0.985 |             0.984 |                     0.775 |                     0.929 |
| Vegetation     |   327.000 |        0.926 |                0.920 |     0.955 |             0.945 |                     0.682 |                     0.836 |

## Top 20 validation crops for hgb_all

|   image_id | original_label   |   hgb_all |
|-----------:|:-----------------|----------:|
|       8628 | Vegetation       |    1.0000 |
|       9622 | Vegetation       |    1.0000 |
|       6593 | Cell             |    1.0000 |
|       5717 | Cell             |    1.0000 |
|       6332 | Cell             |    1.0000 |
|       3893 | Cell-Multi       |    1.0000 |
|       5838 | Cell             |    1.0000 |
|       3749 | Cell-Multi       |    1.0000 |
|       4206 | Cell-Multi       |    1.0000 |
|       9682 | Vegetation       |    1.0000 |
|       6026 | Cell             |    1.0000 |
|       9636 | Vegetation       |    1.0000 |
|       9817 | Vegetation       |    1.0000 |
|       5557 | Cell             |    1.0000 |
|       1668 | Diode            |    1.0000 |
|       9409 | Vegetation       |    1.0000 |
|       3618 | Cell-Multi       |    1.0000 |
|       9223 | Vegetation       |    1.0000 |
|       4282 | Cell-Multi       |    1.0000 |
|       9902 | Vegetation       |    1.0000 |
