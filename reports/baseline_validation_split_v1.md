# Baseline - validation results

Validation: 3994 crops, anomaly fraction 0.499. Test split not used.
Hyperparameters were chosen by 5-fold CV on the training split; candidates are compared here on validation.

P@20 ranks by score descending, ties broken by image ID. Because validation is about 50% anomalous, even random ranking gets about 10/20, so P@20 saturates here.
The **2% scenario** keeps every normal validation crop and resamples 41 anomalies per pool (500 draws). It is a what-if for field-like prevalence, not a measured field result.

| model                   |   val AP |   val ROC-AUC | P@20   | 2% scenario P@20 (p05-p95)   |   train CV AP |
|:------------------------|---------:|--------------:|:-------|:-----------------------------|--------------:|
| logreg_all              |    0.917 |         0.900 | 20/20  | 0.71 (0.60-0.85)             |         0.923 |
| logreg_no_absolute      |    0.910 |         0.892 | 20/20  | 0.68 (0.55-0.80)             |         0.916 |
| hgb_all (selected)      |    0.959 |         0.952 | 20/20  | 0.79 (0.75-0.80)             |         0.960 |
| hgb_no_absolute         |    0.948 |         0.940 | 20/20  | 0.72 (0.60-0.80)             |         0.952 |
| reference: random       |    0.506 |         0.508 | 9/20   | 0.02 (0.00-0.10)             |       nan     |
| reference: contrast_p95 |    0.782 |         0.759 | 20/20  | 0.45 (0.30-0.60)             |       nan     |
| reference: contrast_max |    0.869 |         0.847 | 20/20  | 0.70 (0.55-0.85)             |       nan     |

## ROC-AUC per anomaly label vs No-Anomaly (validation)

|                |   n (val) |   logreg_all |   logreg_no_absolute |   hgb_all |   hgb_no_absolute |   reference: contrast_p95 |   reference: contrast_max |
|:---------------|----------:|-------------:|---------------------:|----------:|------------------:|--------------------------:|--------------------------:|
| Cell           |   375.000 |        0.937 |                0.933 |     0.960 |             0.949 |                     0.659 |                     0.887 |
| Cell-Multi     |   257.000 |        0.975 |                0.972 |     0.990 |             0.981 |                     0.846 |                     0.953 |
| Cracking       |   188.000 |        0.988 |                0.982 |     0.986 |             0.979 |                     0.960 |                     0.965 |
| Diode          |   299.000 |        0.939 |                0.933 |     0.970 |             0.966 |                     0.910 |                     0.895 |
| Diode-Multi    |    35.000 |        0.894 |                0.904 |     0.953 |             0.947 |                     0.813 |                     0.832 |
| Hot-Spot       |    50.000 |        0.762 |                0.754 |     0.878 |             0.871 |                     0.640 |                     0.713 |
| Hot-Spot-Multi |    49.000 |        0.955 |                0.930 |     0.957 |             0.943 |                     0.788 |                     0.835 |
| Offline-Module |   164.000 |        0.671 |                0.624 |     0.876 |             0.830 |                     0.604 |                     0.582 |
| Shadowing      |   209.000 |        0.761 |                0.767 |     0.906 |             0.888 |                     0.690 |                     0.712 |
| Soiling        |    41.000 |        0.994 |                0.988 |     0.992 |             0.990 |                     0.791 |                     0.961 |
| Vegetation     |   327.000 |        0.916 |                0.910 |     0.951 |             0.943 |                     0.680 |                     0.837 |

## Top 20 validation crops for hgb_all

|   image_id | original_label   |   hgb_all |
|-----------:|:-----------------|----------:|
|       5665 | Cell             |    1.0000 |
|       5439 | Cell             |    1.0000 |
|       5383 | Cell             |    1.0000 |
|       5318 | Cell             |    1.0000 |
|       5717 | Cell             |    1.0000 |
|       8291 | Soiling          |    1.0000 |
|        978 | Diode-Multi      |    1.0000 |
|       4311 | Cell-Multi       |    1.0000 |
|       3835 | Cell-Multi       |    1.0000 |
|       8717 | Vegetation       |    1.0000 |
|       5369 | Cell             |    1.0000 |
|       6118 | Cell             |    1.0000 |
|       7038 | Cracking         |    1.0000 |
|       3651 | Cell-Multi       |    1.0000 |
|       6701 | Cell             |    1.0000 |
|       8284 | Soiling          |    1.0000 |
|       9496 | Vegetation       |    1.0000 |
|       5511 | Cell             |    1.0000 |
|       5914 | Cell             |    1.0000 |
|       8796 | Vegetation       |    1.0000 |
