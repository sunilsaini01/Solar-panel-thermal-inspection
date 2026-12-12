# Validation comparison on the revised split

Split: `data/processed/split_v3/splits.csv` (SHA-256 `1f884f699b80c179bddc005572c9682e9afe2a5f5792d58d20eccb1cdfae44ec`). Validation rows 3992; primary 3992, omit_uncertain 3982, omit_uncertain_and_unreviewed 3974. Test data not used.

Scores come from each bundle's saved validation_scores.csv, matched by image ID. Bundles trained on split 84d60a2b saw the two label-conflict training pairs that split v3 removes; their validation images are the same.

## Bundles

| bundle                | model_version                                                     | trained_on_split   |   best_epoch |
|:----------------------|:------------------------------------------------------------------|:-------------------|-------------:|
| artifacts/baseline    | baseline-hgb_all-20261211-split84d60a2b-waa4b3ad80d6a             | 84d60a2b           |              |
| artifacts/cnn         | cnn-conv16-conv32-gap-linear-20261211-split84d60a2b-wdb96e2d1ebcb | 84d60a2b           |           20 |
| artifacts/cnn_e60     | cnn-conv16-conv32-gap-linear-20261211-split84d60a2b-wbc308dc1fce4 | 84d60a2b           |           58 |
| artifacts/baseline_v3 | baseline-hgb_all-20261211-split1f884f69-w68ce3de7a947             | 1f884f69           |              |
| artifacts/cnn_e60_v3  | cnn-conv16-conv32-gap-linear-20261211-split1f884f69-waf98023b0048 | 1f884f69           |           60 |

## Primary cohort

| bundle                |    n |   anomalies |     AP |   ROC-AUC | anomalies in top 20   |   2% scenario P@20 |
|:----------------------|-----:|------------:|-------:|----------:|:----------------------|-------------------:|
| artifacts/baseline    | 3992 |        1993 | 0.9630 |    0.9554 | 20/20                 |             0.8901 |
| artifacts/cnn         | 3992 |        1993 | 0.8947 |    0.8768 | 20/20                 |             0.6396 |
| artifacts/cnn_e60     | 3992 |        1993 | 0.9246 |    0.9052 | 20/20                 |             0.7643 |
| artifacts/baseline_v3 | 3992 |        1993 | 0.9634 |    0.9561 | 20/20                 |             0.8862 |
| artifacts/cnn_e60_v3  | 3992 |        1993 | 0.9256 |    0.9068 | 20/20                 |             0.7582 |

## Effect of omitting linked validation images (AP)

| bundle                |   omit_uncertain |   omit_uncertain_and_unreviewed |   primary |   AP change, omit_uncertain |   AP change, omit_uncertain_and_unreviewed |
|:----------------------|-----------------:|--------------------------------:|----------:|----------------------------:|-------------------------------------------:|
| artifacts/baseline    |           0.9630 |                          0.9630 |    0.9630 |                      0.0000 |                                     0.0000 |
| artifacts/baseline_v3 |           0.9634 |                          0.9634 |    0.9634 |                      0.0000 |                                     0.0000 |
| artifacts/cnn         |           0.8947 |                          0.8947 |    0.8947 |                      0.0000 |                                     0.0001 |
| artifacts/cnn_e60     |           0.9247 |                          0.9248 |    0.9246 |                      0.0001 |                                     0.0002 |
| artifacts/cnn_e60_v3  |           0.9257 |                          0.9258 |    0.9256 |                      0.0001 |                                     0.0002 |

## All cohorts

| bundle                | cohort                        |    n |   anomalies |     AP |   ROC-AUC | anomalies in top 20   |   2% scenario P@20 |
|:----------------------|:------------------------------|-----:|------------:|-------:|----------:|:----------------------|-------------------:|
| artifacts/baseline    | primary                       | 3992 |        1993 | 0.9630 |    0.9554 | 20/20                 |             0.8901 |
| artifacts/baseline    | omit_uncertain                | 3982 |        1993 | 0.9630 |    0.9552 | 20/20                 |             0.8901 |
| artifacts/baseline    | omit_uncertain_and_unreviewed | 3974 |        1993 | 0.9630 |    0.9550 | 20/20                 |             0.8772 |
| artifacts/cnn         | primary                       | 3992 |        1993 | 0.8947 |    0.8768 | 20/20                 |             0.6396 |
| artifacts/cnn         | omit_uncertain                | 3982 |        1993 | 0.8947 |    0.8764 | 20/20                 |             0.6396 |
| artifacts/cnn         | omit_uncertain_and_unreviewed | 3974 |        1993 | 0.8947 |    0.8759 | 20/20                 |             0.6314 |
| artifacts/cnn_e60     | primary                       | 3992 |        1993 | 0.9246 |    0.9052 | 20/20                 |             0.7643 |
| artifacts/cnn_e60     | omit_uncertain                | 3982 |        1993 | 0.9247 |    0.9050 | 20/20                 |             0.7643 |
| artifacts/cnn_e60     | omit_uncertain_and_unreviewed | 3974 |        1993 | 0.9248 |    0.9048 | 20/20                 |             0.7623 |
| artifacts/baseline_v3 | primary                       | 3992 |        1993 | 0.9634 |    0.9561 | 20/20                 |             0.8862 |
| artifacts/baseline_v3 | omit_uncertain                | 3982 |        1993 | 0.9634 |    0.9559 | 20/20                 |             0.8862 |
| artifacts/baseline_v3 | omit_uncertain_and_unreviewed | 3974 |        1993 | 0.9634 |    0.9557 | 20/20                 |             0.8762 |
| artifacts/cnn_e60_v3  | primary                       | 3992 |        1993 | 0.9256 |    0.9068 | 20/20                 |             0.7582 |
| artifacts/cnn_e60_v3  | omit_uncertain                | 3982 |        1993 | 0.9257 |    0.9066 | 20/20                 |             0.7582 |
| artifacts/cnn_e60_v3  | omit_uncertain_and_unreviewed | 3974 |        1993 | 0.9258 |    0.9064 | 20/20                 |             0.7571 |

## ROC-AUC per anomaly label vs No-Anomaly (primary cohort)

|                |   artifacts/baseline |   artifacts/cnn |   artifacts/cnn_e60 |   artifacts/baseline_v3 |   artifacts/cnn_e60_v3 |
|:---------------|---------------------:|----------------:|--------------------:|------------------------:|-----------------------:|
| Cell           |                0.968 |           0.869 |               0.908 |                   0.968 |                  0.911 |
| Cell-Multi     |                0.978 |           0.935 |               0.962 |                   0.976 |                  0.965 |
| Cracking       |                0.990 |           0.974 |               0.984 |                   0.990 |                  0.982 |
| Diode          |                0.980 |           0.923 |               0.936 |                   0.981 |                  0.935 |
| Diode-Multi    |                0.933 |           0.918 |               0.942 |                   0.931 |                  0.934 |
| Hot-Spot       |                0.919 |           0.749 |               0.780 |                   0.922 |                  0.791 |
| Hot-Spot-Multi |                0.965 |           0.936 |               0.951 |                   0.966 |                  0.949 |
| Offline-Module |                0.878 |           0.729 |               0.699 |                   0.878 |                  0.706 |
| Shadowing      |                0.905 |           0.718 |               0.823 |                   0.908 |                  0.822 |
| Soiling        |                0.985 |           0.935 |               0.954 |                   0.985 |                  0.954 |
| Vegetation     |                0.955 |           0.918 |               0.943 |                   0.957 |                  0.945 |
