# Scorer verification

Splits: `data/processed/splits.csv` · tolerance 1e-05 · mixed folder `data/demo_crops`

| bundle | model_version | val rows | matched | max abs diff | val pass | folder rows/files | ok | errors | ranked | flags blank | folder pass |
|---|---|---|---|---|---|---|---|---|---|---|---|
| artifacts/cnn | `cnn-conv16-conv32-gap-linear-20261211-split84d60a2b-wdb96e2d1ebcb` | 3994 | 3994 | 5.00e-07 | True | 47/47 | 42 | 5 | True | True | True |
| artifacts/cnn_e60 | `cnn-conv16-conv32-gap-linear-20261211-split84d60a2b-wbc308dc1fce4` | 3994 | 3994 | 5.00e-07 | True | 47/47 | 42 | 5 | True | True | True |
| artifacts/baseline | `baseline-hgb_all-20261211-split84d60a2b-waa4b3ad80d6a` | 3994 | 3994 | 5.00e-07 | True | 47/47 | 42 | 5 | True | True | True |

Distinct model versions across bundles: True
