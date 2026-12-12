# Scorer verification

Splits: `data/processed/split_v3/splits.csv` · tolerance 1e-05 · mixed folder `data/demo_crops_v3`

| bundle | model_version | val rows | matched | max abs diff | val pass | folder rows/files | ok | errors | ranked | flags blank | folder pass |
|---|---|---|---|---|---|---|---|---|---|---|---|
| artifacts/baseline_v3 | `baseline-hgb_all-20261211-split1f884f69-w68ce3de7a947` | 3992 | 3992 | 5.00e-07 | True | 47/47 | 42 | 5 | True | True | True |
| artifacts/cnn_e60_v3 | `cnn-conv16-conv32-gap-linear-20261211-split1f884f69-waf98023b0048` | 3992 | 3992 | 5.00e-07 | True | 47/47 | 42 | 5 | True | True | True |

Distinct model versions across bundles: True
