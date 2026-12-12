# Reviewer app vs CLI

Folder `data/demo_crops_v3` (validation crops plus invalid files): 47 files, 42 scored, 5 errors, 22 above the review threshold.
Release `release-r1-baseline_v3-baseline-hgb_all-20261211-split1f884f69-w68ce3de7a947`, threshold `0.15863836880606363`.

| Check | Result |
|---|---|
| download bytes equal cli csv | pass |
| rendered file order | pass |
| rendered ranks | pass |
| rendered scores exact | pass |
| rendered flags | pass |
| rendered top 20 | pass |
| rendered errors | pass |
| error rows blank score and flag | pass |
| model version shown | pass |

The app scores uploads as in-memory bytes; the CLI reads file paths. Both go through `src.predict.load_bundle` and `score_sources`, and the download uses the CLI's serializer (`csv_text`). The rendered table was read from `app.py` run headless with Streamlit's AppTest on the demo-folder input, which uses the same (name, bytes) path as uploads.
