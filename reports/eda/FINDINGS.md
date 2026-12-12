# EDA findings and preprocessing decisions

Based only on the training split of split v1 (11,983 crops, SHA-256 `9b4743b6…`). Validation and test were not loaded.
`eda_report.md` has since been regenerated on the frozen split (`84d60a2b…`). On that split, overall CV AP is the same (0.922 with all features, 0.915 without absolute brightness). Per-class AUCs for the small classes moved by up to 0.03: Hot-Spot 0.83 → 0.80, Offline-Module 0.74 → 0.72, Shadowing 0.76 → 0.76. None of the decisions below change.
The generated numbers and figures behind each point are in [eda_report.md](eda_report.md).
Regenerate both with the commands at the end.

## What the data looks like

| Finding | Evidence | Decision |
|---|---|---|
| Every crop is 24 x 40 px, 8-bit grayscale, portrait. | Audit and cache: no other geometry. | The input contract is fixed at (40, 24). Crops of any other size are rejected, not resized, because resampling can erase a one-pixel hot spot. A 40 x 24 crop is rotated back to portrait. |
| Grey levels are **relative to each drone frame**, not temperatures. Normal panels' medians range from 0.04 to 0.98. | `brightness_vs_contrast.png`, left panel. | Most features are measured relative to the panel's own median. CNN input options include per-image `robust` normalisation (median removed, divided by the p95-p5 spread). |
| Normal crops have a tail of **darker frames**, so absolute brightness alone reaches AP 0.88. | CV table: `only absolute`. | This is a possible artefact of how the frames were captured. Absolute features are kept in their own group (`FEATURE_GROUPS["absolute"]`). Train with and without them, and compare on validation before relying on them. |
| Each crop has a **cooler 1-2 px frame** around the module. | `mean_images.png`. | Contrast, local and profile features use the interior (2 px trimmed). One whole-crop blob is kept, because some hot spots sit inside the border. |
| Classes are imbalanced inside the anomaly half: Diode-Multi 105, Soiling 122, Hot-Spot 148, against 6,000 normal. | `class_counts.png`. | Use stratified splits (already done). Report recall per class. Treat per-class AUC differences under about 0.02 on rare classes as noise. |
| Hot pixels fall roughly evenly **left and right**, but Cell and Vegetation faults cluster at the **bottom edge**. | `hotspot_location.png`, hottest-pixel location table. | CNN augmentation: a horizontal flip is acceptable. Do not flip vertically. |
| About 1.7% of normal and 3.3% of Shadowing crops are almost flat (pixel std < 0.02). | Near-flat crops table. | Keep them. They are valid images, and the normalisation handles zero spread without errors. |
| Diode and Hot-Spot-Multi appear as **vertical bands**; Cell and Vegetation as **bottom-edge patches**. | `mean_images.png`, bottom row. | Column-band and edge-band features added. |

## Feature engineering result (5-fold CV inside the training split, logistic regression)

| Feature set | AP | ROC-AUC |
|---|---|---|
| Plan baseline only (`contrast_p95`) | 0.76 | 0.74 |
| Version 1, plan families (42 features) | 0.909 | 0.894 |
| **Version 2, all groups (52 features)** | **0.922** | **0.908** |
| Version 2 without absolute brightness (47) | 0.916 | 0.900 |

- The most useful families are contrast, profile, local and edge. Removing any one of them costs the most AP.
- The blob features are largely redundant with the rest in a linear model, but they help Hot-Spot. Keep them for tree models.
- The hardest classes are **Offline-Module (AUC 0.74)** and **Shadowing (0.76)**, then Hot-Spot (0.83). Offline modules are uniformly warm, so they have little contrast inside the panel. Shadowing is a cool, low-contrast patch. Hand-crafted features are close to their limit here, and these are where the CNN should be judged.

## Preprocessing pipeline (shared by training, evaluation, batch scoring and the app)

1. `src/preprocess.load_image`: decode with Pillow, convert to L, check the size, scale to 0-1. Unreadable or wrong-sized files raise `InputError` with a message for the reviewer.
2. `src/preprocess.normalize`: `raw`, `minmax` or `robust`, applied per image, with no fitting.
3. `data/processed/images.npz`: a cache of all retained images, decoded once, in `splits.csv` order.
4. `data/processed/pixel_stats.json`: dataset mean and std for CNN standardisation, **fitted on training images only**.
5. `src/features.extract`: 52 features in 8 groups. Nothing is fitted. Scaling happens inside the trained scikit-learn Pipeline, on training rows only.

## Reproduce

```powershell
$py = ".\.venv\Scripts\python.exe"
& $py -m src.preprocess      # images.npz + pixel_stats.json
& $py -m src.features        # features.csv
& $py scripts/eda.py         # reports/eda/*.png + eda_report.md
& $py -m pytest -q
```

## Limits

- The metadata has no site, flight or camera IDs, so these results describe the benchmark, not a new solar farm.
- Near-duplicate grouping is still limited to exact pixel matches. A perceptual hash grouped up to 348 unrelated crops at this resolution.
