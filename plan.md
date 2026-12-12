# Solar-panel thermal inspection

**Build goal:** Give a solar inspection reviewer a batch of thermal images, each showing one photovoltaic (PV) module. Return a ranked list of images to review, show the original image for each result, and export the findings to CSV.

**Start with one question:** If a technician has time to review 20 images, how many genuine anomalies can the system put in those first 20? The first release needs a reliable normal/anomalous score. Predicting which of the 11 anomaly types is present is a second milestone.

**Planning assumption:** One student, Python on Windows, VS Code, and roughly 8–10 hours per week for six weeks. A CPU laptop is enough to start. A GPU is optional for training comparisons. The first release uses public images and runs locally.

## Start here

On your first day, finish steps 1 and 2 below. On your first working demo, finish step 4. By then you should be able to hand someone a CSV of panel images sorted by inspection priority. A dashboard and a second model can wait until you can demonstrate that ranking.

| Step | Action | Deliverable |
|---|---|---|
| 1 | Get the images and create a Python environment. | Original ZIP, source URL and archive hash. |
| 2 | Decode the images, count labels, and inspect a sample from each class. | Manifest, example images and exclusion log. |
| 3 | Group duplicates and assign each group to one split. | A reproducible training, validation and test split. |
| 4 | Extract image features and fit the baseline. | A ranked CSV and validation results. |
| 5 | Train a small CNN on the same split. | A fair comparison of two models. |
| 6 | Select the model and threshold on validation data, then test that frozen choice. | A model bundle, error gallery and test report. |
| 7 | Connect the same inference code to a local reviewer app. | A batch upload, ranked previews and CSV export. |
| 8 | Reproduce the demo in a clean environment. | Setup instructions, model card and a short demonstration. |

Keep the test IDs in the saved split. Both models train on the same training images, and the validation images determine which model and threshold to use. Load the held-out test images only after those decisions are frozen.

```mermaid
flowchart TD
    A["Audited panel images"] --> B["Frozen groups and splits"]
    B --> T["Training images"]
    B --> V["Validation images"]
    B --> H["Held-out test images"]
    T --> L["OpenCV features and logistic regression"]
    T --> C["Grayscale CNN"]
    L --> S["Select model and threshold"]
    C --> S
    V --> S
    S --> F["Frozen model bundle"]
    F --> E["Final evaluation"]
    H --> E
    F --> I["Shared inference code"]
    I --> U["Reviewer app"]
    I --> R["Batch CSV"]
```

Keep the one-page workflow beside this guide as you implement each stage. [Download the workflow PDF](https://chatgpt.com/library?file_id=libfile_fe2819e84a0c8191bd89088bcdc24ac8&account_id=personal)

## 1. Get the data

Use **Raptor Maps InfraredSolarModules**. The archive contains cropped, low-resolution thermal JPEGs and a file called `module_metadata.json`. Each record maps an image ID to an `image_filepath` and an `anomaly_class`. The publisher describes 24 × 40 pixel images and 12 labels. Examples include `No-Anomaly`, `Cell`, `Hot-Spot`, `Diode`, `Shadowing`, and `Soiling`. Preserve the original label spelling, even for the binary task. [Dataset and label definitions](https://github.com/RaptorMaps/InfraredSolarModules) · [Original research paper](https://ai4earthscience.github.io/iclr-2020-workshop/papers/ai4earth22.pdf)

**One detail worth checking yourself:** The published overview says 20,000 images. Its 12 class counts sum to 20,006. Count the records in your copy and report how many images you can decode, how many you exclude, and why. The JSON schema lists image paths and classes. Site IDs, calibrated temperatures, and pixel-level defect outlines would need another source. [Publisher’s README](https://github.com/RaptorMaps/InfraredSolarModules/blob/master/README.md)

### Day 1 on Windows

Install Python 3.11 and VS Code with its Python extension. Git is useful for saving code and experiment history. Open PowerShell in the parent directory where you want to create the project.

```powershell
New-Item -ItemType Directory -Force solar-thermal-inspection | Out-Null
Set-Location solar-thermal-inspection
py -3.11 -m venv .venv
$py = ".\.venv\Scripts\python.exe"
& $py -m pip install --upgrade pip
& $py -m pip install pillow numpy pandas opencv-python scikit-learn matplotlib

New-Item -ItemType Directory -Force -Path data/raw,data/processed,scripts,artifacts,reports | Out-Null
$archive = "2020-02-14_InfraredSolarModules.zip"
$source = "https://raw.githubusercontent.com/RaptorMaps/InfraredSolarModules/master/$archive"
Invoke-WebRequest -Uri $source -OutFile "data/raw/$archive"
Get-FileHash "data/raw/$archive" -Algorithm SHA256 |
    Format-List | Out-File data/raw/archive-sha256.txt
Expand-Archive -LiteralPath "data/raw/$archive" -DestinationPath data/raw/raptormaps -Force
```

If downloading manually, open the [official ZIP file](https://github.com/RaptorMaps/InfraredSolarModules/blob/master/2020-02-14_InfraredSolarModules.zip), select **Download raw file**, save it under `data/raw/`, and run the hash and extraction commands. Keep the archive untouched and record its source and hash. Keep large data and local environments out of Git. Retain the publisher’s attribution and license when redistributing covered material. [Repository license](https://github.com/RaptorMaps/InfraredSolarModules/blob/master/LICENSE)

### Run your first data audit

Save this starter as `scripts/audit_data.py`. Run it from the project root. It finds the metadata even if the ZIP adds a parent directory, decodes each image, counts labels, and fingerprints grayscale pixels to identify exact duplicates. Invalid and missing images are recorded separately.

```python
import hashlib
import json
from pathlib import Path

import pandas as pd
from PIL import Image

raw = Path("data/raw/raptormaps")
output = Path("data/processed")
output.mkdir(parents=True, exist_ok=True)
metadata_files = [
    path for path in raw.rglob("module_metadata.json")
    if "__MACOSX" not in path.parts
]
if len(metadata_files) != 1:
    raise RuntimeError(f"Expected one metadata file. Found {metadata_files}")
metadata_path = metadata_files[0]
records = json.loads(metadata_path.read_text(encoding="utf-8-sig"))
rows, errors = [], []

for image_id, record in records.items():
    try:
        path = metadata_path.parent / record["image_filepath"]
        label = record["anomaly_class"]
        if not isinstance(label, str) or not label.strip():
            raise ValueError("Empty or invalid class label")
        with Image.open(path) as image:
            gray = image.convert("L")
            width, height = gray.size
            size_tag = f"{width}x{height}|".encode()
            digest = hashlib.sha256(size_tag + gray.tobytes()).hexdigest()
            mode = image.mode
        rows.append({
            "image_id": str(image_id), "path": path.as_posix(),
            "original_label": label, "is_anomaly": int(label != "No-Anomaly"),
            "width": width, "height": height, "mode": mode, "pixel_sha256": digest,
        })
    except (OSError, KeyError, TypeError, ValueError) as error:
        errors.append({"image_id": str(image_id), "error": str(error)})

pd.DataFrame(errors, columns=["image_id", "error"]).to_csv(output / "audit_errors.csv", index=False)
if not rows:
    raise RuntimeError("No images decoded. Check extraction and audit_errors.csv.")
manifest = pd.DataFrame(rows)
manifest.to_csv(output / "manifest.csv", index=False)
print(f"Metadata records: {len(records)}, decoded: {len(rows)}, errors: {len(errors)}")
print(manifest["original_label"].value_counts().to_string())
print(manifest.groupby(["width", "height", "mode"]).size().to_string())
print("Repeated pixel fingerprints beyond first occurrence:", manifest["pixel_sha256"].duplicated().sum())
```

```powershell
& .\.venv\Scripts\python.exe scripts/audit_data.py
```

**Day-one deliverable:** Open `manifest.csv`. Pick an example from every class and view it enlarged with nearest-neighbor interpolation so the original pixels stay visible. Compare at least one `Cell`, `Diode`, and `No-Anomaly` image. Write down what pattern you can actually see and where labels look ambiguous.

To make that review repeatable, save the following as `scripts/preview_classes.py` and run it from the project root with `& $py scripts/preview_classes.py`. It creates an image grid at `reports/class_examples.png` from the files you actually downloaded.

```python
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from PIL import Image

manifest = pd.read_csv("data/processed/manifest.csv")
examples = manifest.groupby("original_label", group_keys=False).sample(n=1, random_state=42)
examples = examples.sort_values("original_label")
columns = 4
rows = (len(examples) + columns - 1) // columns
fig, axes = plt.subplots(rows, columns, figsize=(10, 2.4 * rows), squeeze=False)
for axis in axes.flat:
    axis.axis("off")
for axis, record in zip(axes.flat, examples.itertuples(index=False)):
    with Image.open(record.path) as image:
        axis.imshow(image.convert("L"), cmap="gray", vmin=0, vmax=255, interpolation="nearest")
    axis.set_title(record.original_label)
Path("reports").mkdir(exist_ok=True)
fig.tight_layout()
fig.savefig("reports/class_examples.png", dpi=150)
plt.close(fig)
```

## 2. Build in this order

| Week | Work | Deliverable and completion check |
|---|---|---|
| **1 · Understand the images** | Download, audit, inspect sample grids, review class counts, group duplicates, freeze splits. | Manifest, image grid, exclusion log, and split CSV. Every retained image has one label and one split. |
| **2 · Build the simplest useful system** | Extract visual features, train a logistic regression, and generate a ranked CSV. | One command ranks a folder of module crops. Inspect the top 20 against a random-ranking reference on validation data. |
| **3 · Test whether deep learning helps** | Train a small grayscale CNN on the same split. Compare it with the classical baseline. | Both models have validation results and error galleries. Choose the one that serves the inspection task best. |
| **4 · Evaluate the inspection workflow** | Choose a review threshold on validation data, study false alarms and misses, then evaluate frozen choices once on the held-out test set. | A results table, error examples, the final threshold, and a model card explaining where the evidence applies. |
| **5 · Build the reviewer demo** | Wrap the winning pipeline in a local Streamlit app. Support multi-image upload, ranking, original image display, and CSV export. | The same files produce the same scores in the app and in the batch command. |
| **6 · Package and demonstrate** | Reproduce the workflow from a clean environment, record runtime, and prepare a short demo. Attempt multiclass prediction only if the binary workflow is complete. | README, dependency versions, saved model, reproducible results, and a short screen recording. |

## 3. Implementation strategy

### A. Freeze a trustworthy dataset split

1. Compare the observed labels with the publisher’s vocabulary. Inspect unexpected labels before using the derived binary target. Audit file modes, dimensions, missing paths, corrupt files, and duplicate fingerprints. Quarantine identical images with conflicting labels for manual review.
2. Keep one copy of each exact duplicate with matching labels. Inspect near-duplicate candidates, for example similar images found by a perceptual hash. Tiny thermal crops can look alike, so verify candidates visually before grouping them.
3. Give each verified group a `group_id`. Create five folds using `StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)`, stratified by the original 12-class label. Assign three folds to training, one to validation, and one to testing, about 60/20/20. Keeping the 12 labels represented lets you find binary failures on rare anomaly types.
4. Save `splits.csv` with image ID, group ID, original label, binary label, and split. Check that the partitions share zero group IDs or pixel hashes. Print per-class counts by split. Fit all normalization and feature scaling on training data only.
5. Describe the limitation honestly. The released metadata does not identify the farm or flight. Grouping similar images reduces leakage, but performance on a new farm needs an independent site test. If you later obtain camera, site, or flight IDs, split on those groups first.

### B. Make a classical image-processing baseline

Use Pillow or OpenCV to decode grayscale values and keep the measured native geometry. Start with relative image intensities on a 0–1 scale. Skip filters until there is a measured reason to add one.

| Feature | Implementation idea | What it tests |
|---|---|---|
| Local contrast | Subtract the median intensity from the 95th percentile. | Does part of the panel stand out from its surroundings? |
| Bright-region shape | Threshold pixels above the image median plus a tunable intensity margin. Measure the area and bounding rectangle of the largest connected component. Use zero when there is no component. | Is the unusual region compact, elongated, or spread out? |
| Row and column patterns | Compute mean intensity for each row and column, then summarize the largest change between neighboring rows or columns. | Is there a broad band that a single-hot-pixel feature would miss? |
| Overall intensity spread | Record mean, standard deviation, and a few intensity percentiles. | Do whole-image patterns add information beyond local features? |

Fit a scikit-learn `Pipeline` with `StandardScaler` and `LogisticRegression`. Save the fitted pipeline and feature ordering. Score validation images and sort them by anomaly score. Compare with random ranking and with ranking by local contrast alone. At this point you already have a working inspection tool, even if the CNN adds little.

### C. Train a compact CNN

Install CPU PyTorch first if needed. Use the official installation selector for a compatible NVIDIA build if you move training to a GPU. [PyTorch installation selector](https://pytorch.org/get-started/locally/)

```powershell
& .\.venv\Scripts\python.exe -m pip install torch --index-url https://download.pytorch.org/whl/cpu
```

- **Input and model.** Use one grayscale channel. A practical starting architecture is two convolution blocks with 16 and 32 channels, 3 × 3 kernels, ReLU, and pooling, followed by adaptive average pooling and one output logit. Preserve the native aspect ratio.
- **First experiment.** Use binary cross-entropy with logits, Adam at 0.001, batch size 64, and up to 20 epochs. These are starting values. Save the best checkpoint by validation average precision. First try fitting a tiny clean training subset as a wiring check.
- **One change per experiment.** Compare the base CNN with just one change, such as a horizontal flip if it preserves the observed pattern. Large crops or heavy blur can erase a tiny anomaly. Record the seed, manifest version, settings, and validation metrics for each run.
- **Selection rule.** Compare all candidates on the same saved validation set and review budget. Prefer the simpler model when extra complexity gives no meaningful benefit across metrics and error examples. Keep the test partition sealed until model and threshold selection are complete.
- **Optional 12-class extension.** Replace the single output with 12 logits and use cross-entropy. Compare ordinary loss with class weights derived from training counts. Report macro-F1 and recall for every class. Keep the binary ranking available if subtype predictions are unreliable.

### D. Measure what the reviewer gets

For a **ranked queue**, a reviewer can always open the top 20 files. For a **flagging rule**, choose a score threshold on validation data. For example, aim for at least 90% anomaly recall and select the threshold with the highest precision among those that qualify. This is a proposed target. Publish the measured recall and false-alert count even if the tradeoff is poor.

| Metric | Why report it |
|---|---|
| **Precision@20** | If 15 of the first 20 unique test images are anomalous, precision@20 is 75%. Report the numerator, denominator, and anomaly fraction in that test pool. |
| **Average precision** | Summarizes how well the system ranks anomalies across the full list. It is less dependent on a single top-20 batch. |
| **Recall and false positives per 100 normal images** | At the chosen threshold, how many anomalies are found, and how often is a normal example unnecessarily flagged? Include the confusion matrix. |
| **Recall by original anomaly type** | A binary model could find broad heated bands yet miss small hot spots. Show both the recall and sample count for each type. |
| **Runtime on your device** | Record CPU model, batch size, and time to process 100 images, including decoding. This makes deployment claims reproducible. |

**Field interpretation:** About half the published benchmark is labeled normal. The authors explain that the class proportions differ from real inspection populations. A hypothetical model with 90% recall and 5% false positives on normal images would generate about 18 true alerts and 49 false alarms per 1,000 panels at 2% anomaly prevalence. Label this as a scenario. Estimate actual site performance only after testing on representative inspections. [Dataset paper, class proportions](https://ai4earthscience.github.io/iclr-2020-workshop/papers/ai4earth22.pdf)

Create an error gallery with false alarms and high-confidence misses. For each, show the original pixels, true label, score, and a short observation. Inspect whether borders, crop orientation, or contrast are influencing predictions. Display intensity overlays as visual aids. The available labels support evaluation of image-level decisions; validating exact defect boundaries or temperatures in °C requires additional ground truth.

### E. Turn the model into a usable demo

1. Build **one inference function** shared by the folder command and app. Load the frozen preprocessing, feature pipeline or CNN, label mapping, and threshold together. For a CNN, use evaluation mode and disabled gradients. Return the file name, anomaly score, review flag, and model version.
2. Add a Streamlit screen with multi-file upload for supported module crops, a sortable review queue, original-image preview, and CSV export. Check image decoding and expected input geometry. Show a clear per-file error for corrupt uploads. Explain the expected input beside the upload control so a user can supply compatible crops.
3. For display, enlarge the crop using nearest-neighbor interpolation. If you show a bright-region overlay, let the reviewer toggle back to the unmodified input. A model score indicates review priority. Physical severity, energy loss, and repair decisions require evidence beyond these images.
4. Test five cases end to end: one normal example, one clear anomaly, a mixed batch, a corrupt file, and a full-scene image with incompatible geometry. Check repeated inference and agreement between CLI and app.

```powershell
# Run in week 5 after implementing app.py
& .\.venv\Scripts\python.exe -m pip install streamlit
& .\.venv\Scripts\python.exe -m streamlit run app.py
```

## 4. Organize the repository

Create the folders as you reach each step. This is the target layout for the finished project. The raw dataset stays local. Include small reports, source and the frozen split or a reproducible split recipe with the project you share.

```text
solar-thermal-inspection/
  README.md
  plan.md
  requirements.txt
  .gitignore
  app.py
  scripts/
    audit_data.py
    preview_classes.py
    make_splits.py
  src/
    __init__.py
    preprocess.py
    features.py
    train_baseline.py
    train_cnn.py
    evaluate.py
    predict.py
  data/
    raw/                 # Source ZIP, checksum and extracted images
    processed/           # manifest.csv, audit_errors.csv, splits.csv
  artifacts/
    baseline/            # Fitted feature pipeline and metadata
    cnn/                 # Model weights and metadata
    release/             # Selected model plus inference settings
  reports/               # Figures, metrics, errors and model card
  tests/
    test_split_integrity.py
    test_inference.py
```

| Path | Responsibility |
|---|---|
| `data/raw/` | Original archive, hash, and extracted source files. |
| `data/processed/` | Audit output, manifest, fixed splits, and exclusion decisions. |
| `scripts/audit_data.py`, `scripts/make_splits.py` | Validate files and reproduce the exact experiment partitions. |
| `src/features.py`, `src/train_baseline.py`, `src/train_cnn.py` | Image features and training entry points. |
| `src/evaluate.py`, `src/predict.py` | Evaluation and shared single-image or folder inference. |
| `artifacts/`, `reports/` | Model and preprocessing bundle, threshold, metrics, error gallery, and model card. |
| `app.py`, `README.md`, `requirements.txt` | Reviewer interface, setup instructions, and versions from the working environment. |

Use one milestone per commit: data audit and split, ranked baseline, CNN comparison, frozen evaluation, then reviewer UI. Each training run should record the data hash, split version, code revision, seed, and settings. Implement the folder-to-CSV path before building the interface so you can demonstrate progress in week 2.

## 5. Define how the pieces connect

| Component | Input | Output and behavior |
|---|---|---|
| Split builder | Manifest and reviewed duplicate groups | Write one split for each retained image. Stop on overlaps or unidentified labels and list the affected IDs. |
| Shared preprocessing | One decoded module crop | Produce a grayscale array in the expected shape, orientation, and numerical range. Record these choices once and use them in training and inference. |
| Model training | Training rows and configuration | Persist the candidate weights or fitted pipeline with preprocessing metadata. Read validation rows for selection and early stopping. |
| Model selection | Candidate scores on the same validation IDs | Save the winning model, version, preprocessing settings, positive-label mapping, and threshold together in `artifacts/release/`. |
| Batch scoring | Folder of compatible crops and a model bundle | Return one row per input. Sort valid rows by full-precision score descending, break ties by a stable image ID, and record unreadable inputs separately in the same export. |
| Reviewer app | Uploaded crops and the same release bundle | Preview originals, show ranked scores, and export the same results as the batch command. Display review flags separately from ranking. |

**Example export.** The values below are illustrative. A score is a ranking signal. Calling it a calibrated probability would require a calibration study.

```csv
image_id,file_name,anomaly_score,review_flag,model_version,status
001,panel_001.jpg,0.87,true,v1,ok
002,panel_002.jpg,0.15,false,v1,ok
003,panel_003.jpg,,,v1,decode_error
```

**First implementation of the scoring function.** Decode the file, check the input contract, apply the saved preprocessing, and compute the score for the anomaly class. Look up its column using the fitted classifier's class labels or apply sigmoid to the CNN logit. Use the saved threshold for the flag. Load the bundle once per batch. A corrupt image should produce one error row while the remaining images continue through the system.

### Commands to implement at each milestone

The day-one setup, audit, and preview examples above can run immediately after you save the snippets. The commands below specify the interface to build for the remaining scripts. Run them from the project root once their respective modules exist. `demo_crops` is a local folder you populate with sample thermal panel images. For demonstrations during development, use validation images.

```powershell
$py = ".\.venv\Scripts\python.exe"
# Week 1: create fixed partitions.
& $py scripts/make_splits.py --manifest data/processed/manifest.csv --out data/processed/splits.csv --seed 42
# Week 2: train and rank a sample folder with the baseline.
& $py -m src.train_baseline --splits data/processed/splits.csv --out artifacts/baseline
& $py -m src.predict --bundle artifacts/baseline --input demo_crops --out reports/baseline_queue.csv
# Week 3: train the second candidate on the same split.
& $py -m src.train_cnn --splits data/processed/splits.csv --out artifacts/cnn
# Week 4: select on validation, then evaluate the locked release on test.
& $py -m src.evaluate --split validation --candidates artifacts/baseline artifacts/cnn --freeze-to artifacts/release
& $py -m src.evaluate --split test --bundle artifacts/release --out reports/test_metrics.json
# Week 5: score a new batch or launch the reviewer.
& $py -m src.predict --bundle artifacts/release --input demo_crops --out reports/review_queue.csv
& $py -m streamlit run app.py
```

Use `data/processed/splits.csv` and `data/processed/manifest.csv` as the default paths for evaluation. Join on image ID. Before the review threshold is selected, development bundles can export scores with blank review flags. The released bundle must store its threshold. Include an explicit bundle version in every export so that results remain traceable after a model update.

## 6. Test, release and maintain the demo

| Check | Practical test | Pass condition |
|---|---|---|
| Split integrity | Compare hashes and group IDs across all three partitions. | Zero overlaps. Retained counts reconcile with exclusions. |
| Positive class and ranking | Supply known scores around the threshold, including two equal scores. | Scores rank in descending order, ties are stable, and a score exactly at the threshold is flagged. |
| Input handling | Mix normal, anomalous, corrupt, and wrong-sized files in one batch. | Valid files receive scores. Every other file receives a reason, and the batch completes. |
| Serving consistency | Submit the same files to the CLI and reviewer app using the same bundle. | IDs, ranks, and flags match. Raw scores agree within a documented numeric tolerance. |
| Reproducibility | Recreate the environment, load the recorded release, and repeat a saved example. | The instructions work and the example produces the expected review order. |

**Local release.** Save dependency versions from the clean demo environment. Document the CPU or GPU PyTorch installation choice separately so another Windows user can recreate it. Include how to fetch the data, where to obtain the exact model bundle, how to run the demo, and one example export. A local Streamlit release meets the first project goal. Add a hosted endpoint only when a reviewer actually needs remote access.

**Troubleshooting during development**

- **No images decoded.** Open the first error row and find the named file under the extracted archive. Resolve paths relative to the directory containing the metadata. Check for a nested ZIP or an incomplete download.
- **The CNN fails to learn on a tiny subset.** Inspect the label mapping, image orientation and input range. Verify that training passes raw logits to the loss and that the optimizer updates model parameters before scaling up the experiment.
- **Validation looks excellent but new batches look poor.** Inspect near duplicates, camera and preprocessing differences, and the proportion of anomalies in the new batch. Evaluate a separately labeled batch before changing the threshold.
- **Too many alerts for the technician's time.** Use a review budget for ranking, then compare threshold choices on validation data. Report how many additional misses accompany any reduction in false alarms.

**After release.** Record batch size, decode failures, processing time and the score distribution. If a reviewer supplies corrected labels, version them as new data and reserve a fresh evaluation set before retraining. Compare releases on the same representative cases and keep the previous bundle available for rollback.

## 7. Finish line and next research step

- [ ] A clean checkout can reproduce the split and launch inference using the README.
- [ ] The binary baseline and CNN were compared on identical partitions. The selected model, threshold, false alerts, and misses are documented.
- [ ] The demo ranks a batch, displays its original images, and exports the same scores as the folder command.
- [ ] The project report distinguishes benchmark results, field assumptions, and limitations of image-level labels.
- [ ] A two-minute walkthrough demonstrates one correct flag, one real failure, and the tradeoff the reviewer faces.

**Best next experiment after the demo:** Obtain an independently labeled batch of thermal module crops from a different inspection and evaluate the frozen model before retraining. If the next goal is to start with whole drone videos, study PV-Hawk for module extraction and mapping. That tackles the separate problem of finding each panel before inspecting it. [PV-Hawk on GitHub](https://github.com/LukasBommes/PV-Hawk)
