"""Batch scorer: rank a folder of module crops with a saved model bundle and export a CSV.

    python -m src.predict --bundle artifacts/baseline --input demo_crops --out reports/baseline_queue.csv
    python -m src.predict --bundle artifacts/cnn_e60  --input demo_crops --out reports/cnn_queue.csv

One row per input file: image_id, file_name, anomaly_score, review_flag, model_version, status.

* The bundle is loaded once per batch according to bundle.json "model_type":
    baseline -> joblib estimator; src.features in the bundle's feature order; predict_proba of the
                positive class.
    cnn      -> src.train_cnn.build_model() + model.pt; the bundle's per-image normalisation, then the
                bundle's training mean/std; model.eval(), torch.inference_mode(), sigmoid(logit).
* model_version always ends in "-w<first 12 hex of the weights file SHA-256>", so distinct
  checkpoints get distinct versions even when their stored version strings are equal. Bundles that
  record weights_sha256 are checked against the file.
* Valid rows come first, ranked by full-precision score descending; ties are broken by image ID
  (numeric IDs in numeric order, then other IDs as text), then by file name.
* review_flag is blank while the bundle threshold is unset; otherwise "true" when
  score >= threshold (inclusive) and "false" below it.
* Unreadable files get status "decode_error: ..." and wrong-sized images "wrong_size: ...",
  with no score; the batch carries on. Error rows follow the ranked rows, ordered by file name.

The reviewer app imports load_bundle() and score_sources() so both paths produce identical results.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd

from .features import FEATURE_NAMES, extract
from .preprocess import HEIGHT, WIDTH, InputError, PreprocessConfig, load_image

COLUMNS = ["image_id", "file_name", "anomaly_score", "review_flag", "model_version", "status"]
MODEL_TYPES = ("baseline", "cnn")
CNN_BATCH = 512


@dataclass
class Bundle:
    model: Any
    preprocess: PreprocessConfig
    positive_label: Any
    model_version: str
    threshold: float | None = None
    features: list[str] | None = None        # baseline only
    model_type: str = "baseline"
    standardize: dict | None = None          # cnn only: {"mean": ..., "std": ...}

    @property
    def positive_column(self) -> int:
        classes = list(self.model.classes_)
        if self.positive_label not in classes:
            raise ValueError(f"Positive label {self.positive_label!r} not in model classes {classes}")
        return classes.index(self.positive_label)

    def score(self, images: list[np.ndarray]) -> np.ndarray:
        """Anomaly scores for preprocessed (40, 24) arrays, in input order."""
        if not images:
            return np.empty(0)
        if self.model_type == "baseline":
            rows = [dict(zip(FEATURE_NAMES, extract(image))) for image in images]
            matrix = pd.DataFrame([[r[name] for name in self.features] for r in rows], columns=self.features)
            return np.asarray(self.model.predict_proba(matrix)[:, self.positive_column], dtype=np.float64)
        return self._score_cnn(np.stack(images).astype(np.float32))

    def _score_cnn(self, images: np.ndarray) -> np.ndarray:
        import torch

        x = ((images - self.standardize["mean"]) / self.standardize["std"]).astype(np.float32)[:, None, :, :]
        self.model.eval()
        out = []
        with torch.inference_mode():
            for start in range(0, len(x), CNN_BATCH):
                logits = self.model(torch.from_numpy(x[start:start + CNN_BATCH]))
                out.append(torch.sigmoid(logits).squeeze(1).numpy())
        return np.concatenate(out).astype(np.float64)


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def versioned(stored: str, weights_sha256: str) -> str:
    """Stored version plus a weights-hash suffix (added once)."""
    suffix = f"-w{weights_sha256[:12]}"
    return stored if stored.endswith(suffix) else stored + suffix


def load_bundle(path: Path) -> Bundle:
    path = Path(path)
    meta = json.loads((path / "bundle.json").read_text(encoding="utf-8"))
    model_type = meta.get("model_type", "baseline")
    if model_type not in MODEL_TYPES:
        raise ValueError(f"Unknown model_type {model_type!r}; expected one of {MODEL_TYPES}")
    if model_type == "baseline":
        unknown = set(meta["features"]) - set(FEATURE_NAMES)
        if unknown:
            raise ValueError(f"Bundle expects features this code does not compute: {sorted(unknown)}")
    weights = path / meta["model_file"]
    digest = file_sha256(weights)
    if meta.get("weights_sha256") and meta["weights_sha256"] != digest:
        raise ValueError(f"{weights} does not match the weights_sha256 recorded in {path / 'bundle.json'}")
    threshold = meta.get("threshold")
    common = dict(preprocess=PreprocessConfig(**meta["preprocess"]), positive_label=meta["positive_label"],
                  model_version=versioned(meta["model_version"], digest),
                  threshold=None if threshold is None else float(threshold), model_type=model_type)

    if model_type == "baseline":
        import joblib

        return Bundle(model=joblib.load(weights), features=list(meta["features"]), **common)

    import torch

    from .train_cnn import build_model

    if list(meta.get("input_shape", [1, HEIGHT, WIDTH])) != [1, HEIGHT, WIDTH]:
        raise ValueError(f"CNN bundle input_shape {meta['input_shape']} differs from (1, {HEIGHT}, {WIDTH})")
    if meta["positive_label"] != 1:
        raise ValueError("CNN bundles score the anomaly logit; positive_label must be 1")
    model = build_model()
    model.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
    model.eval()
    standardize = {"mean": float(meta["standardize"]["mean"]), "std": float(meta["standardize"]["std"])}
    return Bundle(model=model, standardize=standardize, **common)


def _id_key(image_id: str) -> tuple:
    return (0, int(image_id), "") if image_id.isdigit() else (1, 0, image_id)


def score_sources(items: Iterable[tuple[str, Any]], bundle: Bundle) -> pd.DataFrame:
    """Score (file_name, path-or-file-object) pairs. Returns rows in review order with COLUMNS."""
    valid, images, errors = [], [], []
    for file_name, source in items:
        image_id = Path(file_name).stem
        try:
            images.append(load_image(source, bundle.preprocess))
            valid.append((image_id, file_name))
        except InputError as error:
            errors.append({"image_id": image_id, "file_name": file_name, "anomaly_score": None,
                           "review_flag": None, "model_version": bundle.model_version,
                           "status": f"{error.status}: {error}"})

    rows = []
    for (image_id, file_name), score in zip(valid, bundle.score(images)):
        score = float(score)
        flag = None if bundle.threshold is None else bool(score >= bundle.threshold)
        rows.append({"image_id": image_id, "file_name": file_name, "anomaly_score": score,
                     "review_flag": flag, "model_version": bundle.model_version, "status": "ok"})
    rows.sort(key=lambda r: (-r["anomaly_score"], _id_key(r["image_id"]), r["file_name"]))
    errors.sort(key=lambda r: r["file_name"])
    return pd.DataFrame(rows + errors, columns=COLUMNS)


def list_inputs(path: Path) -> list[Path]:
    """Every regular, non-hidden file in a folder (non-recursive), or a single file."""
    path = Path(path)
    if path.is_file():
        return [path]
    if not path.is_dir():
        raise SystemExit(f"Input not found: {path}")
    return sorted(p for p in path.iterdir() if p.is_file() and not p.name.startswith("."))


def csv_text(table: pd.DataFrame) -> str:
    """The export as text: full-precision scores (repr), lowercase true/false flags, blank for errors.

    Shared by write_csv (CLI) and the reviewer app's download button, so both produce identical bytes."""
    stream = io.StringIO(newline="")
    writer = csv.writer(stream)
    writer.writerow(COLUMNS)
    for row in table.itertuples(index=False):
        missing = row.anomaly_score is None or (isinstance(row.anomaly_score, float) and math.isnan(row.anomaly_score))
        score = "" if missing else repr(float(row.anomaly_score))
        flag = "" if row.review_flag is None or pd.isna(row.review_flag) else str(bool(row.review_flag)).lower()
        writer.writerow([row.image_id, row.file_name, score, flag, row.model_version, row.status])
    return stream.getvalue()


def write_csv(table: pd.DataFrame, out: Path) -> None:
    """Write the export (see csv_text) to a file."""
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="", encoding="utf-8") as stream:
        stream.write(csv_text(table))


def main(argv=None):
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--bundle", type=Path, default=root / "artifacts/baseline")
    parser.add_argument("--input", type=Path, required=True, help="Folder of crops (non-recursive) or one file.")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)

    bundle = load_bundle(args.bundle)
    files = list_inputs(args.input)
    table = score_sources(((p.name, p) for p in files), bundle)
    write_csv(table, args.out)
    ok = int((table.status == "ok").sum())
    print(f"Scored {ok} of {len(table)} files with {bundle.model_version} ({bundle.model_type}); "
          f"{len(table) - ok} error rows. Wrote {args.out}")
    if bundle.threshold is None:
        print("Bundle threshold is unset: review_flag left blank.")


if __name__ == "__main__":
    main()
