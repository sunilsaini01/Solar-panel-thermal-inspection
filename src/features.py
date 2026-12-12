"""Hand-crafted features for the classical baseline (version 2).

Each crop's grey levels are relative to its own drone frame, so most features are measured
against the panel's own median and robust spread rather than in absolute brightness.
Families start from plan.md section 3B; version 2 changes come from the training-split EDA
(reports/eda/eda_report.md):

* Every crop has a cooler 1-2 px frame. Contrast, blob, local and profile features are
  measured on the interior (BORDER px trimmed) so the frame does not dominate them.
* The fixed +0.20 blob margin was zero for 81 % of crops and near-duplicate of other columns.
  Blobs now use a fixed +0.10 margin and an adaptive margin (median + 3 x robust spread).
* Hot-Spot was the hardest class: added local top-hat features (pixel minus 5x5 median filter)
  and kept a whole-crop blob, because some hot spots sit inside the trimmed border.
* Diode / Hot-Spot-Multi appear as vertical bands: added column-band features.
* Cell and Vegetation anomalies often sit on the bottom edge: added edge-band features.
* Dropped columns that were > 0.99 Spearman-correlated with a kept one.

Groups (FEATURE_GROUPS) let the trainer exclude absolute-brightness features, which separate
classes partly because normal crops include more dark frames - a possible capture artefact.
No feature is fitted to data, so nothing here can leak validation or test information.
"""

from __future__ import annotations

import numpy as np
from scipy import ndimage

from .preprocess import HEIGHT, WIDTH

FEATURES_VERSION = "2"
BORDER = 2
FIXED_MARGIN = 0.10
ADAPTIVE_K = 3.0
COLD_MARGIN = 0.10
LOCAL_SIZE = 5
EDGE_ROWS = 4

BLOB_FIELDS = ("area", "height", "width", "elongation", "fill", "count")

FEATURE_GROUPS: dict[str, list[str]] = {
    "absolute": ["p05", "p50", "p95", "min", "max"],
    "spread": ["std", "iqr", "skew", "kurtosis"],
    "contrast": ["contrast_p95", "contrast_p99", "contrast_max", "hot_zscore_max", "contrast_min", "cold_area"],
    "blob": [f"blob_{kind}_{f}" for kind in ("fixed", "adapt", "whole") for f in BLOB_FIELDS],
    "local": ["local_max", "local_p99", "local_count", "local_min"],
    "profile": ["row_step_max", "col_step_max", "row_range", "col_range", "col_band_max", "col_band_width",
                "row_band_max"],
    "structure": ["grad_mean", "grad_max", "lr_asymmetry", "tb_asymmetry"],
    "edge": ["bottom_minus_interior", "top_minus_interior", "side_minus_interior", "edge_hot_max"],
}
FEATURE_NAMES: list[str] = [name for names in FEATURE_GROUPS.values() for name in names]


def _blob(mask: np.ndarray) -> list[float]:
    labels, count = ndimage.label(mask)  # 4-connectivity
    if count == 0:
        return [0.0] * len(BLOB_FIELDS)
    sizes = np.bincount(labels.ravel())[1:]
    biggest = int(np.argmax(sizes)) + 1
    rows, cols = np.nonzero(labels == biggest)
    height = rows.max() - rows.min() + 1
    width = cols.max() - cols.min() + 1
    area = float(sizes[biggest - 1])
    return [area / mask.size, height / mask.shape[0], width / mask.shape[1],
            max(height, width) / min(height, width), area / (height * width), float(count)]


def extract(image: np.ndarray) -> np.ndarray:
    """Features for one raw 0-1 (40, 24) image, ordered as FEATURE_NAMES."""
    x = np.asarray(image, dtype=np.float64)
    if x.shape != (HEIGHT, WIDTH):
        raise ValueError(f"Expected shape {(HEIGHT, WIDTH)}, got {x.shape}")
    whole = x.ravel()
    inner = x[BORDER:-BORDER, BORDER:-BORDER]
    flat = inner.ravel()

    p01, p05, p25, p50, p75, p95, p99 = np.percentile(flat, [1, 5, 25, 50, 75, 95, 99])
    std = flat.std()
    robust = max(p75 - p25, 1.0 / 255)
    centred = flat - flat.mean()
    skew = float((centred ** 3).mean() / std ** 3) if std > 1e-9 else 0.0
    kurt = float((centred ** 4).mean() / std ** 4 - 3.0) if std > 1e-9 else 0.0

    feats: dict[str, float] = {
        "p05": np.percentile(whole, 5), "p50": p50, "p95": np.percentile(whole, 95),
        "min": whole.min(), "max": whole.max(),
        "std": std, "iqr": p75 - p25, "skew": skew, "kurtosis": kurt,
        "contrast_p95": p95 - p50, "contrast_p99": p99 - p50, "contrast_max": flat.max() - p50,
        "hot_zscore_max": (flat.max() - p50) / robust, "contrast_min": p50 - p01,
        "cold_area": float((inner < p50 - COLD_MARGIN).mean()),
    }
    feats.update(zip([f"blob_fixed_{f}" for f in BLOB_FIELDS], _blob(inner > p50 + FIXED_MARGIN)))
    feats.update(zip([f"blob_adapt_{f}" for f in BLOB_FIELDS], _blob(inner > p50 + ADAPTIVE_K * robust)))
    # Whole-crop blob: some hot spots sit within BORDER px of the edge (restores Hot-Spot recall).
    feats.update(zip([f"blob_whole_{f}" for f in BLOB_FIELDS], _blob(x > p50 + FIXED_MARGIN)))

    tophat = (x - ndimage.median_filter(x, size=LOCAL_SIZE, mode="nearest"))[BORDER:-BORDER, BORDER:-BORDER]
    feats.update({"local_max": tophat.max(), "local_p99": np.percentile(tophat, 99),
                  "local_count": float((tophat > 0.05).sum()), "local_min": tophat.min()})

    rows, cols = inner.mean(axis=1), inner.mean(axis=0)
    col_median, row_median = np.median(cols), np.median(rows)
    feats.update({
        "row_step_max": np.abs(np.diff(rows)).max(), "col_step_max": np.abs(np.diff(cols)).max(),
        "row_range": np.ptp(rows), "col_range": np.ptp(cols),
        "col_band_max": cols.max() - col_median,
        "col_band_width": float((cols > col_median + 0.5 * max(cols.max() - col_median, 1e-6)).mean()),
        "row_band_max": rows.max() - row_median,
    })

    gy, gx = np.gradient(inner)
    grad = np.hypot(gx, gy)
    half_w, half_h = inner.shape[1] // 2, inner.shape[0] // 2
    feats.update({"grad_mean": grad.mean(), "grad_max": grad.max(),
                  "lr_asymmetry": abs(inner[:, :half_w].mean() - inner[:, half_w:].mean()),
                  "tb_asymmetry": abs(inner[:half_h].mean() - inner[half_h:].mean())})

    edge_mask = np.ones_like(x, dtype=bool)
    edge_mask[BORDER:-BORDER, BORDER:-BORDER] = False
    feats.update({"bottom_minus_interior": x[-EDGE_ROWS:].mean() - p50,
                  "top_minus_interior": x[:EDGE_ROWS].mean() - p50,
                  "side_minus_interior": np.r_[x[:, :BORDER].ravel(), x[:, -BORDER:].ravel()].mean() - p50,
                  "edge_hot_max": x[edge_mask].max() - p50})
    return np.asarray([feats[name] for name in FEATURE_NAMES], dtype=np.float32)


def extract_many(images: np.ndarray) -> np.ndarray:
    """(N, 40, 24) raw images -> (N, len(FEATURE_NAMES)) feature matrix."""
    return np.stack([extract(image) for image in images])


def select(groups=None, exclude=("absolute",)) -> list[str]:
    """Feature names for the chosen groups (default: every group except absolute brightness)."""
    groups = groups or [g for g in FEATURE_GROUPS if g not in exclude]
    return [name for g in groups for name in FEATURE_GROUPS[g]]


if __name__ == "__main__":
    import argparse
    from pathlib import Path

    import pandas as pd

    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description="Compute baseline features for every image in the cache.")
    parser.add_argument("--cache", type=Path, default=root / "data/processed/images.npz")
    parser.add_argument("--out", type=Path, default=root / "data/processed/features.csv")
    args = parser.parse_args()
    if not args.cache.exists():
        raise SystemExit(f"Missing {args.cache}. Run: python -m src.preprocess")
    data = np.load(args.cache, allow_pickle=True)
    table = pd.DataFrame(extract_many(data["images"]), columns=FEATURE_NAMES)
    table.insert(0, "image_id", data["image_id"])
    table.insert(1, "split", data["split"])
    table.insert(2, "original_label", data["label"])
    table.insert(3, "is_anomaly", data["is_anomaly"])
    if not np.isfinite(table[FEATURE_NAMES].to_numpy()).all():
        raise SystemExit("Non-finite feature values; inspect the offending rows before training.")
    table.to_csv(args.out, index=False, float_format="%.6g")
    print(f"Wrote {len(table)} rows x {len(FEATURE_NAMES)} features (v{FEATURES_VERSION}) to {args.out}")
