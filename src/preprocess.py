"""Shared preprocessing for module geometry, grayscale conversion and intensity scaling.

Training, evaluation, batch scoring and the reviewer app all call these functions, so the
input contract is defined once:

* Decode with Pillow and convert to 8-bit grayscale ("L"). The dataset JPEGs are already "L".
* Native geometry is 24 px wide x 40 px high (portrait). Arrays are (HEIGHT, WIDTH) = (40, 24).
  A 40 x 24 (landscape) crop is rotated back to portrait; any other size is rejected rather
  than resized, because resampling can erase a one-pixel hot spot.
* Intensities are scaled to 0-1 by dividing by 255 ("raw").
* The JPEG grey levels are relative within each source frame, not calibrated temperatures:
  absolute brightness of normal panels ranges from about 0.04 to 0.98. Models that should
  ignore that offset use per-image normalisation (``normalize(..., "robust")``), which
  subtracts the panel median and divides by a robust spread.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
from PIL import Image, UnidentifiedImageError

HEIGHT, WIDTH = 40, 24
PREPROCESS_VERSION = "1"
NORMALIZATIONS = ("raw", "minmax", "robust")


class InputError(ValueError):
    """An input file that violates the image contract. The message is shown to the reviewer."""

    status = "decode_error"


class WrongSizeError(InputError):
    """A decodable image whose geometry is not 24 x 40 (or 40 x 24) pixels."""

    status = "wrong_size"


@dataclass(frozen=True)
class PreprocessConfig:
    height: int = HEIGHT
    width: int = WIDTH
    normalization: str = "raw"
    allow_rotate: bool = True
    version: str = PREPROCESS_VERSION

    def save(self, path: Path) -> None:
        Path(path).write_text(json.dumps(asdict(self), indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> "PreprocessConfig":
        return cls(**json.loads(Path(path).read_text(encoding="utf-8")))


def to_array(image: Image.Image, config: PreprocessConfig = PreprocessConfig()) -> np.ndarray:
    """Convert a decoded PIL image into a float32 (40, 24) array on 0-1, then normalise."""
    gray = image.convert("L")
    if gray.size == (config.height, config.width) and config.allow_rotate:
        gray = gray.transpose(Image.Transpose.ROTATE_90)
    if gray.size != (config.width, config.height):
        raise WrongSizeError(f"Expected {config.width}x{config.height} px, got {gray.size[0]}x{gray.size[1]}")
    array = np.asarray(gray, dtype=np.float32) / 255.0
    return normalize(array, config.normalization)


def load_image(source, config: PreprocessConfig = PreprocessConfig()) -> np.ndarray:
    """Decode a path or file-like object. Raises InputError for unreadable or wrong-sized files."""
    try:
        with Image.open(source) as image:
            image.load()
            return to_array(image, config)
    except InputError:
        raise
    except (OSError, UnidentifiedImageError, ValueError, Image.DecompressionBombError) as error:
        # Pillow quotes the full local path for unidentified files; keep paths out of exports.
        message = "not a recognised image file" if isinstance(error, UnidentifiedImageError) else str(error)
        if isinstance(source, (str, Path)):
            message = message.replace(str(source), Path(source).name).replace(repr(str(source)), Path(source).name)
        raise InputError(f"Cannot decode image: {message}") from error


def normalize(array: np.ndarray, mode: str = "raw") -> np.ndarray:
    """Per-image intensity scaling. Works on one (H, W) image or a batch (N, H, W).

    raw    -> unchanged 0-1 values
    minmax -> (x - min) / (max - min), flat images become all zeros
    robust -> (x - median) / (p95 - p5), flat images become all zeros
    """
    if mode not in NORMALIZATIONS:
        raise ValueError(f"normalization must be one of {NORMALIZATIONS}, got {mode!r}")
    array = np.asarray(array, dtype=np.float32)
    if mode == "raw":
        return array
    axes = (-2, -1)
    if mode == "minmax":
        low = array.min(axis=axes, keepdims=True)
        spread = array.max(axis=axes, keepdims=True) - low
    else:
        low = np.median(array, axis=axes, keepdims=True)
        p5, p95 = np.percentile(array, [5, 95], axis=axes, keepdims=True)
        spread = p95 - p5
    safe = np.where(spread > 1e-6, spread, 1.0)
    return np.where(spread > 1e-6, (array - low) / safe, 0.0).astype(np.float32)


def load_many(paths, root: Path | None = None, config: PreprocessConfig = PreprocessConfig()) -> np.ndarray:
    """Stack many images into an (N, 40, 24) float32 array. Raises on the first bad file."""
    root = Path(root) if root else Path.cwd()
    return np.stack([load_image(root / p, config) for p in paths]).astype(np.float32)


def cache_arrays(splits_csv: Path, out: Path, root: Path) -> Path:
    """Decode every image in splits.csv once into a compressed .npz (raw 0-1 values).

    Keys: images (N, 40, 24) float32, image_id, split, label, is_anomaly. Order follows splits.csv.
    """
    import pandas as pd

    splits = pd.read_csv(splits_csv, dtype={"image_id": str})
    images = load_many(splits.path, root)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out,
        images=images,
        image_id=splits.image_id.to_numpy(),
        split=splits.split.to_numpy(),
        label=splits.original_label.to_numpy(),
        is_anomaly=splits.is_anomaly.to_numpy(np.int8),
    )
    return out


def train_pixel_stats(images: np.ndarray, splits: np.ndarray, mode: str = "raw") -> dict:
    """Dataset-level mean and std for CNN input standardisation, fitted on training images only."""
    train = normalize(images[splits == "train"], mode)
    return {"normalization": mode, "mean": float(train.mean()), "std": float(train.std()), "n_train": int(len(train))}


if __name__ == "__main__":
    import argparse

    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description="Cache decoded images and training-only pixel statistics.")
    parser.add_argument("--splits", type=Path, default=root / "data/processed/splits.csv")
    parser.add_argument("--out", type=Path, default=root / "data/processed/images.npz")
    args = parser.parse_args()

    path = cache_arrays(args.splits, args.out, root)
    data = np.load(path, allow_pickle=True)
    stats = {mode: train_pixel_stats(data["images"], data["split"], mode) for mode in NORMALIZATIONS}
    stats_path = args.out.with_name("pixel_stats.json")
    stats_path.write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print(f"Cached {len(data['images'])} images to {path}; training-only stats in {stats_path}")
    for mode, values in stats.items():
        print(f"  {mode:7s} mean={values['mean']:.4f} std={values['std']:.4f}")
