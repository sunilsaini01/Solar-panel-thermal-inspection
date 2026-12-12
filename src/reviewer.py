"""Logic behind the Streamlit reviewer (app.py), kept free of Streamlit so it can be tested and compared
with the CLI.

Scoring, ranking, error handling and the threshold rule are not reimplemented here: files go through
src.predict.score_sources with a bundle from src.predict.load_bundle, and the CSV download is
src.predict.csv_text, the same serializer the CLI's write_csv uses.
"""

from __future__ import annotations

import io
import json
from pathlib import Path

import pandas as pd
from PIL import Image

from .predict import Bundle, csv_text, list_inputs, load_bundle, score_sources

ROOT = Path(__file__).resolve().parents[1]
RELEASES = ROOT / "artifacts/release"
DEMO_FOLDER = ROOT / "data/demo_crops_v3"
TOP_K = 20


def release_dir_from_latest() -> Path:
    latest = json.loads((RELEASES / "LATEST.json").read_text(encoding="utf-8"))
    return ROOT / latest["path"]


def load_release_bundle(release_dir: Path | None = None) -> tuple[Bundle, dict]:
    """The frozen release as a scoring bundle, plus the facts the app displays."""
    release_dir = Path(release_dir) if release_dir else release_dir_from_latest()
    bundle = load_bundle(release_dir)                     # checks weights_sha256 against the file
    if bundle.threshold is None:
        raise ValueError(f"{release_dir} has no review threshold; the reviewer needs a frozen release")
    meta = json.loads((release_dir / "release.json").read_text(encoding="utf-8"))
    at = meta["validation"]["at_threshold"]
    info = {"release_id": meta["release_id"], "model_version": bundle.model_version, "threshold": bundle.threshold,
            "threshold_repr": repr(bundle.threshold), "weights_sha256": meta["candidate"]["weights_sha256"],
            "created_utc": meta["created_utc"], "validation_precision": at["precision"],
            "validation_recall": at["recall"], "validation_false_alerts_per_100_normal": at["false_alerts_per_100_normal"]}
    return bundle, info


def read_folder(folder: Path) -> list[tuple[str, bytes]]:
    """(file name, bytes) for every file the CLI would score in this folder, in the CLI's order."""
    return [(p.name, p.read_bytes()) for p in list_inputs(Path(folder))]


def dedupe(files: list[tuple[str, bytes]]) -> tuple[list[tuple[str, bytes]], list[str]]:
    """Keep the first file of each name (a folder cannot hold two); return the dropped names."""
    seen, kept, dropped = set(), [], []
    for name, data in files:
        (dropped if name in seen else kept).append((name, data))
        seen.add(name)
    return kept, [name for name, _ in dropped]


def score_files(files: list[tuple[str, bytes]], bundle: Bundle) -> pd.DataFrame:
    """Score uploaded bytes through the CLI's scorer. Rows come back in review order."""
    return score_sources(((name, io.BytesIO(data)) for name, data in files), bundle)


def queue_view(table: pd.DataFrame, top_k: int = TOP_K) -> pd.DataFrame:
    """The scored rows for display: rank, top-k membership and flag. Scores stay full precision."""
    ok = table[table.status == "ok"].reset_index(drop=True)
    return pd.DataFrame({
        "rank": range(1, len(ok) + 1),
        "file_name": ok.file_name,
        "inspection_priority": [repr(float(s)) for s in ok.anomaly_score],
        "review_flag": ["true" if f else "false" for f in ok.review_flag],
        "in_top_20": [r <= top_k for r in range(1, len(ok) + 1)],
        "image_id": ok.image_id,
    })


def error_view(table: pd.DataFrame) -> pd.DataFrame:
    return table.loc[table.status != "ok", ["file_name", "status"]].reset_index(drop=True)


def counts(table: pd.DataFrame, top_k: int = TOP_K) -> dict:
    ok = table[table.status == "ok"]
    flags = ok.review_flag.astype(bool).to_numpy()
    top = flags[:top_k]
    return {"files": int(len(table)), "scored": int(len(ok)), "errors": int(len(table) - len(ok)),
            "above_threshold": int(flags.sum()), "top_k": int(min(top_k, len(ok))),
            "top_k_above_threshold": int(top.sum()), "above_threshold_outside_top_k": int(flags[top_k:].sum())}


def export_csv(table: pd.DataFrame) -> bytes:
    """Download bytes; identical to the file python -m src.predict writes for the same inputs."""
    return csv_text(table).encode("utf-8")


def enlarged(data: bytes, scale: int = 10) -> tuple[Image.Image, tuple[int, int]]:
    """The original crop (as uploaded, not rotated or normalised) enlarged with nearest-neighbour."""
    with Image.open(io.BytesIO(data)) as image:
        image.load()
        size = image.size
        shown = image.convert("L") if image.mode not in ("L", "RGB") else image.copy()
    return shown.resize((size[0] * scale, size[1] * scale), Image.Resampling.NEAREST), size
