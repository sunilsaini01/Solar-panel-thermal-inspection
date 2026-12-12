"""Checks for baseline ranking rules and the saved baseline bundle."""

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest

from src.features import FEATURE_NAMES, extract_many
from src.train_baseline import precision_at_k

ROOT = Path(__file__).resolve().parents[1]
BUNDLE = ROOT / "artifacts/baseline"


def test_precision_at_k_breaks_ties_by_image_id():
    y = np.array([0, 1, 1, 0])
    score = np.array([0.9, 0.9, 0.5, 0.1])
    ids = np.array([7, 3, 1, 2])
    # Tie at 0.9: ID 3 (anomaly) ranks before ID 7 (normal).
    assert precision_at_k(y, score, ids, k=1) == (1, 1)
    assert precision_at_k(y, score, ids, k=3) == (2, 3)


def test_precision_at_k_with_fewer_items_than_k():
    assert precision_at_k(np.array([1, 0]), np.array([0.2, 0.1]), np.array([1, 2]), k=20) == (1, 2)


@pytest.mark.skipif(not (BUNDLE / "bundle.json").exists(), reason="Run python -m src.train_baseline first.")
def test_saved_bundle_reproduces_validation_scores():
    bundle = json.loads((BUNDLE / "bundle.json").read_text(encoding="utf-8"))
    assert bundle["threshold"] is None and bundle["positive_label"] == 1
    assert set(bundle["features"]) <= set(FEATURE_NAMES)
    model = joblib.load(BUNDLE / bundle["model_file"])

    data = np.load(ROOT / "data/processed/images.npz", allow_pickle=True)
    saved = pd.read_csv(BUNDLE / "validation_scores.csv", dtype={"image_id": str}).head(50)
    index = pd.Series(np.arange(len(data["image_id"])), index=data["image_id"])[saved.image_id]
    feats = pd.DataFrame(extract_many(data["images"][index.to_numpy()]), columns=FEATURE_NAMES)[bundle["features"]]
    score = model.predict_proba(feats)[:, list(model.classes_).index(1)]
    assert np.allclose(score, saved[bundle["candidate"]], atol=1e-5)
