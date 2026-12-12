"""Checks for threshold selection, flag equality and reloading the frozen release."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.evaluate import RELEASES, confusion, load_release, select_threshold
from src.predict import file_sha256, load_bundle, score_sources

ROOT = Path(__file__).resolve().parents[1]


def test_score_equal_to_threshold_is_flagged():
    y = np.array([1, 1, 0, 1, 0])
    score = np.array([0.9, 0.5, 0.5, 0.2, 0.1])
    c = confusion(y, score, 0.5)
    assert c["flagged"] == 3 and (c["tp"], c["fp"], c["tn"], c["fn"]) == (2, 1, 1, 1)


def test_highest_precision_among_thresholds_meeting_recall():
    # 10 anomalies. t=0.9 -> TP 8 FP 0 (recall 0.8, ineligible); t=0.6 -> TP 9 FP 1 (recall exactly 0.9,
    # precision 0.9); t=0.3 -> TP 10 FP 4 (precision 0.714).
    y = np.array([1] * 8 + [1, 0] + [1, 0, 0, 0])
    score = np.array([0.9] * 8 + [0.6] * 2 + [0.3] * 4)
    chosen = select_threshold(y, score, 0.9)
    assert chosen["threshold"] == 0.6 and (chosen["tp"], chosen["fp"]) == (9, 1)


def test_precision_tie_prefers_higher_recall():
    # 30 anomalies. t=0.8 -> TP 27 FP 9 (recall 0.9, precision 0.75); t=0.5 -> TP 30 FP 10 (recall 1.0,
    # precision 0.75); t=0.1 -> TP 30 FP 15. Equal precision -> the higher-recall threshold wins.
    y = np.array([1] * 27 + [0] * 9 + [1] * 3 + [0] + [0] * 5)
    score = np.array([0.8] * 36 + [0.5] * 4 + [0.1] * 5)
    chosen = select_threshold(y, score, 0.9)
    assert chosen["threshold"] == 0.5 and chosen["recall"] == 1.0 and chosen["precision"] == 0.75


def test_ties_in_score_move_together():
    y = np.array([1, 0, 1, 0])
    score = np.array([0.7, 0.7, 0.7, 0.1])
    chosen = select_threshold(y, score, 0.9)
    assert chosen["threshold"] == 0.7 and chosen["flagged"] == 3


def test_unreachable_recall_raises():
    with pytest.raises(ValueError):
        select_threshold(np.array([0, 0]), np.array([0.1, 0.2]))


LATEST = RELEASES / "LATEST.json"
needs_release = pytest.mark.skipif(not LATEST.exists(), reason="Run python -m src.evaluate first.")


@needs_release
def test_release_threshold_recomputes_from_saved_full_precision_scores():
    release_dir = ROOT / json.loads(LATEST.read_text())["path"]
    release = json.loads((release_dir / "release.json").read_text())
    scores = pd.read_csv(release_dir / "validation_scores.csv", dtype={"image_id": str, "anomaly_score": str, "review_flag": str})
    s = scores.anomaly_score.map(float).to_numpy()
    chosen = select_threshold(scores.is_anomaly.to_numpy(), s, release["min_recall"])
    frozen = release["validation"]["at_threshold"]
    assert chosen["threshold"] == release["threshold"] == float(release["threshold_repr"])
    assert all(chosen[k] == frozen[k] for k in ("tp", "fp", "tn", "fn"))
    assert (scores.review_flag == np.where(s >= release["threshold"], "true", "false")).all()
    assert len(scores) == release["split"]["n"]


@needs_release
def test_release_reloads_and_matches_its_source_bundle():
    release_dir = ROOT / json.loads(LATEST.read_text())["path"]
    release = json.loads((release_dir / "release.json").read_text())
    bundle = load_release()
    assert bundle.threshold == release["threshold"] and bundle.model_version == release["model_version"]
    assert file_sha256(release_dir / release["candidate"]["weights_file"]) == release["candidate"]["weights_sha256"]
    source = ROOT / release["candidate"]["bundle"]
    assert file_sha256(source / release["candidate"]["weights_file"]) == release["candidate"]["weights_sha256"]
    assert json.loads((source / "bundle.json").read_text())["threshold"] is None  # source bundle left unchanged


SPLITS_V3 = ROOT / "data/processed/split_v3/splits.csv"


@needs_release
@pytest.mark.skipif(not SPLITS_V3.exists(), reason="needs split v3 and the dataset images (git-ignored)")
def test_release_scores_equal_source_bundle_scores():
    release_dir = ROOT / json.loads(LATEST.read_text())["path"]
    release = json.loads((release_dir / "release.json").read_text())
    bundle, source = load_release(), ROOT / release["candidate"]["bundle"]
    splits = pd.read_csv(ROOT / release["split"]["path"], dtype={"image_id": str})
    sample = splits[splits.split == "validation"].iloc[::200]
    items = [(Path(p).name, ROOT / p) for p in sample.path]
    frozen = score_sources(items, bundle).set_index("image_id")
    original = score_sources(items, load_bundle(source)).set_index("image_id")
    assert (frozen.anomaly_score == original.loc[frozen.index, "anomaly_score"]).all()  # identical scores
    assert (frozen.review_flag == (frozen.anomaly_score >= release["threshold"])).all()
    assert original.review_flag.isna().all()  # unthresholded source keeps blank flags
