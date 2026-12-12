"""Final test evaluation: cohorts, release verification, saved predictions and regenerated metrics.

None of these tests scores a test image: they read the saved outputs of `python -m src.final_eval`.
Tests marked needs_local also need the frozen release and split v3, which are git-ignored; on a fresh
clone (and in CI) they skip, and the rest check the committed reports on their own.
"""

import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src import final_eval
from src.final_eval import (OUT, ROOT, all_metrics, build_cohorts, read_predictions, score_once, verify_release,
                            wilson)
from src.predict import file_sha256

pytestmark = pytest.mark.skipif(not (OUT / "predictions.csv").exists(), reason="run python -m src.final_eval first")
SPLITS = ROOT / "data/processed/split_v3/splits.csv"
OVERLAP = ROOT / "reports/v3/test_overlap.csv"
needs_local = pytest.mark.skipif(
    not ((ROOT / "artifacts/release/LATEST.json").exists() and SPLITS.exists()),
    reason="needs the frozen release and split v3 (git-ignored); run the pipeline first")


@pytest.fixture(scope="module")
def release():
    return verify_release()


@pytest.fixture(scope="module")
def saved_release():
    """The release facts recorded in the committed metrics.json at scoring time."""
    return json.loads((OUT / "metrics.json").read_text(encoding="utf-8"))["release"]


@pytest.fixture(scope="module")
def cohorts():
    return pd.read_csv(OUT / "cohorts.csv", dtype={"image_id": str}, keep_default_na=False)


@pytest.fixture(scope="module")
def pred():
    return read_predictions(OUT / "predictions.csv")


@needs_local
def test_release_hashes_verified(release, saved_release):
    assert release["pass"] and all(release["checks"].values())
    assert release["split_sha256"] == "1f884f699b80c179bddc005572c9682e9afe2a5f5792d58d20eccb1cdfae44ec"
    assert release["weights_sha256"].startswith("68ce3de7a947")
    assert release["threshold_repr"] == "0.15863836880606363"
    for key in ("model_version", "threshold_repr", "weights_sha256", "split_sha256"):
        assert release[key] == saved_release[key]


@needs_local
def test_tampered_release_is_refused(tmp_path, release):
    copy = tmp_path / "r1"
    shutil.copytree(ROOT / release["release_dir"], copy)
    meta = json.loads((copy / "release.json").read_text(encoding="utf-8"))
    meta["split"]["sha256"] = "0" * 64
    (copy / "release.json").write_text(json.dumps(meta), encoding="utf-8")
    with pytest.raises(SystemExit, match="'split_sha_matches_release': False"):
        verify_release(copy)


def test_cohort_sizes_and_nesting(cohorts):
    assert len(cohorts) == 3992 and cohorts.in_secondary.all()
    assert cohorts.in_primary.sum() == 794 and cohorts.in_sensitivity.sum() == 787
    assert not (cohorts.in_sensitivity & ~cohorts.in_primary).any()
    assert ((cohorts.v1_split == "test") & (cohorts.v2_split == "test")).eq(cohorts.in_primary).all()
    assert cohorts.image_id.is_unique


@needs_local
def test_cohorts_match_sources_and_definitions(cohorts):
    rebuilt = build_cohorts(SPLITS, OVERLAP)
    assert rebuilt.astype(str).equals(cohorts[rebuilt.columns].astype(str))
    overlap = pd.read_csv(OVERLAP, dtype={"image_id": str}).set_index("image_id")
    linked = overlap.viewed_in_review_gallery | overlap.uncertain_link_to_train | overlap.unreviewed_link_to_train
    removed = set(cohorts[cohorts.in_primary & ~cohorts.in_sensitivity].image_id)
    assert removed == set(overlap[overlap.never_in_development & linked].index)
    definitions = json.loads((OUT / "cohorts.json").read_text(encoding="utf-8"))
    assert {k: v["n"] for k, v in definitions["cohorts"].items()} == {"primary": 794, "secondary": 3992, "sensitivity": 787}
    assert definitions["cohorts"]["primary"]["by_label"]["Soiling"] == 3
    assert definitions["cohorts_csv_sha256"] == file_sha256(OUT / "cohorts.csv")
    assert definitions["sources"]["splits"]["sha256"] == file_sha256(SPLITS)


def test_predictions_fixed_model_and_threshold(pred, cohorts, saved_release):
    release = saved_release
    run = json.loads((OUT / "scoring_run.json").read_text(encoding="utf-8"))
    assert run["predictions_sha256"] == file_sha256(OUT / "predictions.csv")
    assert run["cohorts_csv_sha256"] == file_sha256(OUT / "cohorts.csv")
    assert run["weights_sha256"] == release["weights_sha256"] and run["threshold_repr"] == release["threshold_repr"]
    assert set(pred.image_id) == set(cohorts.image_id) and len(pred) == 3992
    assert set(pred.model_version) == {release["model_version"]}
    assert (pred.review_flag == (pred.anomaly_score >= release["threshold"])).all()
    for col in ("in_primary", "in_sensitivity", "is_anomaly"):
        assert pred.set_index("image_id")[col].loc[cohorts.image_id].astype(str).tolist() == cohorts[col].astype(str).tolist()


def test_metrics_regenerate_from_saved_predictions(pred, saved_release):
    release = saved_release
    saved = json.loads((OUT / "metrics.json").read_text(encoding="utf-8"))["cohorts"]
    assert json.loads(json.dumps(all_metrics(pred, release))) == saved
    p = saved["primary"]
    assert p["tp"] + p["fn"] == p["anomalies"] == 390 and p["fp"] + p["tn"] == p["normal"] == 404
    assert sum(r["total"] for r in p["recall_by_label"].values()) == 390
    assert p["recall_by_label"]["Soiling"]["total"] == 3 and p["recall_by_label"]["Soiling"]["small_count"]


def test_second_run_never_rescores(monkeypatch, saved_release, cohorts):
    release = saved_release
    def boom(*_):
        raise AssertionError("rescored")
    monkeypatch.setattr(final_eval, "load_bundle", boom)
    monkeypatch.setattr(final_eval, "score_sources", boom)
    reused = score_once(release, cohorts, file_sha256(OUT / "cohorts.csv"), OUT)
    assert len(reused) == 3992


def test_saved_predictions_with_wrong_cohort_hash_are_refused(saved_release, cohorts):
    with pytest.raises(SystemExit, match="refusing to rescore"):
        score_once(saved_release, cohorts, "0" * 64, OUT)


def test_wilson_interval():
    lo, hi = wilson(3, 3)
    assert 0.43 < lo < 0.45 and hi == 1.0
    lo, hi = wilson(50, 100)
    assert np.isclose(lo + hi, 1.0) and 0.40 < lo < 0.41
