"""Checks for the revised split (split v3): exclusion log, unchanged partitions, groups and cohort flags."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.train_baseline import validation_cohorts

ROOT = Path(__file__).resolve().parents[1]
V3 = ROOT / "data/processed/split_v3/splits.csv"
LOG = ROOT / "data/reviewed/exclusions_v3.csv"
CONFLICT_PAIRS = [("5687", "15571"), ("1448", "16999"), ("1594", "13046"), ("4616", "10147")]

pytestmark = pytest.mark.skipif(not (V3.exists() and LOG.exists()), reason="Run scripts/apply_duplicate_policy.py first.")


@pytest.fixture(scope="module")
def data():
    read = lambda p: pd.read_csv(p, dtype={"image_id": str})
    return {"v3": read(V3), "log": read(LOG), "base": read(ROOT / "data/processed/splits.csv"),
            "manifest": read(ROOT / "data/processed/manifest.csv")}


def test_counts_reconcile_with_manifest(data):
    v3, log, manifest = data["v3"], data["log"], data["manifest"]
    assert v3.image_id.is_unique and log.image_id.is_unique
    assert set(v3.image_id).isdisjoint(log.image_id)
    assert set(v3.image_id) | set(log.image_id) == set(manifest.image_id)
    assert log.policy.value_counts().to_dict() == {"exact_duplicate": 16, "label_conflict": 8}


def test_retained_images_keep_their_partition(data):
    base = data["base"].set_index("image_id")
    v3 = data["v3"].set_index("image_id")
    assert (v3.split == base.loc[v3.index, "split"]).all()
    assert (v3.group_id == base.loc[v3.index, "group_id"]).all()


def test_no_group_or_pixel_hash_crosses_partitions(data):
    v3 = data["v3"]
    for column in ("group_id", "pixel_sha256"):
        assert (v3.groupby(column).split.nunique() == 1).all()
    assert (pd.crosstab(v3.original_label, v3.split) > 0).all().all()


def test_conflict_pairs_excluded_with_publisher_labels(data):
    log = data["log"].set_index("image_id")
    manifest = data["manifest"].set_index("image_id")
    for a, b in CONFLICT_PAIRS:
        assert log.loc[a, "policy"] == log.loc[b, "policy"] == "label_conflict"
        assert log.loc[a, "group_id"] == log.loc[b, "group_id"]
        for i in (a, b):
            assert log.loc[i, "original_label"] == manifest.loc[i, "original_label"]
        assert (manifest.loc[a, "original_label"] == "No-Anomaly") != (manifest.loc[b, "original_label"] == "No-Anomaly")
    assert not set(sum(CONFLICT_PAIRS, ())) & set(data["v3"].image_id)


def test_one_representative_per_group(data):
    v3 = data["v3"]
    reps = v3[v3.eval_representative].groupby("group_id").size()
    assert (reps == 1).all() and len(reps) == v3.group_id.nunique()
    first = v3.assign(n=pd.to_numeric(v3.image_id)).sort_values("n").groupby("group_id").image_id.first()
    assert set(v3[v3.eval_representative].image_id) == set(first)


def test_link_flags_only_on_non_training_images(data):
    v3 = data["v3"]
    for column in ("uncertain_link_to_train", "unreviewed_link_to_train"):
        assert not v3.loc[v3.split == "train", column].any()


def test_validation_cohorts_from_flags():
    rows = pd.DataFrame({"eval_representative": [True, True, False, True], "uncertain_link_to_train": [False, True, False, False],
                         "unreviewed_link_to_train": [False, False, False, True]})
    cohorts = validation_cohorts(rows)
    assert cohorts["primary"].tolist() == [True, True, False, True]
    assert cohorts["omit_uncertain"].tolist() == [True, False, False, True]
    assert cohorts["omit_uncertain_and_unreviewed"].tolist() == [True, False, False, False]
    assert validation_cohorts(pd.DataFrame({"x": [1, 2]}))["primary"].tolist() == [True, True]
