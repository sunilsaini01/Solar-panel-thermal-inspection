"""Checks for unique image IDs, reconciled exclusions and zero group or hash overlap between splits."""

from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
PROCESSED = ROOT / "data/processed"
SPLITS = PROCESSED / "splits.csv"

pytestmark = pytest.mark.skipif(not SPLITS.exists(), reason="Run scripts/make_splits.py first.")


@pytest.fixture(scope="module")
def frames():
    read = lambda name: pd.read_csv(PROCESSED / name, dtype={"image_id": str})
    return read("manifest.csv"), read("splits.csv"), read("split_exclusions.csv"), read("audit_errors.csv")


def test_unique_ids_and_valid_splits(frames):
    _, splits, _, _ = frames
    assert splits.image_id.is_unique
    assert set(splits.split) == {"train", "validation", "test"}


def test_exclusions_reconcile(frames):
    manifest, splits, dropped, errors = frames
    assert set(splits.image_id).isdisjoint(dropped.image_id)
    assert set(splits.image_id) | set(dropped.image_id) == set(manifest.image_id)
    assert set(manifest.image_id).isdisjoint(errors.image_id)


@pytest.mark.parametrize("column", ["group_id", "pixel_sha256"])
def test_no_overlap_between_splits(frames, column):
    _, splits, _, _ = frames
    assert (splits.groupby(column).split.nunique() == 1).all()


def test_labels_match_manifest(frames):
    manifest, splits, _, _ = frames
    joined = splits.merge(manifest, on="image_id", suffixes=("", "_m"))
    assert (joined.original_label == joined.original_label_m).all()
    assert (joined.is_anomaly == (joined.original_label != "No-Anomaly").astype(int)).all()


def test_every_class_in_every_split(frames):
    _, splits, _, _ = frames
    assert (pd.crosstab(splits.original_label, splits.split) > 0).all().all()


REVIEWED_GROUPS = ROOT / "data/reviewed/near_duplicate_groups.csv"


@pytest.mark.skipif(not REVIEWED_GROUPS.exists(), reason="No reviewed near-duplicate groups.")
def test_reviewed_groups_stay_in_one_split(frames):
    _, splits, _, _ = frames
    groups = pd.read_csv(REVIEWED_GROUPS, dtype=str)
    joined = groups.merge(splits, on="image_id", suffixes=("_reviewed", ""))
    assert len(joined) == len(groups), "a reviewed image is missing from splits.csv"
    assert (joined.group_id == "rev-" + joined.group_id_reviewed).all()
    assert (joined.groupby("group_id_reviewed").split.nunique() == 1).all()
