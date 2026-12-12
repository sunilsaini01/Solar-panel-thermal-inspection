"""Checks for the CNN entry point: shapes, test exclusion, label mapping, stale caches and dry run."""

import json

import numpy as np
import pandas as pd
import pytest

torch = pytest.importorskip("torch")

from src.preprocess import HEIGHT, WIDTH  # noqa: E402
from src.train_cnn import build_model, load_data, main  # noqa: E402


@pytest.fixture
def tiny(tmp_path):
    rng = np.random.default_rng(0)
    labels = ["No-Anomaly", "Cell", "No-Anomaly", "Diode"] * 6
    split = (["train"] * 4 + ["validation"] * 1 + ["test"] * 1) * 4
    splits = pd.DataFrame({"image_id": [str(i) for i in range(24)], "original_label": labels, "split": split,
                           "is_anomaly": [int(l != "No-Anomaly") for l in labels], "path": "x"})
    images = rng.uniform(0.2, 0.8, (24, HEIGHT, WIDTH)).astype(np.float32)
    images[splits.split == "test"] = 99.0  # would wreck the normalisation stats if test leaked in
    splits.to_csv(tmp_path / "splits.csv", index=False)
    np.savez(tmp_path / "images.npz", images=images, image_id=splits.image_id.to_numpy(),
             split=splits.split.to_numpy(), label=splits.original_label.to_numpy(),
             is_anomaly=splits.is_anomaly.to_numpy(np.int8))
    return tmp_path


def test_model_maps_native_crop_to_one_logit():
    model = build_model()
    assert model(torch.zeros(5, 1, HEIGHT, WIDTH)).shape == (5, 1)


def test_test_rows_are_dropped_and_stats_are_train_only(tiny):
    d = load_data(tiny / "splits.csv", tiny / "images.npz", "raw", None)
    assert d["n_test_dropped"] == 4
    assert len(d["x_train"]) == 16 and len(d["x_val"]) == 4
    assert d["x_train"].shape[1:] == (1, HEIGHT, WIDTH) and d["x_train"].dtype == np.float32
    assert d["mean"] < 1.0  # the 99.0 test pixels were not used
    assert abs(float(d["x_train"].mean())) < 1e-5 and abs(float(d["x_train"].std()) - 1) < 1e-4
    assert set(d["val_rows"].split) == {"validation"}


def test_label_mapping_is_anomaly_positive(tiny):
    d = load_data(tiny / "splits.csv", tiny / "images.npz", "raw", None)
    labels = pd.read_csv(tiny / "splits.csv")
    train = labels[labels.split == "train"]
    assert (d["y_train"] == (train.original_label != "No-Anomaly").to_numpy()).all()


def test_stale_cache_and_stats_are_rejected(tiny):
    splits = pd.read_csv(tiny / "splits.csv", dtype={"image_id": str})
    splits.loc[0, "split"] = "validation"
    splits.to_csv(tiny / "moved.csv", index=False)
    with pytest.raises(SystemExit, match="does not match"):
        load_data(tiny / "moved.csv", tiny / "images.npz", "raw", None)
    (tiny / "stats.json").write_text(json.dumps({"raw": {"mean": 0.9, "std": 0.1}}))
    with pytest.raises(SystemExit, match="stale"):
        load_data(tiny / "splits.csv", tiny / "images.npz", "raw", tiny / "stats.json")


def test_dry_run_writes_nothing(tiny, capsys):
    out = tiny / "cnn_out"
    main(["--splits", str(tiny / "splits.csv"), "--cache", str(tiny / "images.npz"), "--stats", str(tiny / "none.json"),
          "--out", str(out), "--batch-size", "8", "--dry-run"])
    assert "Dry run passed" in capsys.readouterr().out
    assert not out.exists()
