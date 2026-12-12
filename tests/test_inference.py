"""Checks for ranking ties, inclusive thresholds, invalid inputs and the saved baseline scorer."""

import io
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from PIL import Image

from src import predict
from src.features import FEATURE_NAMES
from src.predict import COLUMNS, Bundle, file_sha256, list_inputs, load_bundle, score_sources, versioned, write_csv
from src.preprocess import HEIGHT, WIDTH, PreprocessConfig

ROOT = Path(__file__).resolve().parents[1]
BASELINE = ROOT / "artifacts/baseline"


class LevelModel:
    """Stub classifier: the anomaly score is the image's p50 feature, so tests control it via grey level."""

    classes_ = np.array([0, 1])

    def __init__(self):
        self.calls = 0

    def predict_proba(self, frame):
        self.calls += 1
        score = frame["p50"].to_numpy(dtype=float)
        return np.c_[1 - score, score]


def png(level, size=(WIDTH, HEIGHT)):
    buffer = io.BytesIO()
    Image.fromarray(np.full((size[1], size[0]), level, np.uint8)).save(buffer, format="PNG")
    buffer.seek(0)
    return buffer


def stub_bundle(threshold=None):
    return Bundle(model=LevelModel(), features=["p50", "max"], preprocess=PreprocessConfig(),
                  positive_label=1, model_version="stub-1", threshold=threshold)


def test_ties_break_by_numeric_image_id_then_text():
    bundle = stub_bundle()
    items = [("10.png", png(100)), ("9.png", png(100)), ("b.png", png(100)), ("a.png", png(100)), ("2.png", png(200))]
    table = score_sources(items, bundle)
    assert list(table.image_id) == ["2", "9", "10", "a", "b"]
    assert table.anomaly_score.iloc[1] == table.anomaly_score.iloc[4]


def test_ranking_uses_full_precision_scores():
    bundle = stub_bundle()
    table = score_sources([("1.png", png(128)), ("2.png", png(129))], bundle)
    assert list(table.image_id) == ["2", "1"]
    assert table.anomaly_score.iloc[0] == pytest.approx(129 / 255, abs=1e-6)


def test_threshold_is_inclusive_and_blank_when_unset(tmp_path):
    exact = float(np.float32(128 / 255))
    flagged = score_sources([("hi.png", png(128)), ("lo.png", png(127))], stub_bundle(threshold=exact))
    assert list(flagged.review_flag) == [True, False]

    unset = score_sources([("hi.png", png(128))], stub_bundle())
    assert unset.review_flag.isna().all()
    write_csv(unset, tmp_path / "q.csv")
    assert pd.read_csv(tmp_path / "q.csv", keep_default_na=False).review_flag.tolist() == [""]


def test_errors_become_rows_and_batch_continues(tmp_path):
    bundle = stub_bundle()
    items = [("good.png", png(150)), ("corrupt.jpg", io.BytesIO(b"\x00garbage")), ("empty.jpg", io.BytesIO(b"")),
             ("big.png", png(150, size=(64, 64))), ("also_good.png", png(90))]
    table = score_sources(items, bundle)
    assert list(table.columns) == COLUMNS
    assert list(table.status[:2]) == ["ok", "ok"]
    errors = table[table.status != "ok"]
    assert list(errors.file_name) == ["big.png", "corrupt.jpg", "empty.jpg"]
    assert errors.status.str.startswith(("wrong_size", "decode_error")).all()
    assert errors.anomaly_score.isna().all() and (errors.model_version == "stub-1").all()
    assert bundle.model.calls == 1  # every valid crop is scored in a single batch call


def test_all_invalid_batch_does_not_call_model():
    bundle = stub_bundle()
    table = score_sources([("x.jpg", io.BytesIO(b"nope"))], bundle)
    assert len(table) == 1 and table.status.iloc[0].startswith("decode_error")
    assert bundle.model.calls == 0


def test_error_messages_do_not_leak_local_paths(tmp_path):
    bad = tmp_path / "secret_folder" / "bad.jpg"
    bad.parent.mkdir()
    bad.write_bytes(b"not an image")
    table = score_sources([(bad.name, bad)], stub_bundle())
    assert "secret_folder" not in table.status.iloc[0]


def test_list_inputs_skips_hidden_files(tmp_path):
    (tmp_path / ".DS_Store").write_bytes(b"x")
    (tmp_path / "1.jpg").write_bytes(b"x")
    (tmp_path / "sub").mkdir()
    assert [p.name for p in list_inputs(tmp_path)] == ["1.jpg"]


def test_bundle_rejects_unknown_features(tmp_path):
    meta = {"features": ["not_a_feature"], "model_file": "m", "preprocess": {}, "positive_label": 1,
            "model_version": "x"}
    (tmp_path / "bundle.json").write_text(json.dumps(meta))
    with pytest.raises(ValueError, match="not_a_feature"):
        load_bundle(tmp_path)


@pytest.mark.skipif(not (BASELINE / "bundle.json").exists(), reason="Run python -m src.train_baseline first.")
def test_cli_matches_saved_validation_scores(tmp_path, monkeypatch):
    meta = json.loads((BASELINE / "bundle.json").read_text(encoding="utf-8"))
    saved = pd.read_csv(BASELINE / "validation_scores.csv", dtype={"image_id": str}).iloc[::400]
    splits = pd.read_csv(ROOT / "data/processed/splits.csv", dtype={"image_id": str}).set_index("image_id")
    folder = tmp_path / "crops"
    folder.mkdir()
    for image_id in saved.image_id:
        (folder / f"{image_id}.jpg").write_bytes((ROOT / splits.loc[image_id, "path"]).read_bytes())
    (folder / "broken.jpg").write_bytes(b"broken")

    out = tmp_path / "queue.csv"
    predict.main(["--bundle", str(BASELINE), "--input", str(folder), "--out", str(out)])
    queue = pd.read_csv(out, dtype={"image_id": str}, keep_default_na=False)
    ok = queue[queue.status == "ok"].set_index("image_id")
    assert len(ok) == len(saved) and queue.status.iloc[-1].startswith("decode_error")
    expected_version = versioned(meta["model_version"], file_sha256(BASELINE / meta["model_file"]))
    assert (ok.model_version == expected_version).all() and (ok.review_flag == "").all()
    expected = saved.set_index("image_id").loc[ok.index, meta["candidate"]]
    assert np.allclose(ok.anomaly_score.astype(float), expected, atol=5e-7 + 1e-12)  # CSV holds 6 decimals
    assert (np.diff(ok.anomaly_score.astype(float)) <= 0).all()


# ---------------------------------------------------------------- CNN bundles

def make_cnn_bundle(folder, seed, weights_sha=None, threshold=None):
    torch = pytest.importorskip("torch")
    from src.train_cnn import build_model

    folder.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(seed)
    torch.save(build_model().state_dict(), folder / "model.pt")
    meta = {"model_type": "cnn", "model_file": "model.pt", "model_version": "cnn-test-split00000000",
            "input_shape": [1, HEIGHT, WIDTH], "preprocess": PreprocessConfig().__dict__,
            "standardize": {"mean": 0.6, "std": 0.15}, "positive_label": 1, "threshold": threshold}
    if weights_sha:
        meta["weights_sha256"] = weights_sha
    (folder / "bundle.json").write_text(json.dumps(meta))
    return folder


def test_cnn_bundle_scores_with_saved_standardisation(tmp_path):
    torch = pytest.importorskip("torch")
    bundle = load_bundle(make_cnn_bundle(tmp_path / "a", seed=1))
    assert bundle.model_type == "cnn" and not bundle.model.training
    table = score_sources([("1.png", png(120)), ("2.png", png(200))], bundle)
    x = (np.stack([np.full((HEIGHT, WIDTH), v / 255, np.float32) for v in (120, 200)]) - 0.6) / 0.15
    with torch.no_grad():
        manual = torch.sigmoid(bundle.model(torch.from_numpy(x[:, None].astype(np.float32)))).squeeze(1).numpy()
    got = table.set_index("image_id").anomaly_score.loc[["1", "2"]].to_numpy()
    assert np.allclose(got, manual, atol=1e-6)
    assert ((got > 0) & (got < 1)).all()


def test_distinct_checkpoints_get_distinct_versions(tmp_path):
    a = load_bundle(make_cnn_bundle(tmp_path / "a", seed=1))
    b = load_bundle(make_cnn_bundle(tmp_path / "b", seed=2))
    assert a.model_version != b.model_version
    assert a.model_version.startswith("cnn-test-split00000000-w") and len(a.model_version.split("-w")[-1]) == 12
    same = load_bundle(make_cnn_bundle(tmp_path / "c", seed=1))
    assert same.model_version == a.model_version  # identical weights -> identical version


def test_recorded_weights_hash_is_enforced_and_not_duplicated(tmp_path):
    folder = make_cnn_bundle(tmp_path / "a", seed=1)
    digest = file_sha256(folder / "model.pt")
    meta = json.loads((folder / "bundle.json").read_text())
    meta["weights_sha256"], meta["model_version"] = digest, versioned("cnn-x", digest)
    (folder / "bundle.json").write_text(json.dumps(meta))
    assert load_bundle(folder).model_version == versioned("cnn-x", digest)  # suffix added once
    meta["weights_sha256"] = "0" * 64
    (folder / "bundle.json").write_text(json.dumps(meta))
    with pytest.raises(ValueError, match="weights_sha256"):
        load_bundle(folder)


def test_cnn_mixed_batch_keeps_errors_and_blank_flags(tmp_path):
    bundle = load_bundle(make_cnn_bundle(tmp_path / "a", seed=3))
    items = [("5.png", png(150)), ("bad.jpg", io.BytesIO(b"xx")), ("big.png", png(150, size=(64, 64))),
             ("4.png", png(150))]
    table = score_sources(items, bundle)
    assert len(table) == 4 and list(table.image_id[:2]) == ["4", "5"]  # equal scores -> image-ID order
    assert table.anomaly_score.iloc[0] == table.anomaly_score.iloc[1]
    assert table.review_flag.isna().all()
    assert list(table.status[2:].str.split(":").str[0]) == ["decode_error", "wrong_size"]


def test_unknown_model_type_rejected(tmp_path):
    (tmp_path / "bundle.json").write_text(json.dumps({"model_type": "svm", "model_file": "m"}))
    with pytest.raises(ValueError, match="model_type"):
        load_bundle(tmp_path)
