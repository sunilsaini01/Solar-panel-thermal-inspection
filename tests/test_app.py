"""Reviewer app: same results as the CLI, nearest-neighbour preview, and a demo-folder builder that never
deletes what it did not create. Uses validation crops only."""

import io
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from PIL import Image

from src import predict, reviewer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import make_demo_folder  # noqa: E402

SPLITS = ROOT / "data/processed/split_v3/splits.csv"
HAS_RELEASE = (ROOT / "artifacts/release/LATEST.json").exists()
needs_release = pytest.mark.skipif(not HAS_RELEASE, reason="no frozen release")
# The demo folder is built from split v3 and the dataset images, which are git-ignored (absent in CI).
needs_data = pytest.mark.skipif(not (HAS_RELEASE and SPLITS.exists()), reason="needs split v3 and the dataset images")


def build(out: Path, n: int = 12):
    make_demo_folder.main(["--splits", str(SPLITS), "--out", str(out), "--n", str(n)])


@pytest.fixture(scope="module")
def demo(tmp_path_factory):
    out = tmp_path_factory.mktemp("demo") / "crops"
    build(out)
    return out


@pytest.fixture(scope="module")
def release():
    return reviewer.load_release_bundle()


# ------------------------------------------------------------- demo folder safety
@needs_data
def test_refuses_nonempty_foreign_folder(tmp_path):
    out = tmp_path / "mine"
    (out / "sub").mkdir(parents=True)
    (out / "thesis.docx").write_bytes(b"keep me")
    (out / "sub" / "photo.jpg").write_bytes(b"keep me too")
    with pytest.raises(SystemExit, match="Nothing was deleted"):
        build(out)
    assert (out / "thesis.docx").read_bytes() == b"keep me"
    assert (out / "sub" / "photo.jpg").read_bytes() == b"keep me too"
    assert sorted(p.name for p in out.iterdir()) == ["sub", "thesis.docx"]


@needs_data
def test_refuses_when_out_is_a_file(tmp_path):
    target = tmp_path / "file.csv"
    target.write_text("data", encoding="utf-8")
    with pytest.raises(SystemExit, match="not a folder"):
        build(target)
    assert target.read_text(encoding="utf-8") == "data"


@needs_data
def test_refuses_own_output_plus_stray_file(tmp_path):
    out = tmp_path / "crops"
    build(out)
    (out / "my_notes.txt").write_text("keep", encoding="utf-8")
    before = sorted(p.name for p in out.iterdir())
    with pytest.raises(SystemExit, match="my_notes.txt"):
        build(out)
    assert sorted(p.name for p in out.iterdir()) == before


@needs_data
def test_rebuilds_its_own_output_even_with_other_settings(tmp_path):
    out = tmp_path / "crops"
    build(out, n=12)
    make_demo_folder.main(["--splits", str(SPLITS), "--out", str(out), "--n", "8", "--seed", "3"])
    manifest = json.loads((out / make_demo_folder.MANIFEST).read_text(encoding="utf-8"))
    assert sorted(p.name for p in out.iterdir() if p.name != make_demo_folder.MANIFEST) == sorted(manifest["files"])
    assert len(manifest["files"]) == 8 + 2 + 5


@needs_data
def test_demo_uses_validation_crops_only(demo):
    splits = pd.read_csv(SPLITS, dtype={"image_id": str}).set_index("image_id")
    ids = [p.stem for p in demo.glob("*.jpg") if p.stem.isdigit()]
    assert ids and (splits.loc[ids, "split"] == "validation").all()


# ------------------------------------------------------------- app logic vs CLI
@needs_data
def test_app_download_equals_cli_csv(demo, release, tmp_path):
    bundle, info = release
    out = tmp_path / "cli.csv"
    predict.main(["--bundle", str(reviewer.release_dir_from_latest()), "--input", str(demo), "--out", str(out)])
    table = reviewer.score_files(reviewer.read_folder(demo), bundle)
    assert reviewer.export_csv(table) == out.read_bytes()
    cli = pd.read_csv(out, dtype=str, keep_default_na=False)
    queue = reviewer.queue_view(table)
    ok = cli[cli.status == "ok"]
    assert queue.file_name.tolist() == ok.file_name.tolist()
    assert queue.inspection_priority.tolist() == ok.anomaly_score.tolist()
    assert queue.review_flag.tolist() == ok.review_flag.tolist()
    assert reviewer.error_view(table).status.tolist() == cli[cli.status != "ok"].status.tolist()
    assert len(reviewer.error_view(table)) == 5


@needs_data
def test_queue_flags_follow_frozen_threshold(demo, release):
    bundle, info = release
    table = reviewer.score_files(reviewer.read_folder(demo), bundle)
    queue = reviewer.queue_view(table)
    scores = queue.inspection_priority.astype(float)
    assert (np.diff(scores.to_numpy()) <= 0).all()
    assert (queue.review_flag == np.where(scores >= info["threshold"], "true", "false")).all()
    assert queue["rank"].tolist() == list(range(1, len(queue) + 1))
    assert queue.in_top_20.tolist() == [r <= 20 for r in queue["rank"]]
    c = reviewer.counts(table)
    assert c["top_k_above_threshold"] + c["above_threshold_outside_top_k"] == c["above_threshold"]
    assert c["scored"] + c["errors"] == c["files"]
    assert info["model_version"].startswith("release-r1-baseline_v3")


def test_enlarged_is_nearest_neighbour():
    pixels = np.arange(40 * 24, dtype=np.uint8).reshape(40, 24)
    buffer = io.BytesIO()
    Image.fromarray(pixels).save(buffer, format="PNG")
    image, size = reviewer.enlarged(buffer.getvalue(), scale=5)
    assert size == (24, 40) and image.size == (120, 200)
    assert np.array_equal(np.asarray(image), np.kron(pixels, np.ones((5, 5), dtype=np.uint8)))


def test_dedupe_keeps_first_name():
    kept, dropped = reviewer.dedupe([("a.jpg", b"1"), ("b.jpg", b"2"), ("a.jpg", b"3")])
    assert kept == [("a.jpg", b"1"), ("b.jpg", b"2")] and dropped == ["a.jpg"]


@needs_data
def test_streamlit_app_renders_demo_queue(demo, release):
    pytest.importorskip("streamlit")
    from streamlit.testing.v1 import AppTest

    bundle, info = release
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=300).run()
    assert not at.exception
    label = at.get("file_uploader")[0].proto.label
    assert "24 px wide × 40 px high" in label and "40 px wide × 24 px high" in label and "rotated" in label
    at.radio[0].set_value("Demo folder (validation crops)").run()
    at.text_input[0].set_value(str(demo)).run()
    assert not at.exception
    expected = reviewer.queue_view(reviewer.score_files(reviewer.read_folder(demo), bundle))
    shown = at.dataframe[0].value
    assert shown.file_name.tolist() == expected.file_name.tolist()
    assert shown.inspection_priority.tolist() == expected.inspection_priority.tolist()
    assert at.dataframe[1].value.File.tolist() == ["corrupt.jpg", "empty.jpg", "notes.txt", "truncated.jpg", "wrong_size.png"]
    assert any(info["model_version"] in c.value for c in at.caption)
    preview = at.get("image")[0].proto
    assert preview.imgs[0].url.endswith(".png")          # lossless: no JPEG re-encoding of the enlarged crop
    assert "24 px wide × 40 px high" in preview.imgs[0].caption
    at.selectbox[0].set_value(len(expected) - 1).run()
    assert not at.exception


def test_preview_is_lossless_and_unscaled():
    source = (ROOT / "app.py").read_text(encoding="utf-8")
    assert 'output_format="PNG", width=image.width' in source


@needs_release
def test_app_starts_from_a_fresh_clone():
    """Only committed files: the release loads and the upload page shows its model version."""
    pytest.importorskip("streamlit")
    from streamlit.testing.v1 import AppTest

    bundle, info = reviewer.load_release_bundle()
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=300).run()
    assert not at.exception
    assert any(info["model_version"] in c.value for c in at.caption)
    assert at.get("file_uploader")


def test_app_explains_a_missing_release(monkeypatch, tmp_path):
    pytest.importorskip("streamlit")
    from streamlit.testing.v1 import AppTest

    import streamlit as st

    st.cache_resource.clear()                                    # the release is cached across app runs
    monkeypatch.setattr(reviewer, "RELEASES", tmp_path)          # no LATEST.json here
    try:
        at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=300).run()
        assert not at.exception
        assert any("No frozen model release" in e.value for e in at.error)
        assert not at.get("file_uploader")
    finally:
        st.cache_resource.clear()
