"""Checks for the shared input contract, per-image normalisation and feature extraction."""

import io

import numpy as np
import pytest
from PIL import Image

from src.features import FEATURE_GROUPS, FEATURE_NAMES, extract, extract_many, select
from src.preprocess import HEIGHT, WIDTH, InputError, PreprocessConfig, load_image, normalize


def png_bytes(array, mode="L"):
    buffer = io.BytesIO()
    Image.fromarray(array.astype(np.uint8), mode).save(buffer, format="PNG")
    buffer.seek(0)
    return buffer


def panel(value=150, hot=None):
    image = np.full((HEIGHT, WIDTH), value, dtype=np.uint8)
    if hot is not None:
        r, c, size, level = hot
        image[r:r + size, c:c + size] = level
    return image


def test_load_scales_to_unit_range():
    array = load_image(png_bytes(panel(255)))
    assert array.shape == (HEIGHT, WIDTH) and array.dtype == np.float32
    assert np.allclose(array, 1.0)


def test_rgb_input_becomes_grayscale():
    rgb = np.stack([panel(100)] * 3, axis=-1)
    assert load_image(png_bytes(rgb, "RGB")).shape == (HEIGHT, WIDTH)


def test_landscape_crop_is_rotated_back():
    landscape = np.full((WIDTH, HEIGHT), 80, dtype=np.uint8)
    assert load_image(png_bytes(landscape)).shape == (HEIGHT, WIDTH)


def test_wrong_size_is_rejected_not_resized():
    with pytest.raises(InputError, match="Expected 24x40"):
        load_image(png_bytes(np.zeros((64, 64))))


def test_corrupt_file_raises_input_error():
    with pytest.raises(InputError, match="Cannot decode"):
        load_image(io.BytesIO(b"not an image"))


@pytest.mark.parametrize("mode", ["minmax", "robust"])
def test_normalisation_removes_brightness_offset(mode):
    base = load_image(png_bytes(panel(100, hot=(10, 10, 3, 160))))
    shifted = load_image(png_bytes(panel(150, hot=(10, 10, 3, 210))))
    assert np.allclose(normalize(base, mode), normalize(shifted, mode), atol=1e-5)


def test_flat_image_normalises_to_zero_without_nan():
    flat = np.full((HEIGHT, WIDTH), 0.5, dtype=np.float32)
    for mode in ("minmax", "robust"):
        assert np.all(normalize(flat, mode) == 0)


def test_config_round_trip(tmp_path):
    config = PreprocessConfig(normalization="robust")
    config.save(tmp_path / "pre.json")
    assert PreprocessConfig.load(tmp_path / "pre.json") == config


def test_feature_vector_is_finite_and_ordered():
    rng = np.random.default_rng(0)
    batch = rng.uniform(0.3, 0.8, size=(5, HEIGHT, WIDTH)).astype(np.float32)
    feats = extract_many(batch)
    assert feats.shape == (5, len(FEATURE_NAMES))
    assert np.isfinite(feats).all()
    assert len(set(FEATURE_NAMES)) == len(FEATURE_NAMES)


def test_flat_panel_features_are_finite_and_zero_contrast():
    feats = dict(zip(FEATURE_NAMES, extract(np.full((HEIGHT, WIDTH), 0.6))))
    assert all(np.isfinite(v) for v in feats.values())
    assert feats["contrast_max"] == 0 and feats["blob_fixed_area"] == 0


def test_hot_spot_raises_contrast_and_blob_features():
    cold = dict(zip(FEATURE_NAMES, extract(panel(150) / 255.0)))
    hot = dict(zip(FEATURE_NAMES, extract(panel(150, hot=(18, 10, 3, 230)) / 255.0)))
    for name in ("contrast_max", "local_max", "blob_fixed_area", "blob_adapt_area", "hot_zscore_max"):
        assert hot[name] > cold[name], name


def test_contrast_features_ignore_brightness_offset():
    dim = dict(zip(FEATURE_NAMES, extract(panel(100, hot=(18, 10, 3, 160)) / 255.0)))
    bright = dict(zip(FEATURE_NAMES, extract(panel(150, hot=(18, 10, 3, 210)) / 255.0)))
    for name in FEATURE_GROUPS["contrast"] + FEATURE_GROUPS["blob"] + FEATURE_GROUPS["local"]:
        assert dim[name] == pytest.approx(bright[name], abs=1e-5), name


def test_select_excludes_absolute_by_default():
    names = select()
    assert not set(names) & set(FEATURE_GROUPS["absolute"])
    assert set(names) | set(FEATURE_GROUPS["absolute"]) == set(FEATURE_NAMES)


def test_wrong_shape_rejected():
    with pytest.raises(ValueError):
        extract(np.zeros((WIDTH, HEIGHT)))
