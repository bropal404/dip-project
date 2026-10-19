# OWNER: Gopal
"""Tests for decoder.filters."""

import numpy as np
import pytest

from decoder.filters import bilateral_texture, deblock, texture_pixel_mask
from evaluation.metrics import blocking_metric
from lib.config import CodecConfig

CFG = CodecConfig()
FLAT, EDGE, TEXTURE = 0, 1, 2


def _blocky(step: float, h: int = 32, w: int = 32) -> np.ndarray:
    """Constant 8x8 blocks alternating 100 / 100 + step (checkerboard)."""
    by, bx = np.indices((h // 8, w // 8))
    levels = 100.0 + step * ((by + bx) % 2)
    return np.repeat(np.repeat(levels, 8, 0), 8, 1)


def test_deblock_reduces_small_steps():
    img = _blocky(6.0)
    out = deblock(img, CFG)
    assert blocking_metric(out) < 0.5 * blocking_metric(img)
    # mean brightness is preserved (filter is symmetric)
    assert out.mean() == pytest.approx(img.mean())


def test_deblock_ramp_is_monotone():
    img = np.zeros((8, 16))
    img[:, 8:] = 8.0
    row = deblock(img, CFG)[0]
    assert np.all(np.diff(row) >= 0)
    np.testing.assert_allclose(row[6:10], [1.5, 3.0, 5.0, 6.5])


def test_deblock_keeps_real_edges():
    img = _blocky(150.0)  # step >> deblock_alpha
    np.testing.assert_array_equal(deblock(img, CFG), img)


def test_deblock_keeps_textured_sides():
    img = _blocky(6.0, h=8)  # one block row: vertical boundaries only
    img[:, 6] += 30  # p1 - p0 large -> boundary at column 8 must not be filtered
    out = deblock(img, CFG)
    np.testing.assert_array_equal(out[:, 6:10], img[:, 6:10])


def test_deblock_color_and_shape():
    img = np.stack([_blocky(4.0, 20, 27)] * 3, axis=-1)
    out = deblock(img, CFG)
    assert out.shape == img.shape
    np.testing.assert_allclose(out[..., 0], out[..., 2])


def test_texture_mask():
    cm = np.array([[TEXTURE, FLAT], [EDGE, TEXTURE]], np.uint8)
    m = texture_pixel_mask(cm, 12, 10)
    assert m.shape == (12, 10)
    assert m[0:8, 0:8].all() and not m[0:8, 8:].any() and not m[8:, 0:8].any() and m[8:, 8:].all()
    with pytest.raises(ValueError):
        texture_pixel_mask(cm, 17, 10)


def test_bilateral_only_texture():
    rng = np.random.default_rng(0)
    img = 128 + rng.normal(0, 10, (16, 24, 3))
    cm = np.array([[TEXTURE, FLAT, EDGE], [EDGE, TEXTURE, FLAT]], np.uint8)
    out = bilateral_texture(img, cm, CFG)
    mask = texture_pixel_mask(cm, 16, 24)
    np.testing.assert_array_equal(out[~mask], img[~mask])
    assert np.abs(out[mask] - img[mask]).max() > 0
    assert out[mask].std() < img[mask].std()  # noise reduced


def test_bilateral_preserves_strong_edge():
    img = np.zeros((16, 16))
    img[:, 8:] = 200.0
    cm = np.full((2, 2), TEXTURE, np.uint8)
    out = bilateral_texture(img, cm, CFG)
    np.testing.assert_allclose(out, img, atol=1e-6)


def test_bilateral_no_texture_is_identity():
    img = np.random.default_rng(1).normal(size=(8, 8))
    np.testing.assert_array_equal(bilateral_texture(img, np.zeros((1, 1), np.uint8), CFG), img)
