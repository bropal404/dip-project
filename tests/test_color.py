# OWNER: Ujjwal
"""Tests for encoder.color."""

import numpy as np
import pytest

from encoder.color import lowpass_chroma, rgb_to_ycbcr, subsample_420, ycbcr_to_rgb


def test_ycbcr_roundtrip():
    """random RGB -> YCbCr -> RGB matches within 1e-9"""
    rgb = np.random.default_rng(1).integers(0, 256, (9, 13, 3)).astype(np.float64)
    assert np.allclose(ycbcr_to_rgb(rgb_to_ycbcr(rgb)), rgb, atol=1e-9)


def test_known_values():
    """pure white/black/red map to the BT.601 reference values"""
    out = rgb_to_ycbcr(np.array([[[255, 255, 255], [0, 0, 0], [255, 0, 0]]], dtype=np.uint8))
    assert np.allclose(out[0, 0], (255.0, 128.0, 128.0))
    assert np.allclose(out[0, 1], (0.0, 128.0, 128.0))
    assert np.allclose(out[0, 2], (76.245, 128 - 0.168736 * 255, 255.5))


def test_rejects_wrong_shape():
    """non-(H, W, 3) input raises ValueError"""
    with pytest.raises(ValueError):
        rgb_to_ycbcr(np.zeros((4, 4)))


def test_subsample_odd_dims():
    """(7, 9) plane -> (4, 5)"""
    plane = np.arange(63, dtype=np.float64).reshape(7, 9)
    out = subsample_420(plane)
    assert out.shape == (4, 5)
    assert np.array_equal(out, plane[::2, ::2])


def test_lowpass_constant_plane_unchanged():
    """constant plane stays constant"""
    plane = np.full((10, 12), 77.0)
    for kernel in ("gaussian", "box"):
        assert np.allclose(lowpass_chroma(plane, kernel), 77.0)


def test_lowpass_smooths_impulse_and_preserves_mean():
    """box filter of a unit impulse spreads it over 3x3; unknown kernel raises"""
    plane = np.zeros((9, 9))
    plane[4, 4] = 9.0
    out = lowpass_chroma(plane, "box")
    assert np.allclose(out[3:6, 3:6], 1.0)
    assert out.sum() == pytest.approx(9.0)
    with pytest.raises(ValueError):
        lowpass_chroma(plane, "median")
