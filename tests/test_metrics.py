# OWNER: Gopal
"""Tests for evaluation.metrics."""

import numpy as np
import pytest

from evaluation.metrics import blocking_metric, bpp, psnr, side_info_fraction, ssim


def test_psnr_identical_inf():
    x = np.random.default_rng(0).integers(0, 256, (8, 8, 3))
    assert psnr(x, x) == float("inf")


def test_psnr_known_value():
    a = np.zeros((4, 4))
    assert psnr(a, a + 1.0) == pytest.approx(20 * np.log10(255.0))
    with pytest.raises(ValueError):
        psnr(a, np.zeros((4, 5)))


def test_ssim_identical_is_one():
    x = np.random.default_rng(1).integers(0, 256, (16, 16, 3)).astype(np.uint8)
    value = ssim(x, x)
    if value is None:
        pytest.skip("scikit-image not available")
    assert value == pytest.approx(1.0)


def test_bpp_value():
    assert bpp(1000, 80, 100) == pytest.approx(1.0)
    with pytest.raises(ValueError):
        bpp(10, 0, 5)


def test_blocking_zero_for_constant():
    assert blocking_metric(np.full((32, 32), 7.0)) == 0.0


def test_blocking_detects_blocks():
    by, bx = np.indices((4, 4))
    img = np.repeat(np.repeat(10.0 * ((by + bx) % 2), 8, 0), 8, 1)
    assert blocking_metric(img) == pytest.approx(10.0)


def test_side_info_fraction():
    assert side_info_fraction(25, 100) == pytest.approx(0.25)
    assert side_info_fraction(0, 10) == 0.0
    with pytest.raises(ValueError):
        side_info_fraction(1, 0)
    with pytest.raises(ValueError):
        side_info_fraction(11, 10)
