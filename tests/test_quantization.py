# OWNER: Gopal
"""Tests for encoder.quantization."""

import dataclasses

import numpy as np
import pytest

from encoder.quantization import (
    block_qmatrix,
    build_qmatrices,
    chroma_qmatrix,
    dequantize,
    low_mid_mask,
    quality_scaled_matrix,
    quantize,
)
from lib.config import JPEG_CHROMINANCE_QMATRIX, JPEG_LUMINANCE_QMATRIX, ZIG_ZAG_ORDER
from lib.format import ColorMode, GuHeader, GuQuantMode

HEADER = GuHeader(
    width=20,
    height=12,
    color_mode=ColorMode.YCBCR_420,
    quant_mode=GuQuantMode.ADAPTIVE,
    quality=50,
    n_scales=16,
    scale_min=0.5,
    scale_max=4.0,
    edge_cutoff=28,
)
FLAT, EDGE, TEXTURE = 0, 1, 2


def test_quality_50_is_base():
    np.testing.assert_array_equal(
        quality_scaled_matrix(JPEG_LUMINANCE_QMATRIX, 50), JPEG_LUMINANCE_QMATRIX
    )
    np.testing.assert_array_equal(chroma_qmatrix(50), JPEG_CHROMINANCE_QMATRIX)


def test_quality_extremes_and_monotone():
    assert np.all(quality_scaled_matrix(JPEG_LUMINANCE_QMATRIX, 100) == 1)
    q = [quality_scaled_matrix(JPEG_LUMINANCE_QMATRIX, k) for k in (10, 30, 50, 70, 90)]
    for a, b in zip(q, q[1:], strict=False):
        assert np.all(a >= b)
    assert quality_scaled_matrix(JPEG_LUMINANCE_QMATRIX, 1).max() == 255
    with pytest.raises(ValueError):
        quality_scaled_matrix(JPEG_LUMINANCE_QMATRIX, 0)


def test_low_mid_mask_is_zigzag():
    m = low_mid_mask(28)
    assert m.sum() == 28
    assert all(m[r, c] for r, c in ZIG_ZAG_ORDER[:28])
    assert not any(m[r, c] for r, c in ZIG_ZAG_ORDER[28:])
    # cutoff 28 = anti-diagonals u + v <= 6
    u, v = np.indices((8, 8))
    np.testing.assert_array_equal(m, u + v <= 6)
    assert low_mid_mask(0).sum() == 0 and low_mid_mask(64).all()


@pytest.mark.parametrize("mode", list(GuQuantMode))
@pytest.mark.parametrize("cls", [FLAT, EDGE, TEXTURE])
@pytest.mark.parametrize("scale", [0.5, 1.0, 2.7, 4.0])
def test_entries_positive_integer_finite(mode, cls, scale):
    qbase = quality_scaled_matrix(JPEG_LUMINANCE_QMATRIX, 95)
    q = block_qmatrix(qbase, cls, scale, dataclasses.replace(HEADER, quant_mode=mode))
    assert q.shape == (8, 8)
    assert np.all(np.isfinite(q)) and np.all(q >= 1)
    np.testing.assert_array_equal(q, np.round(q))


def test_mode_rules():
    qb = JPEG_LUMINANCE_QMATRIX
    fixed = dataclasses.replace(HEADER, quant_mode=GuQuantMode.FIXED)
    act = dataclasses.replace(HEADER, quant_mode=GuQuantMode.ACTIVITY_ONLY)
    np.testing.assert_array_equal(block_qmatrix(qb, TEXTURE, 3.0, fixed), qb)
    np.testing.assert_array_equal(block_qmatrix(qb, EDGE, 2.0, act), np.round(qb * 2.0))
    np.testing.assert_array_equal(block_qmatrix(qb, TEXTURE, 2.0, HEADER), np.round(qb * 2.0))
    np.testing.assert_array_equal(block_qmatrix(qb, FLAT, 0.5, HEADER), np.round(qb * 0.5))


def test_edgetext_high_freq_preserved():
    qb = JPEG_LUMINANCE_QMATRIX
    mask = low_mid_mask(HEADER.edge_cutoff)
    for scale in (0.5, 2.0, 4.0):
        q = block_qmatrix(qb, EDGE, scale, HEADER)
        np.testing.assert_array_equal(q[~mask], qb[~mask])
        np.testing.assert_array_equal(q[mask], np.round(qb[mask] * scale))


def test_invalid_inputs_raise():
    with pytest.raises(ValueError):
        block_qmatrix(JPEG_LUMINANCE_QMATRIX, 3, 1.0, HEADER)
    with pytest.raises(ValueError):
        block_qmatrix(JPEG_LUMINANCE_QMATRIX, FLAT, 0.0, HEADER)
    with pytest.raises(ValueError):
        block_qmatrix(JPEG_LUMINANCE_QMATRIX, FLAT, float("nan"), HEADER)


def test_build_qmatrices_fixed_shape():
    fixed = dataclasses.replace(HEADER, quant_mode=GuQuantMode.FIXED)
    q = build_qmatrices(fixed, None, None)
    assert q.shape == (2, 3, 8, 8)
    np.testing.assert_array_equal(q[1, 2], JPEG_LUMINANCE_QMATRIX)


def test_build_qmatrices_adaptive(fake_ujjwal):
    cls = np.array([[FLAT, EDGE, TEXTURE], [TEXTURE, FLAT, EDGE]], np.uint8)
    idx = np.array([[0, 15, 15], [5, 3, 0]], np.uint8)
    q = build_qmatrices(HEADER, cls, idx)
    table = fake_ujjwal.scale_table(16, 0.5, 4.0)
    assert q.shape == (2, 3, 8, 8)
    for y in range(2):
        for x in range(3):
            exp = block_qmatrix(JPEG_LUMINANCE_QMATRIX, cls[y, x], table[idx[y, x]], HEADER)
            np.testing.assert_array_equal(q[y, x], exp)


def test_build_qmatrices_validates(fake_ujjwal):
    good = np.zeros((2, 3), np.uint8)
    with pytest.raises(ValueError):
        build_qmatrices(HEADER, None, None)
    with pytest.raises(ValueError):
        build_qmatrices(HEADER, np.zeros((3, 3), np.uint8), good)
    with pytest.raises(ValueError):
        build_qmatrices(HEADER, good + 3, good)
    with pytest.raises(ValueError):
        build_qmatrices(HEADER, good, good + 16)


def test_quantize_dequantize_error_bound():
    rng = np.random.default_rng(0)
    coeffs = rng.normal(0, 200, (2, 3, 8, 8))
    q = JPEG_LUMINANCE_QMATRIX
    qc = quantize(coeffs, q)
    assert qc.dtype == np.int32
    err = np.abs(dequantize(qc, q) - coeffs)
    assert np.all(err <= q / 2 + 1e-9)
    with pytest.raises(ValueError):
        quantize(coeffs, np.zeros((8, 8)))
