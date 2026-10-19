# OWNER: Gopal
"""Tests for encoder.transform."""

import numpy as np
import pytest

from encoder.transform import dct2_blocks, idct2_blocks, inverse_zigzag, zigzag
from lib.config import ZIG_ZAG_ORDER


def test_dct_idct_roundtrip():
    x = np.random.default_rng(0).uniform(-128, 127, (3, 5, 8, 8))
    np.testing.assert_allclose(idct2_blocks(dct2_blocks(x)), x, atol=1e-10)


def test_constant_block_dc_only():
    c = dct2_blocks(np.full((8, 8), 10.0))
    assert c[0, 0] == pytest.approx(80.0)  # orthonormal: 8 * mean
    c[0, 0] = 0
    np.testing.assert_allclose(c, 0, atol=1e-12)


def test_orthonormal_energy():
    x = np.random.default_rng(1).normal(size=(8, 8))
    assert np.sum(dct2_blocks(x) ** 2) == pytest.approx(np.sum(x**2))


def test_zigzag_roundtrip():
    x = np.arange(2 * 64).reshape(2, 8, 8)
    np.testing.assert_array_equal(inverse_zigzag(zigzag(x)), x)


def test_zigzag_order():
    b = np.arange(64).reshape(8, 8)
    expected = [b[r, c] for r, c in ZIG_ZAG_ORDER]
    np.testing.assert_array_equal(zigzag(b), expected)
    assert list(zigzag(b)[:6]) == [0, 1, 8, 16, 9, 2]


def test_bad_shapes_raise():
    with pytest.raises(ValueError):
        dct2_blocks(np.zeros((4, 4)))
    with pytest.raises(ValueError):
        inverse_zigzag(np.zeros(63))
