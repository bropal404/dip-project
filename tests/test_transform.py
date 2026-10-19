# OWNER: Gopal
"""Tests for encoder.transform."""

import pytest


def test_dct_idct_roundtrip():
    """random blocks -> DCT -> IDCT within 1e-10"""
    pytest.skip("not implemented")


def test_constant_block_dc_only():
    """constant block -> only DC non-zero"""
    pytest.skip("not implemented")


def test_zigzag_roundtrip():
    """inverse_zigzag(zigzag(x)) == x"""
    pytest.skip("not implemented")
