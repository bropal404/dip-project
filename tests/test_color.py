# OWNER: Ujjwal
"""Tests for encoder.color."""

import pytest


def test_ycbcr_roundtrip():
    """random RGB -> YCbCr -> RGB matches within 1e-9"""
    pytest.skip("not implemented")


def test_known_values():
    """pure white/black/red map to the BT.601 reference values"""
    pytest.skip("not implemented")


def test_subsample_odd_dims():
    """(7, 9) plane -> (4, 5)"""
    pytest.skip("not implemented")


def test_lowpass_constant_plane_unchanged():
    """constant plane stays constant"""
    pytest.skip("not implemented")
