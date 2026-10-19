# OWNER: Ujjwal
"""Tests for encoder.io."""

import pytest


def test_load_png_rgba_composites_alpha():
    """RGBA PNG -> (H, W, 3) uint8, transparent pixels become white"""
    pytest.skip("not implemented")


def test_load_grayscale_replicates_channels():
    """L-mode image -> 3 identical channels"""
    pytest.skip("not implemented")


def test_to_bmp_roundtrip():
    """to_bmp then load_image returns identical pixels"""
    pytest.skip("not implemented")
