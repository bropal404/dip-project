# OWNER: Gopal
"""Tests for decoder.pipeline."""

import pytest


def test_roundtrip_dimensions():
    """odd-sized image -> encode -> decode keeps (H, W, 3)"""
    pytest.skip("not implemented")


def test_roundtrip_all_modes():
    """fixed / activity_only / adaptive all decode with PSNR > 25 dB at q=75"""
    pytest.skip("not implemented")


def test_constant_image():
    """constant image decodes almost exactly"""
    pytest.skip("not implemented")


def test_deterministic():
    """encoding the same image twice gives identical bytes"""
    pytest.skip("not implemented")
