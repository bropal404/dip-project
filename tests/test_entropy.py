# OWNER: Gopal
"""Tests for encoder.entropy."""

import pytest


def test_size_category_values():
    """0->0, 1->1, -1->1, 255->8, -1024->11"""
    pytest.skip("not implemented")


def test_encode_decode_plane_roundtrip():
    """random sparse coefficients survive encode -> decode"""
    pytest.skip("not implemented")


def test_all_zero_plane():
    """all-zero plane round-trips (EOB only)"""
    pytest.skip("not implemented")


def test_long_zero_runs_zrl():
    """runs > 15 zeros use ZRL and round-trip"""
    pytest.skip("not implemented")
