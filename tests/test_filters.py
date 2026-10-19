# OWNER: Gopal
"""Tests for decoder.filters."""

import pytest


def test_deblock_reduces_small_steps():
    """blocky synthetic image: blocking metric decreases"""
    pytest.skip("not implemented")


def test_deblock_keeps_real_edges():
    """large step at a boundary is preserved"""
    pytest.skip("not implemented")


def test_bilateral_only_texture():
    """Flat/EdgeText block pixels are unchanged"""
    pytest.skip("not implemented")
