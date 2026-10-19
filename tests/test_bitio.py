# OWNER: Gopal
"""Tests for lib.bitio."""

import pytest


def test_write_read_roundtrip():
    """mixed-width values survive BitWriter -> BitReader"""
    pytest.skip("not implemented")


def test_padding_is_ones():
    """partial final byte padded with 1-bits"""
    pytest.skip("not implemented")


def test_read_past_end_raises():
    """EOFError when reading past the end"""
    pytest.skip("not implemented")
