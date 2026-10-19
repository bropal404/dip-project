# OWNER: Gopal
"""Tests for lib.format."""

import pytest


def test_header_roundtrip():
    """pack_header -> unpack_header returns equal header"""
    pytest.skip("not implemented")


def test_bad_magic_raises():
    """ValueError on wrong magic"""
    pytest.skip("not implemented")


def test_truncated_header_raises():
    """EOFError on short data"""
    pytest.skip("not implemented")
