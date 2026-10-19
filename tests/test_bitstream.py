# OWNER: Gopal
"""Tests for decoder.bitstream."""

import pytest


def test_parse_valid_stream():
    """hand-built stream parses into header/side info/payloads"""
    pytest.skip("not implemented")


def test_truncated_stream_raises():
    """every truncation point raises GuFormatError"""
    pytest.skip("not implemented")


def test_trailing_garbage_raises():
    """extra bytes raise GuFormatError"""
    pytest.skip("not implemented")
