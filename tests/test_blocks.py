# OWNER: Ujjwal
"""Tests for encoder.blocks."""

import pytest


def test_pad_non_multiple():
    """(13, 21) -> (16, 24) with edge replication"""
    pytest.skip("not implemented")


def test_split_merge_roundtrip():
    """merge_blocks(split_blocks(x)) == x"""
    pytest.skip("not implemented")


def test_crop_restores_size():
    """crop(pad(x)) == x"""
    pytest.skip("not implemented")


def test_split_rejects_bad_shape():
    """ValueError on (10, 16)"""
    pytest.skip("not implemented")
