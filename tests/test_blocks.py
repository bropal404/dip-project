# OWNER: Ujjwal
"""Tests for encoder.blocks."""

import numpy as np
import pytest

from encoder.blocks import crop, merge_blocks, pad_to_multiple, split_blocks


def test_pad_non_multiple():
    """(13, 21) -> (16, 24) with edge replication"""
    plane = np.random.default_rng(2).random((13, 21))
    out = pad_to_multiple(plane)
    assert out.shape == (16, 24)
    assert np.array_equal(out[:13, :21], plane)
    assert np.array_equal(out[13:, :21], np.repeat(plane[-1:, :], 3, axis=0))
    assert np.array_equal(out[:, 21:], np.repeat(out[:, 20:21], 3, axis=1))


def test_pad_exact_multiple_unchanged():
    """already-aligned plane is returned with the same values"""
    plane = np.ones((16, 8))
    assert np.array_equal(pad_to_multiple(plane), plane)


def test_split_merge_roundtrip():
    """merge_blocks(split_blocks(x)) == x"""
    plane = np.random.default_rng(3).random((16, 24))
    blocks = split_blocks(plane)
    assert blocks.shape == (2, 3, 8, 8)
    assert np.array_equal(blocks[1, 2], plane[8:16, 16:24])
    assert np.array_equal(merge_blocks(blocks), plane)


def test_crop_restores_size():
    """crop(pad(x)) == x"""
    plane = np.random.default_rng(4).random((13, 21))
    assert np.array_equal(crop(pad_to_multiple(plane), 13, 21), plane)
    rgb = np.zeros((16, 24, 3))
    assert crop(rgb, 13, 21).shape == (13, 21, 3)


def test_crop_rejects_larger_target():
    """cropping to a bigger size raises"""
    with pytest.raises(ValueError):
        crop(np.zeros((8, 8)), 9, 8)


def test_split_rejects_bad_shape():
    """ValueError on (10, 16)"""
    with pytest.raises(ValueError):
        split_blocks(np.zeros((10, 16)))
