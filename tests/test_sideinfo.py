# OWNER: Ujjwal
"""Tests for lib.sideinfo."""

import numpy as np
import pytest

from lib.sideinfo import index_to_scale, pack_side_info, scale_table, unpack_side_info


def test_scale_table_log_spaced():
    """endpoints match and ratios are constant"""
    table = scale_table(16, 0.5, 4.0)
    assert table[0] == 0.5 and table[-1] == 4.0
    ratios = table[1:] / table[:-1]
    assert np.allclose(ratios, ratios[0])
    with pytest.raises(ValueError):
        scale_table(16, 0.0, 4.0)


def test_index_to_scale():
    """indices look up table entries; out-of-range raises"""
    table = scale_table(16, 0.5, 4.0)
    assert np.array_equal(index_to_scale(np.array([[0, 15]]), table), [[0.5, 4.0]])
    with pytest.raises(ValueError):
        index_to_scale(np.array([[16]]), table)


@pytest.mark.parametrize("n_scales", [2, 5, 16, 256])
def test_pack_unpack_roundtrip(n_scales):
    """random class_map/scale_idx survive pack -> unpack"""
    rng = np.random.default_rng(6)
    class_map = rng.integers(0, 3, (5, 7)).astype(np.uint8)
    scale_idx = rng.integers(0, n_scales, (5, 7)).astype(np.uint8)
    data = pack_side_info(class_map, scale_idx, n_scales)
    c, s = unpack_side_info(data, 5, 7, n_scales)
    assert np.array_equal(c, class_map) and np.array_equal(s, scale_idx)


def test_packed_size_and_padding():
    """16 scales -> 6 bits/block; last byte padded with 1-bits"""
    class_map = np.zeros((1, 3), dtype=np.uint8)
    scale_idx = np.zeros((1, 3), dtype=np.uint8)
    data = pack_side_info(class_map, scale_idx, 16)
    assert len(data) == 3  # 18 bits -> 3 bytes
    assert data == bytes([0, 0, 0b00111111])


def test_unpack_truncated_raises():
    """ValueError on short data"""
    data = pack_side_info(np.zeros((2, 2), np.uint8), np.zeros((2, 2), np.uint8), 16)
    with pytest.raises(ValueError):
        unpack_side_info(data[:-1], 2, 2, 16)
    with pytest.raises(ValueError):
        unpack_side_info(data + b"\x00", 2, 2, 16)


def test_unpack_invalid_values_raise():
    """class code 3 and out-of-range scale index are rejected"""
    with pytest.raises(ValueError):
        unpack_side_info(bytes([0b11000000]), 1, 1, 16)  # class 3
    with pytest.raises(ValueError):
        unpack_side_info(bytes([0b00111111]), 1, 1, 5)  # 3-bit index 7 >= 5


def test_pack_rejects_bad_input():
    """bad class code / scale index / shapes raise ValueError"""
    ok = np.zeros((2, 2), np.uint8)
    with pytest.raises(ValueError):
        pack_side_info(ok + 3, ok, 16)
    with pytest.raises(ValueError):
        pack_side_info(ok, ok + 16, 16)
    with pytest.raises(ValueError):
        pack_side_info(ok, np.zeros((2, 3), np.uint8), 16)
