# OWNER: Gopal
"""Tests for encoder.entropy."""

import numpy as np
import pytest

from encoder.entropy import (
    AC_CHROMA_BITS,
    AC_CHROMA_VALUES,
    AC_LUMA_BITS,
    AC_LUMA_VALUES,
    build_huffman_codes,
    decode_plane,
    encode_plane,
    rle_ac,
    size_category,
)

AC_SYMBOLS = {0x00, 0xF0} | {(r << 4) | s for r in range(16) for s in range(1, 11)}


@pytest.mark.parametrize(
    "bits, vals", [(AC_LUMA_BITS, AC_LUMA_VALUES), (AC_CHROMA_BITS, AC_CHROMA_VALUES)]
)
def test_annex_k_ac_tables_complete(bits, vals):
    assert sum(bits) == len(vals) == 162
    assert set(vals) == AC_SYMBOLS
    codes = build_huffman_codes(bits, vals)
    # prefix-free: no code is a prefix of another
    as_str = sorted(format(c, f"0{n}b") for c, n in codes.values())
    assert all(not b.startswith(a) for a, b in zip(as_str, as_str[1:], strict=False))
    assert max(n for _, n in codes.values()) == 16


def test_size_category_values():
    assert size_category(0) == (0, 0)
    assert size_category(1) == (1, 1)
    assert size_category(-1) == (1, 0)
    assert size_category(-3) == (2, 0)
    assert size_category(3) == (2, 3)
    assert size_category(255)[0] == 8
    assert size_category(-1024)[0] == 11


def test_rle_ac():
    zz = np.zeros(64, int)
    assert rle_ac(zz) == [(0, 0)]
    zz[1], zz[5] = 3, -2
    assert rle_ac(zz) == [(0, 3), (3, -2), (0, 0)]
    zz = np.zeros(64, int)
    zz[40] = 1  # 39 zeros before it: ZRL, ZRL, run 7
    assert rle_ac(zz) == [(15, 0), (15, 0), (7, 1), (0, 0)]
    zz[63] = 5  # last coefficient set: 22 zeros -> ZRL + run 6, and no EOB
    assert rle_ac(zz) == [(15, 0), (15, 0), (7, 1), (15, 0), (6, 5)]


def _random_plane(rng, nby, nbx, density=0.15, scale=30):
    q = rng.normal(0, scale, (nby, nbx, 8, 8)).round().astype(np.int32)
    q[rng.random(q.shape) > density] = 0
    q[..., 0, 0] = rng.integers(-1024, 1017, (nby, nbx))
    return q


@pytest.mark.parametrize("is_luma", [True, False])
def test_encode_decode_plane_roundtrip(is_luma):
    q = _random_plane(np.random.default_rng(3), 5, 7)
    out = decode_plane(encode_plane(q, is_luma), 5, 7, is_luma)
    np.testing.assert_array_equal(out, q)


def test_all_zero_plane():
    q = np.zeros((2, 2, 8, 8), np.int32)
    data = encode_plane(q, True)
    assert len(data) == 3  # 4 x (luma DC cat 0 '00' + EOB '1010') = 24 bits
    np.testing.assert_array_equal(decode_plane(data, 2, 2, True), q)


def test_long_zero_runs_zrl_and_full_block():
    q = np.zeros((1, 3, 8, 8), np.int32)
    q[0, 0, 7, 7] = 7  # only last coefficient: ZRL x3 + run 14, no EOB
    q[0, 1, 4, 4] = -1
    q[0, 2] = np.arange(1, 65).reshape(8, 8)  # dense block
    np.testing.assert_array_equal(decode_plane(encode_plane(q, True), 1, 3, True), q)


def test_extreme_values():
    q = np.zeros((1, 2, 8, 8), np.int32)
    q[0, 0, 0, 0], q[0, 1, 0, 0] = 1016, -1024  # DC diff -2040 (category 11)
    q[0, 0, 0, 1], q[0, 1, 3, 2] = 1023, -1023
    np.testing.assert_array_equal(decode_plane(encode_plane(q, False), 1, 2, False), q)


def test_out_of_range_raises():
    q = np.zeros((1, 1, 8, 8), np.int32)
    q[0, 0, 0, 1] = 1024
    with pytest.raises(ValueError):
        encode_plane(q, True)
    with pytest.raises(ValueError):
        encode_plane(np.zeros((1, 1, 8, 8)), True)  # float dtype


def test_truncated_raises():
    q = _random_plane(np.random.default_rng(4), 3, 3)
    data = encode_plane(q, True)
    for cut in range(len(data)):
        with pytest.raises((EOFError, ValueError)):
            decode_plane(data[:cut], 3, 3, True)


def test_trailing_garbage_raises():
    q = _random_plane(np.random.default_rng(5), 2, 2)
    with pytest.raises(ValueError):
        decode_plane(encode_plane(q, True) + b"\x00", 2, 2, True)


def test_wrong_grid_raises():
    q = _random_plane(np.random.default_rng(6), 2, 2)
    data = encode_plane(q, True)
    with pytest.raises((EOFError, ValueError)):
        decode_plane(data, 2, 3, True)
    with pytest.raises(ValueError):
        decode_plane(data, 1, 2, True)
