# OWNER: Gopal
"""Tests for lib.bitio."""

import numpy as np
import pytest

from lib.bitio import BitReader, BitWriter


def test_write_read_roundtrip():
    rng = np.random.default_rng(1)
    widths = rng.integers(0, 33, 500)
    values = [int(rng.integers(0, 1 << int(n))) if n else 0 for n in widths]
    w = BitWriter()
    for v, n in zip(values, widths, strict=True):
        w.write(v, int(n))
    assert w.bit_length == int(widths.sum())
    r = BitReader(w.to_bytes())
    assert [r.read(int(n)) for n in widths] == values
    assert r.bits_remaining() < 8


def test_padding_is_ones():
    w = BitWriter()
    w.write(0b101, 3)
    assert w.to_bytes() == bytes([0b10111111])
    assert w.to_bytes() == w.to_bytes()  # idempotent


def test_byte_aligned_has_no_padding():
    w = BitWriter()
    w.write(0xABCD, 16)
    assert w.to_bytes() == b"\xab\xcd"


def test_read_past_end_raises():
    r = BitReader(b"\x00")
    r.read(5)
    with pytest.raises(EOFError):
        r.read(4)


def test_value_too_wide_raises():
    with pytest.raises(ValueError):
        BitWriter().write(4, 2)
    with pytest.raises(ValueError):
        BitWriter().write(-1, 3)
    with pytest.raises(ValueError):
        BitWriter().write(0, 33)


def test_peek_pads_with_ones_and_skip():
    r = BitReader(b"\x0f")
    assert r.peek(4) == 0
    assert r.peek(12) == 0x0FF  # 00001111 + 1111 padding
    r.skip(4)
    assert r.read(4) == 0xF
    with pytest.raises(EOFError):
        r.skip(1)
