# OWNER: Gopal
"""Tests for lib.format."""

import dataclasses

import pytest

from lib.format import (
    HEADER_SIZE,
    MAGIC,
    ColorMode,
    GuHeader,
    GuQuantMode,
    block_grid,
    pack_header,
    plane_sizes,
    unpack_header,
)

HEADER = GuHeader(
    width=61,
    height=45,
    color_mode=ColorMode.YCBCR_420,
    quant_mode=GuQuantMode.ADAPTIVE,
    quality=75,
    n_scales=16,
    scale_min=0.5,
    scale_max=4.0,
    edge_cutoff=28,
)


def test_header_roundtrip():
    data = pack_header(HEADER)
    assert len(data) == HEADER_SIZE
    assert data.startswith(MAGIC)
    header, n = unpack_header(data + b"extra")
    assert header == HEADER and n == HEADER_SIZE
    assert isinstance(header.color_mode, ColorMode)
    assert isinstance(header.quant_mode, GuQuantMode)


def test_bad_magic_raises():
    data = b"XX01" + pack_header(HEADER)[4:]
    with pytest.raises(ValueError, match="magic"):
        unpack_header(data)


def test_bad_version_raises():
    data = bytearray(pack_header(HEADER))
    data[4] = 99
    with pytest.raises(ValueError, match="version"):
        unpack_header(bytes(data))


def test_bad_enum_raises():
    data = bytearray(pack_header(HEADER))
    data[13] = 7  # color_mode byte
    with pytest.raises(ValueError):
        unpack_header(bytes(data))


def test_truncated_header_raises():
    with pytest.raises(EOFError):
        unpack_header(pack_header(HEADER)[:-1])


@pytest.mark.parametrize(
    "field, value",
    [("width", 0), ("quality", 0), ("quality", 101), ("n_scales", 1), ("edge_cutoff", 65),
     ("scale_min", 0.0), ("scale_max", 0.25)],
)  # fmt: skip
def test_pack_rejects_invalid(field, value):
    with pytest.raises(ValueError):
        pack_header(dataclasses.replace(HEADER, **{field: value}))


def test_plane_sizes_and_grid():
    assert plane_sizes(HEADER) == [(45, 61), (23, 31), (23, 31)]
    assert plane_sizes(dataclasses.replace(HEADER, color_mode=ColorMode.GRAY)) == [(45, 61)]
    assert (
        plane_sizes(dataclasses.replace(HEADER, color_mode=ColorMode.YCBCR_444)) == [(45, 61)] * 3
    )
    assert block_grid(45, 61) == (6, 8)
    assert block_grid(8, 16) == (1, 2)
