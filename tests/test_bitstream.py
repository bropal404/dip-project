# OWNER: Gopal
"""Tests for decoder.bitstream."""

import dataclasses

import pytest

from decoder.bitstream import GuFormatError, parse_gu
from lib.format import LENGTH, ColorMode, GuHeader, GuQuantMode, pack_header

HEADER = GuHeader(
    width=16,
    height=8,
    color_mode=ColorMode.YCBCR_420,
    quant_mode=GuQuantMode.ADAPTIVE,
    quality=50,
    n_scales=16,
    scale_min=0.5,
    scale_max=4.0,
    edge_cutoff=28,
)


def _stream(header=HEADER, side=b"\x12\x34", planes=(b"YY", b"B", b"RRR")):
    out = pack_header(header) + LENGTH.pack(len(side)) + side
    for p in planes:
        out += LENGTH.pack(len(p)) + p
    return out


def test_parse_valid_stream():
    parsed = parse_gu(_stream())
    assert parsed.header == HEADER
    assert parsed.side_info == b"\x12\x34"
    assert parsed.plane_payloads == [b"YY", b"B", b"RRR"]


def test_parse_gray_fixed():
    h = dataclasses.replace(HEADER, color_mode=ColorMode.GRAY, quant_mode=GuQuantMode.FIXED)
    parsed = parse_gu(_stream(h, side=b"", planes=(b"Y",)))
    assert parsed.plane_payloads == [b"Y"] and parsed.side_info == b""


def test_truncated_stream_raises():
    data = _stream()
    for cut in range(len(data)):
        with pytest.raises(GuFormatError):
            parse_gu(data[:cut])


def test_trailing_garbage_raises():
    with pytest.raises(GuFormatError, match="trailing"):
        parse_gu(_stream() + b"\x00")


def test_wrong_plane_count_raises():
    with pytest.raises(GuFormatError):
        parse_gu(_stream(planes=(b"Y", b"B")))


def test_side_info_rules():
    fixed = dataclasses.replace(HEADER, quant_mode=GuQuantMode.FIXED)
    with pytest.raises(GuFormatError, match="FIXED"):
        parse_gu(_stream(fixed))
    with pytest.raises(GuFormatError, match="missing side info"):
        parse_gu(_stream(side=b""))


def test_bad_magic_is_format_error():
    with pytest.raises(GuFormatError):
        parse_gu(b"JPEG" + _stream()[4:])
