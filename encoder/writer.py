# OWNER: Ujjwal
"""Assemble a .gu byte stream (layout defined in lib/format.py)."""

from __future__ import annotations

import struct

from lib.format import FLAG_BILEVEL, ColorMode, GuHeader, GuQuantMode, pack_header

_U32_MAX = 0xFFFFFFFF


def _section(data: bytes) -> bytes:
    if len(data) > _U32_MAX:
        raise ValueError("section too large for a u32 length prefix")
    return struct.pack(">I", len(data)) + data


def write_gu(
    header: GuHeader,
    side_info: bytes,
    plane_payloads: list[bytes],
    bilevel: bytes | None = None,
) -> bytes:
    """
    Input:  header         - GuHeader.
            side_info      - bytes from lib.sideinfo.pack_side_info (b"" for FIXED mode).
            plane_payloads - [Y] or [Y, Cb, Cr] bytes from encoder.entropy.encode_plane.
    Output: full file bytes: pack_header(header) + u32 len + side_info
            + for each plane (u32 len + payload)
            + (u32 len + bilevel) iff header.flags has FLAG_BILEVEL.
            Raise ValueError if the plane count does not match header.color_mode, or if
            side_info is non-empty for FIXED mode.
    """
    expected_planes = 1 if header.color_mode == ColorMode.GRAY else 3
    if len(plane_payloads) != expected_planes:
        raise ValueError(
            f"color mode {header.color_mode.name} needs {expected_planes} plane payload(s), "
            f"got {len(plane_payloads)}"
        )
    if header.quant_mode == GuQuantMode.FIXED and side_info:
        raise ValueError("FIXED mode must not carry side information")
    has_bilevel = bool(header.flags & FLAG_BILEVEL)
    if has_bilevel != (bilevel is not None):
        raise ValueError("a BILEVEL section must be given iff the header has FLAG_BILEVEL")
    parts = [pack_header(header), _section(side_info)]
    parts.extend(_section(p) for p in plane_payloads)
    if has_bilevel:
        parts.append(_section(bilevel))
    return b"".join(parts)
