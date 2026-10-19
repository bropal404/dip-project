# OWNER: Ujjwal
"""Assemble a .gu byte stream (layout defined in lib/format.py)."""

from __future__ import annotations

from lib.format import GuHeader


def write_gu(header: GuHeader, side_info: bytes, plane_payloads: list[bytes]) -> bytes:
    """
    Input:  header         - GuHeader.
            side_info      - bytes from lib.sideinfo.pack_side_info (b"" for FIXED mode).
            plane_payloads - [Y] or [Y, Cb, Cr] bytes from encoder.entropy.encode_plane.
    Output: full file bytes: pack_header(header) + u32 len + side_info
            + for each plane (u32 len + payload).
    """
    raise NotImplementedError
