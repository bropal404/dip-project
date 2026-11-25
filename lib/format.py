# OWNER: Gopal
"""The .gu file format contract (header layout and constants).

This file is the agreement between encoder (Ujjwal) and decoder (Gopal).
FROZEN: change it only after both agree, and bump VERSION when you do.
The decoder takes every codec parameter from this header, never from its own config.

Layout (all multi-byte integers big-endian):

    HEADER
      magic         4B   b"GU01"
      version       u8
      width         u32  original image width  (before padding)
      height        u32  original image height (before padding)
      color_mode    u8   ColorMode
      quant_mode    u8   GuQuantMode
      quality       u8   1..100
      n_scales      u8   size of the log-spaced scale table
      scale_min     f32
      scale_max     f32
      edge_cutoff   u8   zig-zag index where EdgeText scaling stops (0..64)
      flags         u8   (v2 only) bit0 FLAG_CONTEXT_SIDE_INFO, bit1 FLAG_DIRECTIONAL,
                         bit2 FLAG_BILEVEL
      direction_band u8  (v2 only) DCT rows/cols kept unscaled for directional EdgeText (0..7)
    SIDE INFO
      length        u32  bytes (0 when quant_mode == FIXED)
      data               see lib/sideinfo.py
    PAYLOAD (one entry per plane: Y, or Y, Cb, Cr)
      length        u32  bytes
      data               Huffman-coded coefficients, see encoder/entropy.py
    BILEVEL (only when FLAG_BILEVEL is set)
      length        u32  bytes
      data               arithmetic-coded block modes, levels and masks, see lib/bilevel.py

Post-processing (deblocking, bilateral) is NOT stored; it is chosen at decode time.

Versions:
  1  original layout (no flags / direction_band). Still readable: flags = 0, band = 1.
  2  adds flags and direction_band (2026-11-25, agreed by both owners). Always written.
"""

from __future__ import annotations

import math
import struct
from dataclasses import dataclass
from enum import IntEnum
from typing import Final

MAGIC: Final[bytes] = b"GU01"
VERSION: Final[int] = 2
SUPPORTED_VERSIONS: Final[tuple[int, ...]] = (1, 2)

# Header flag bits (v2).
FLAG_CONTEXT_SIDE_INFO: Final[int] = 0x01  # side info is arithmetic-coded (lib/sideinfo.py)
FLAG_DIRECTIONAL: Final[int] = 0x02  # EdgeText blocks carry a direction (encoder/quantization)
FLAG_BILEVEL: Final[int] = 0x04  # some luma blocks use the bi-level mode (lib/bilevel.py)
_KNOWN_FLAGS: Final[int] = FLAG_CONTEXT_SIDE_INFO | FLAG_DIRECTIONAL | FLAG_BILEVEL

# magic, version, width, height, color_mode, quant_mode, quality, n_scales,
# scale_min, scale_max, edge_cutoff
_HEADER_V1 = struct.Struct(">4sBIIBBBBffB")
# ... + flags, direction_band
_HEADER = struct.Struct(">4sBIIBBBBffBBB")
HEADER_SIZE: Final[int] = _HEADER.size
HEADER_SIZE_V1: Final[int] = _HEADER_V1.size
# u32 big-endian length prefix used for the SIDE INFO section and each plane payload.
LENGTH = struct.Struct(">I")


class ColorMode(IntEnum):
    GRAY = 0
    YCBCR_420 = 1
    YCBCR_444 = 2


class GuQuantMode(IntEnum):
    """Quantization mode as stored in the file (post-processing is not a file property)."""

    FIXED = 0
    ACTIVITY_ONLY = 1
    ADAPTIVE = 2


@dataclass(frozen=True)
class GuHeader:
    width: int
    height: int
    color_mode: ColorMode
    quant_mode: GuQuantMode
    quality: int
    n_scales: int
    scale_min: float
    scale_max: float
    edge_cutoff: int
    flags: int = 0
    direction_band: int = 1


def _validate(h: GuHeader) -> None:
    if not (1 <= h.width < 2**32 and 1 <= h.height < 2**32):
        raise ValueError(f"invalid image size {h.width}x{h.height}")
    ColorMode(h.color_mode)
    GuQuantMode(h.quant_mode)
    if not (1 <= h.quality <= 100):
        raise ValueError(f"quality must be in [1, 100], got {h.quality}")
    if not (2 <= h.n_scales <= 255):
        raise ValueError(f"n_scales must be in [2, 255], got {h.n_scales}")
    if not (math.isfinite(h.scale_min) and math.isfinite(h.scale_max)):
        raise ValueError("scale_min / scale_max must be finite")
    if not (0.0 < h.scale_min <= h.scale_max):
        raise ValueError("require 0 < scale_min <= scale_max")
    if not (0 <= h.edge_cutoff <= 64):
        raise ValueError(f"edge_cutoff must be in [0, 64], got {h.edge_cutoff}")
    if not (0 <= h.flags <= 0xFF) or h.flags & ~_KNOWN_FLAGS:
        raise ValueError(f"unknown header flags {h.flags:#04x}")
    if not (0 <= h.direction_band <= 7):
        raise ValueError(f"direction_band must be in [0, 7], got {h.direction_band}")


def pack_header(header: GuHeader) -> bytes:
    """
    Input:  header - GuHeader with validated fields.
    Output: bytes for the HEADER section (magic .. direction_band), always VERSION 2.
            Raise ValueError on out-of-range fields.
            scale_min / scale_max are stored as f32; use f32-exact values (e.g. 0.5, 4.0)
            so encoder and decoder build identical scale tables.
    """
    _validate(header)
    return _HEADER.pack(
        MAGIC,
        VERSION,
        header.width,
        header.height,
        int(header.color_mode),
        int(header.quant_mode),
        header.quality,
        header.n_scales,
        header.scale_min,
        header.scale_max,
        header.edge_cutoff,
        header.flags,
        header.direction_band,
    )


def unpack_header(data: bytes) -> tuple[GuHeader, int]:
    """
    Input:  data - bytes starting at the beginning of a .gu file.
    Output: (header, n_bytes_consumed).
            Raise ValueError on bad magic / unsupported version / invalid fields,
            EOFError if data is shorter than the header.
    """
    if len(data) < 5:
        raise EOFError(f"header needs at least 5 bytes, got {len(data)}")
    if data[:4] != MAGIC:
        raise ValueError(f"bad magic {bytes(data[:4])!r}, expected {MAGIC!r}")
    version = data[4]
    if version not in SUPPORTED_VERSIONS:
        raise ValueError(f"unsupported .gu version {version}")
    layout = _HEADER_V1 if version == 1 else _HEADER
    if len(data) < layout.size:
        raise EOFError(f"header needs {layout.size} bytes, got {len(data)}")
    fields = layout.unpack_from(data, 0)
    _, _, width, height, color, quant, quality, n_scales, smin, smax, cutoff = fields[:11]
    flags, band = (0, 1) if version == 1 else fields[11:]
    try:
        color_mode, quant_mode = ColorMode(color), GuQuantMode(quant)
    except ValueError as exc:
        raise ValueError(f"invalid header enum: {exc}") from exc
    header = GuHeader(
        width=width,
        height=height,
        color_mode=color_mode,
        quant_mode=quant_mode,
        quality=quality,
        n_scales=n_scales,
        scale_min=smin,
        scale_max=smax,
        edge_cutoff=cutoff,
        flags=flags,
        direction_band=band,
    )
    _validate(header)
    return header, layout.size


def block_grid(height: int, width: int, block: int = 8) -> tuple[int, int]:
    """
    Input:  plane height, width (unpadded).
    Output: (n_blocks_y, n_blocks_x) = (ceil(height / block), ceil(width / block)).
    """
    return -(-height // block), -(-width // block)


def plane_sizes(header: GuHeader) -> list[tuple[int, int]]:
    """
    Input:  header.
    Output: unpadded (height, width) of each coded plane, in payload order:
              GRAY      -> [Y]
              YCBCR_420 -> [Y, Cb, Cr] with chroma (ceil(H/2), ceil(W/2))
              YCBCR_444 -> [Y, Cb, Cr] all (H, W)
            The encoder must pad each plane to these sizes' block grid (block_grid).
    """
    h, w = header.height, header.width
    if header.color_mode == ColorMode.GRAY:
        return [(h, w)]
    if header.color_mode == ColorMode.YCBCR_420:
        c = (-(-h // 2), -(-w // 2))
        return [(h, w), c, c]
    return [(h, w), (h, w), (h, w)]
