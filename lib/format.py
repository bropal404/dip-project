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
    SIDE INFO
      length        u32  bytes (0 when quant_mode == FIXED)
      data               see lib/sideinfo.py
    PAYLOAD (one entry per plane: Y, or Y, Cb, Cr)
      length        u32  bytes
      data               Huffman-coded coefficients, see encoder/entropy.py

Post-processing (deblocking, bilateral) is NOT stored; it is chosen at decode time.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum
from typing import Final

MAGIC: Final[bytes] = b"GU01"
VERSION: Final[int] = 1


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


def pack_header(header: GuHeader) -> bytes:
    """
    Input:  header - GuHeader with validated fields.
    Output: bytes for the HEADER section (magic .. edge_cutoff), exactly as laid out above.
            Raise ValueError on out-of-range fields.
    """
    raise NotImplementedError


def unpack_header(data: bytes) -> tuple[GuHeader, int]:
    """
    Input:  data - bytes starting at the beginning of a .gu file.
    Output: (header, n_bytes_consumed).
            Raise ValueError on bad magic / unsupported version / invalid fields,
            EOFError if data is shorter than the header.
    """
    raise NotImplementedError
