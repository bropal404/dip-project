# OWNER: Gopal
"""JPEG-style entropy coding of quantized coefficients (both directions).

DC: DPCM across blocks (raster order) + Huffman(size category) + amplitude bits.
AC: zig-zag, (run, size) symbols with ZRL (15,0) and EOB (0,0) + amplitude bits.
Tables: standard JPEG Annex K (luma / chroma, DC / AC).
This is JPEG's coding scheme inside a custom .gu container, not a .jpg bitstream.
"""

from __future__ import annotations

import numpy as np


def size_category(value: int) -> tuple[int, int]:
    """
    Input:  value - signed coefficient (or DC difference).
    Output: (category, amplitude_bits) per JPEG: category = bit length of |value|;
            amplitude_bits is the JPEG one's-complement representation for negatives.
    """
    raise NotImplementedError


def build_huffman_codes(bits: list[int], huffval: list[int]) -> dict[int, tuple[int, int]]:
    """
    Input:  bits    - 16 counts of codes of length 1..16 (Annex K BITS list).
            huffval - symbols in code order (Annex K HUFFVAL list).
    Output: {symbol: (code, code_length)} canonical Huffman table.
    """
    raise NotImplementedError


def rle_ac(zz: np.ndarray) -> list[tuple[int, int]]:
    """
    Input:  zz - int array (64,), one zig-zagged block.
    Output: list of (run, value) pairs for AC coefficients zz[1:], with (15, 0) for ZRL
            and (0, 0) for EOB.
    """
    raise NotImplementedError


def encode_plane(qcoeffs: np.ndarray, is_luma: bool) -> bytes:
    """
    Input:  qcoeffs - int (nby, nbx, 8, 8) quantized coefficients of one plane.
            is_luma - selects luma or chroma Huffman tables.
    Output: entropy-coded bytes for this plane (uses lib.bitio.BitWriter).
    """
    raise NotImplementedError


def decode_plane(data: bytes, n_blocks_y: int, n_blocks_x: int, is_luma: bool) -> np.ndarray:
    """
    Input:  data - bytes from encode_plane; block grid size; is_luma.
    Output: int32 (nby, nbx, 8, 8) quantized coefficients; exact inverse of encode_plane.
            Raise ValueError on invalid code / EOFError on truncated data.
    """
    raise NotImplementedError
