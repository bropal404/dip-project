# OWNER: Gopal
"""JPEG-style entropy coding of quantized coefficients (both directions).

DC: DPCM across blocks (raster order, predictor reset to 0 per plane)
    + Huffman(size category) + amplitude bits.
AC: zig-zag, (run, size) symbols with ZRL (15,0) and EOB (0,0) + amplitude bits.
Tables: standard JPEG Annex K (luma / chroma, DC / AC).
This is JPEG's coding scheme inside a custom .gu container, not a .jpg bitstream.
"""

from __future__ import annotations

from typing import Final

import numpy as np

from encoder.transform import inverse_zigzag, zigzag
from lib.bitio import BitReader, BitWriter

# ---------------------------------------------------------------------------
# Annex K tables (ITU-T T.81, K.3): BITS (codes per length 1..16) and HUFFVAL.
# ---------------------------------------------------------------------------

DC_LUMA_BITS: Final = [0, 1, 5, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0]
DC_CHROMA_BITS: Final = [0, 3, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0]
DC_VALUES: Final = list(range(12))

AC_LUMA_BITS: Final = [0, 2, 1, 3, 3, 2, 4, 3, 5, 5, 4, 4, 0, 0, 1, 0x7D]
AC_LUMA_VALUES: Final = [
    0x01, 0x02, 0x03, 0x00, 0x04, 0x11, 0x05, 0x12, 0x21, 0x31, 0x41, 0x06, 0x13, 0x51,
    0x61, 0x07, 0x22, 0x71, 0x14, 0x32, 0x81, 0x91, 0xA1, 0x08, 0x23, 0x42, 0xB1, 0xC1,
    0x15, 0x52, 0xD1, 0xF0, 0x24, 0x33, 0x62, 0x72, 0x82, 0x09, 0x0A, 0x16, 0x17, 0x18,
    0x19, 0x1A, 0x25, 0x26, 0x27, 0x28, 0x29, 0x2A, 0x34, 0x35, 0x36, 0x37, 0x38, 0x39,
    0x3A, 0x43, 0x44, 0x45, 0x46, 0x47, 0x48, 0x49, 0x4A, 0x53, 0x54, 0x55, 0x56, 0x57,
    0x58, 0x59, 0x5A, 0x63, 0x64, 0x65, 0x66, 0x67, 0x68, 0x69, 0x6A, 0x73, 0x74, 0x75,
    0x76, 0x77, 0x78, 0x79, 0x7A, 0x83, 0x84, 0x85, 0x86, 0x87, 0x88, 0x89, 0x8A, 0x92,
    0x93, 0x94, 0x95, 0x96, 0x97, 0x98, 0x99, 0x9A, 0xA2, 0xA3, 0xA4, 0xA5, 0xA6, 0xA7,
    0xA8, 0xA9, 0xAA, 0xB2, 0xB3, 0xB4, 0xB5, 0xB6, 0xB7, 0xB8, 0xB9, 0xBA, 0xC2, 0xC3,
    0xC4, 0xC5, 0xC6, 0xC7, 0xC8, 0xC9, 0xCA, 0xD2, 0xD3, 0xD4, 0xD5, 0xD6, 0xD7, 0xD8,
    0xD9, 0xDA, 0xE1, 0xE2, 0xE3, 0xE4, 0xE5, 0xE6, 0xE7, 0xE8, 0xE9, 0xEA, 0xF1, 0xF2,
    0xF3, 0xF4, 0xF5, 0xF6, 0xF7, 0xF8, 0xF9, 0xFA,
]  # fmt: skip

AC_CHROMA_BITS: Final = [0, 2, 1, 2, 4, 4, 3, 4, 7, 5, 4, 4, 0, 1, 2, 0x77]
AC_CHROMA_VALUES: Final = [
    0x00, 0x01, 0x02, 0x03, 0x11, 0x04, 0x05, 0x21, 0x31, 0x06, 0x12, 0x41, 0x51, 0x07,
    0x61, 0x71, 0x13, 0x22, 0x32, 0x81, 0x08, 0x14, 0x42, 0x91, 0xA1, 0xB1, 0xC1, 0x09,
    0x23, 0x33, 0x52, 0xF0, 0x15, 0x62, 0x72, 0xD1, 0x0A, 0x16, 0x24, 0x34, 0xE1, 0x25,
    0xF1, 0x17, 0x18, 0x19, 0x1A, 0x26, 0x27, 0x28, 0x29, 0x2A, 0x35, 0x36, 0x37, 0x38,
    0x39, 0x3A, 0x43, 0x44, 0x45, 0x46, 0x47, 0x48, 0x49, 0x4A, 0x53, 0x54, 0x55, 0x56,
    0x57, 0x58, 0x59, 0x5A, 0x63, 0x64, 0x65, 0x66, 0x67, 0x68, 0x69, 0x6A, 0x73, 0x74,
    0x75, 0x76, 0x77, 0x78, 0x79, 0x7A, 0x82, 0x83, 0x84, 0x85, 0x86, 0x87, 0x88, 0x89,
    0x8A, 0x92, 0x93, 0x94, 0x95, 0x96, 0x97, 0x98, 0x99, 0x9A, 0xA2, 0xA3, 0xA4, 0xA5,
    0xA6, 0xA7, 0xA8, 0xA9, 0xAA, 0xB2, 0xB3, 0xB4, 0xB5, 0xB6, 0xB7, 0xB8, 0xB9, 0xBA,
    0xC2, 0xC3, 0xC4, 0xC5, 0xC6, 0xC7, 0xC8, 0xC9, 0xCA, 0xD2, 0xD3, 0xD4, 0xD5, 0xD6,
    0xD7, 0xD8, 0xD9, 0xDA, 0xE2, 0xE3, 0xE4, 0xE5, 0xE6, 0xE7, 0xE8, 0xE9, 0xEA, 0xF2,
    0xF3, 0xF4, 0xF5, 0xF6, 0xF7, 0xF8, 0xF9, 0xFA,
]  # fmt: skip

MAX_DC_CATEGORY: Final[int] = 11
MAX_AC_CATEGORY: Final[int] = 10
EOB: Final[int] = 0x00
ZRL: Final[int] = 0xF0
_PEEK: Final[int] = 16  # longest Huffman code


# ---------------------------------------------------------------------------
# Primitives
# ---------------------------------------------------------------------------


def size_category(value: int) -> tuple[int, int]:
    """
    Input:  value - signed coefficient (or DC difference).
    Output: (category, amplitude_bits) per JPEG: category = bit length of |value|;
            amplitude_bits is the JPEG one's-complement representation for negatives.
    """
    value = int(value)
    cat = abs(value).bit_length()
    return cat, (value if value >= 0 else value + (1 << cat) - 1)


def _extend(amp: int, cat: int) -> int:
    """Inverse of size_category's amplitude encoding (JPEG EXTEND)."""
    if cat == 0:
        return 0
    return amp if amp >= (1 << (cat - 1)) else amp - (1 << cat) + 1


def build_huffman_codes(bits: list[int], huffval: list[int]) -> dict[int, tuple[int, int]]:
    """
    Input:  bits    - 16 counts of codes of length 1..16 (Annex K BITS list).
            huffval - symbols in code order (Annex K HUFFVAL list).
    Output: {symbol: (code, code_length)} canonical Huffman table.
    """
    if len(bits) != 16 or sum(bits) != len(huffval):
        raise ValueError("BITS must have 16 entries summing to len(HUFFVAL)")
    if len(set(huffval)) != len(huffval):
        raise ValueError("HUFFVAL contains duplicate symbols")
    codes: dict[int, tuple[int, int]] = {}
    code, k = 0, 0
    for length, count in enumerate(bits, start=1):
        for _ in range(count):
            if code >= (1 << length):
                raise ValueError("BITS over-subscribes the code space")
            codes[huffval[k]] = (code, length)
            code += 1
            k += 1
        code <<= 1
    return codes


def _decode_table(codes: dict[int, tuple[int, int]]) -> list[tuple[int, int] | None]:
    """2**16-entry lookup: next 16 bits -> (symbol, code_length) or None."""
    table: list[tuple[int, int] | None] = [None] * (1 << _PEEK)
    for sym, (code, length) in codes.items():
        start = code << (_PEEK - length)
        n = 1 << (_PEEK - length)
        table[start : start + n] = [(sym, length)] * n
    return table


class _Tables:
    def __init__(self, dc_bits: list[int], ac_bits: list[int], ac_vals: list[int]) -> None:
        self.dc = build_huffman_codes(dc_bits, DC_VALUES)
        self.ac = build_huffman_codes(ac_bits, ac_vals)
        self.dc_lookup = _decode_table(self.dc)
        self.ac_lookup = _decode_table(self.ac)


_LUMA = _Tables(DC_LUMA_BITS, AC_LUMA_BITS, AC_LUMA_VALUES)
_CHROMA = _Tables(DC_CHROMA_BITS, AC_CHROMA_BITS, AC_CHROMA_VALUES)


def rle_ac(zz: np.ndarray) -> list[tuple[int, int]]:
    """
    Input:  zz - int array (64,), one zig-zagged block.
    Output: list of (run, value) pairs for AC coefficients zz[1:], with (15, 0) for ZRL
            and (0, 0) for EOB. No EOB is emitted if zz[63] is non-zero.
    """
    zz = np.asarray(zz)
    if zz.shape != (64,):
        raise ValueError(f"zz must have shape (64,), got {zz.shape}")
    out: list[tuple[int, int]] = []
    prev = 0  # zig-zag index of the previous coded coefficient
    for k in np.flatnonzero(zz[1:]) + 1:
        run = int(k) - prev - 1
        while run > 15:
            out.append((15, 0))
            run -= 16
        out.append((run, int(zz[k])))
        prev = int(k)
    if prev != 63:
        out.append((0, 0))
    return out


# ---------------------------------------------------------------------------
# Plane coding
# ---------------------------------------------------------------------------


def encode_plane(
    qcoeffs: np.ndarray, is_luma: bool, block_bits: list[int] | None = None
) -> bytes:
    """
    Input:  qcoeffs - int (nby, nbx, 8, 8) quantized coefficients of one plane.
            is_luma - selects luma or chroma Huffman tables.
            block_bits - optional list; if given, the number of coded bits of each block
                         (raster order) is appended to it. Instrumentation only: the
                         bitstream is identical either way.
    Output: entropy-coded bytes for this plane (uses lib.bitio.BitWriter).
            Raise ValueError if a coefficient exceeds the JPEG baseline range
            (DC difference category > 11, AC category > 10).
    """
    qcoeffs = np.asarray(qcoeffs)
    if qcoeffs.ndim != 4 or qcoeffs.shape[2:] != (8, 8):
        raise ValueError(f"qcoeffs must have shape (nby, nbx, 8, 8), got {qcoeffs.shape}")
    if not np.issubdtype(qcoeffs.dtype, np.integer):
        raise ValueError(f"qcoeffs must be integers, got {qcoeffs.dtype}")
    tables = _LUMA if is_luma else _CHROMA
    w = BitWriter()
    prev_dc = 0
    for zz in zigzag(qcoeffs).reshape(-1, 64):
        start = w.bit_length
        dc = int(zz[0])
        cat, amp = size_category(dc - prev_dc)
        if cat > MAX_DC_CATEGORY:
            raise ValueError(f"DC difference {dc - prev_dc} out of range")
        w.write(*tables.dc[cat])
        w.write(amp, cat)
        prev_dc = dc
        for run, value in rle_ac(zz):
            if value == 0:
                w.write(*tables.ac[run << 4])  # EOB (0,0) or ZRL (15,0)
                continue
            cat, amp = size_category(value)
            if cat > MAX_AC_CATEGORY:
                raise ValueError(f"AC coefficient {value} out of range")
            w.write(*tables.ac[(run << 4) | cat])
            w.write(amp, cat)
        if block_bits is not None:
            block_bits.append(w.bit_length - start)
    return w.to_bytes()


def _decode_symbol(r: BitReader, lookup: list[tuple[int, int] | None]) -> int:
    entry = lookup[r.peek(_PEEK)]
    if entry is None or entry[1] > r.bits_remaining():
        if r.bits_remaining() < _PEEK:
            raise EOFError("truncated entropy-coded data")
        raise ValueError("invalid Huffman code")
    r.skip(entry[1])
    return entry[0]


def decode_plane(data: bytes, n_blocks_y: int, n_blocks_x: int, is_luma: bool) -> np.ndarray:
    """
    Input:  data - bytes from encode_plane; block grid size; is_luma.
    Output: int32 (nby, nbx, 8, 8) quantized coefficients; exact inverse of encode_plane.
            Raise ValueError on invalid code / trailing data, EOFError on truncated data.
    """
    if n_blocks_y <= 0 or n_blocks_x <= 0:
        raise ValueError("block grid must be positive")
    tables = _LUMA if is_luma else _CHROMA
    r = BitReader(data)
    n = n_blocks_y * n_blocks_x
    zz = np.zeros((n, 64), dtype=np.int32)
    prev_dc = 0
    for b in range(n):
        cat = _decode_symbol(r, tables.dc_lookup)
        if cat > MAX_DC_CATEGORY:
            raise ValueError(f"invalid DC category {cat}")
        prev_dc += _extend(r.read(cat), cat)
        zz[b, 0] = prev_dc
        k = 1
        while k < 64:
            sym = _decode_symbol(r, tables.ac_lookup)
            run, size = sym >> 4, sym & 0x0F
            if size == 0:
                if sym == EOB:
                    break
                if sym != ZRL:
                    raise ValueError(f"invalid AC symbol {sym:#04x}")
                k += 16
                if k > 63:  # a ZRL must be followed by a non-zero coefficient
                    raise ValueError("ZRL past end of block")
                continue
            k += run
            if k > 63:
                raise ValueError("AC run past end of block")
            zz[b, k] = _extend(r.read(size), size)
            k += 1

    rem = r.bits_remaining()
    if rem >= 8:
        raise ValueError(f"{rem} unexpected trailing bits after last block")
    if rem and r.read(rem) != (1 << rem) - 1:
        raise ValueError("padding bits are not all ones")
    return inverse_zigzag(zz).reshape(n_blocks_y, n_blocks_x, 8, 8)
