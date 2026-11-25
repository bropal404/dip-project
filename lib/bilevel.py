# OWNER: Gopal
"""Bi-level block mode: coding of the BILEVEL section (shared by encoder and decoder).

A bi-level luma block is drawn with two grey levels and a binary mask:
    pixel = hi if mask else lo
The encoder decides which blocks use it (encoder/bilevel.py); this module only writes and
reads the decision, the levels and the masks with the adaptive arithmetic coder.

Section contents, in block raster order (one arithmetic-coded stream):
    for every luma block:
        mode   1 binary symbol, context = number of bi-level neighbours (left, top): 0, 1, 2
        if mode == 1:
            lo, hi   two 8-bit symbols, each with its own adaptive 256-symbol model
            mask     64 binary symbols (pixel raster order inside the block)

Mask context modelling (the idea of JBIG, ITU-T T.82): each mask pixel is predicted from
10 neighbours that the decoder already knows ("causal" template, like the past samples
of a DPCM predictor). The 10 neighbour bits form a context number 0..1023, and every
context has its own adaptive probability. Text strokes are very regular, so after a few
blocks most pixels are almost certain and cost far less than one bit.

    row -2:      .  X  X  X  .
    row -1:   X  X  X  X  X
    row  0:   X  X  ?              (? = pixel being coded)

Pixels outside the image, inside non-bi-level blocks, or not coded yet count as 0, so the
encoder and the decoder always see exactly the same context.

One walk function (_walk) visits the symbols in this order. It is driven by three
"coders" with the same interface, so the encoder, the decoder and the encoder's bit
estimate can never disagree about the order or the contexts:
    _Writer    - arithmetic encoder (writes the symbols)
    _Reader    - arithmetic decoder (fills in the symbols)
    _CostMeter - ideal code length -log2(p) without writing anything (encoder's estimate)
"""

from __future__ import annotations

import math

import numpy as np

from lib.arith import AdaptiveModel, ArithmeticDecoder, ArithmeticEncoder

BLOCK = 8
# (dy, dx) offsets of the causal template, bit i of the context = neighbour i.
TEMPLATE: tuple[tuple[int, int], ...] = (
    (0, -1), (0, -2),
    (-1, -2), (-1, -1), (-1, 0), (-1, 1), (-1, 2),
    (-2, -1), (-2, 0), (-2, 1),
)  # fmt: skip
_BORDER = 2  # canvas margin so the template never leaves the array


class _Models:
    """All adaptive models of one section (fresh for every image)."""

    def __init__(self) -> None:
        self.mode = [AdaptiveModel(2) for _ in range(3)]
        self.lo = AdaptiveModel(256)
        self.hi = AdaptiveModel(256)
        self.mask = [AdaptiveModel(2) for _ in range(1 << len(TEMPLATE))]


class _Writer:
    def __init__(self) -> None:
        self.enc = ArithmeticEncoder()

    def code(self, symbol: int, model: AdaptiveModel) -> int:
        self.enc.encode(int(symbol), model)
        return int(symbol)

    def bits(self) -> float:
        return self.enc.bit_count


class _Reader:
    def __init__(self, data: bytes) -> None:
        self.dec = ArithmeticDecoder(data)

    def code(self, symbol: int, model: AdaptiveModel) -> int:
        return self.dec.decode(model)

    def bits(self) -> float:
        return 0.0


class _CostMeter:
    def __init__(self) -> None:
        self.total = 0.0

    def code(self, symbol: int, model: AdaptiveModel) -> int:
        symbol = int(symbol)
        self.total -= math.log2(model.counts[symbol] / model.total)
        model.update(symbol)
        return symbol

    def bits(self) -> float:
        return self.total


def _walk(modes, masks, lo, hi, coder, block_bits=None) -> None:
    """
    Visit every symbol of the section in the fixed order, calling coder.code(symbol, model).
    The arrays are read (writer, meter) or filled in (reader) in place.
    block_bits, if given, receives the bits spent on each block (float (nby, nbx)).
    """
    nby, nbx = modes.shape
    models = _Models()
    canvas = [bytearray(nbx * BLOCK + 2 * _BORDER) for _ in range(nby * BLOCK + _BORDER)]
    for by in range(nby):
        for bx in range(nbx):
            start = coder.bits()
            ctx = (by > 0 and modes[by - 1, bx]) + (bx > 0 and modes[by, bx - 1])
            modes[by, bx] = coder.code(modes[by, bx], models.mode[int(ctx)])
            if modes[by, bx]:
                lo[by, bx] = coder.code(lo[by, bx], models.lo)
                hi[by, bx] = coder.code(hi[by, bx], models.hi)
                block = masks[by, bx]
                for y in range(BLOCK):
                    cy = by * BLOCK + y + _BORDER
                    r0, r1, r2 = canvas[cy], canvas[cy - 1], canvas[cy - 2]
                    for x in range(BLOCK):
                        cx = bx * BLOCK + x + _BORDER
                        ctx = (
                            r0[cx - 1] | r0[cx - 2] << 1
                            | r1[cx - 2] << 2 | r1[cx - 1] << 3 | r1[cx] << 4
                            | r1[cx + 1] << 5 | r1[cx + 2] << 6
                            | r2[cx - 1] << 7 | r2[cx] << 8 | r2[cx + 1] << 9
                        )  # fmt: skip
                        bit = coder.code(block[y, x], models.mask[ctx])
                        block[y, x] = bit
                        r0[cx] = bit
            if block_bits is not None:
                block_bits[by, bx] = coder.bits() - start


def _check(modes, masks, lo, hi) -> tuple[np.ndarray, ...]:
    modes = np.asarray(modes).astype(np.uint8)
    masks = np.asarray(masks).astype(np.uint8)
    lo, hi = np.asarray(lo), np.asarray(hi)
    nby, nbx = modes.shape
    if (
        masks.shape != (nby, nbx, BLOCK, BLOCK)
        or lo.shape != modes.shape
        or hi.shape != modes.shape
    ):
        raise ValueError("modes (nby, nbx), masks (nby, nbx, 8, 8), lo/hi (nby, nbx) required")
    if modes.max(initial=0) > 1 or masks.max(initial=0) > 1:
        raise ValueError("modes and masks must be 0/1")
    if (
        lo.min(initial=0) < 0
        or hi.min(initial=0) < 0
        or max(lo.max(initial=0), hi.max(initial=0)) > 255
    ):
        raise ValueError("levels must be in 0..255")
    return modes, masks, lo.astype(np.int64), hi.astype(np.int64)


def encode_bilevel(
    modes: np.ndarray, masks: np.ndarray, lo: np.ndarray, hi: np.ndarray
) -> tuple[bytes, np.ndarray]:
    """
    Input:  modes - (nby, nbx) 0/1, 1 = block is bi-level.
            masks - (nby, nbx, 8, 8) 0/1 (only read where modes == 1).
            lo, hi - (nby, nbx) integer levels 0..255 (only read where modes == 1).
    Output: (section bytes, float (nby, nbx) bits spent per block).
    """
    modes, masks, lo, hi = _check(modes, masks, lo, hi)
    writer = _Writer()
    block_bits = np.zeros(modes.shape)
    _walk(modes, masks.copy(), lo, hi, writer, block_bits)
    return writer.enc.finish(), block_bits


def decode_bilevel(
    data: bytes, n_blocks_y: int, n_blocks_x: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Input:  data - BILEVEL section bytes; luma block grid size.
    Output: (modes uint8 (nby, nbx), masks uint8 (nby, nbx, 8, 8), lo, hi int64 (nby, nbx)).
            Raise ValueError if the section is corrupt, truncated or too long.
    """
    modes = np.zeros((n_blocks_y, n_blocks_x), np.uint8)
    masks = np.zeros((n_blocks_y, n_blocks_x, BLOCK, BLOCK), np.uint8)
    lo = np.zeros((n_blocks_y, n_blocks_x), np.int64)
    hi = np.zeros_like(lo)
    reader = _Reader(data)
    _walk(modes, masks, lo, hi, reader)
    reader.dec.check_end()
    return modes, masks, lo, hi


def estimate_bits(modes: np.ndarray, masks: np.ndarray, lo, hi) -> np.ndarray:
    """
    Encoder estimate: ideal code length (bits, float (nby, nbx)) of each block if exactly
    the blocks in `modes` were bi-level. Nothing is written.
    """
    modes, masks, lo, hi = _check(modes, masks, lo, hi)
    block_bits = np.zeros(modes.shape)
    _walk(modes, masks.copy(), lo, hi, _CostMeter(), block_bits)
    return block_bits


def paint(plane: np.ndarray, modes: np.ndarray, masks: np.ndarray, lo, hi) -> np.ndarray:
    """
    Input:  plane - float (H, W) decoded luma (unpadded); bi-level data as from decode_bilevel.
    Output: copy of plane where every bi-level block is replaced by lo / hi (cropped to H, W).
    """
    nby, nbx = modes.shape
    full = np.where(masks.astype(bool), hi[..., None, None], lo[..., None, None]).astype(np.float64)
    full = full.transpose(0, 2, 1, 3).reshape(nby * BLOCK, nbx * BLOCK)
    use = np.repeat(np.repeat(modes.astype(bool), BLOCK, 0), BLOCK, 1)
    h, w = plane.shape
    return np.where(use[:h, :w], full[:h, :w], plane)
