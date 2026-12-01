# OWNER: Gopal
"""Dequantize, inverse DCT, reassemble planes, upsample chroma, convert to RGB."""

from __future__ import annotations

import numpy as np
from scipy.ndimage import map_coordinates

from decoder.bitstream import GuFormatError, ParsedGu
from encoder.blocks import crop, merge_blocks
from encoder.color import ycbcr_to_rgb
from encoder.entropy import decode_plane
from encoder.quantization import build_qmatrices, chroma_qmatrix, dequantize
from encoder.transform import idct2_blocks
from lib.bilevel import decode_bilevel, paint
from lib.config import LEVEL_SHIFT, CodecConfig
from lib.format import FLAG_BILEVEL, ColorMode, GuQuantMode, block_grid, plane_sizes
from lib.sideinfo import decode_side_info, unpack_side_info

_SPLINE_ORDER = {"nearest": 0, "bilinear": 1, "bicubic": 3}


def reconstruct_plane(
    qcoeffs: np.ndarray, qmats: np.ndarray, height: int, width: int
) -> np.ndarray:
    """
    Input:  qcoeffs - int (nby, nbx, 8, 8); qmats - (nby, nbx, 8, 8) or (8, 8);
            height, width - unpadded plane size.
    Output: float64 (height, width) plane: dequantize -> IDCT -> + LEVEL_SHIFT -> merge -> crop.
    """
    qcoeffs = np.asarray(qcoeffs)
    if qcoeffs.ndim != 4 or qcoeffs.shape[2:] != (8, 8):
        raise ValueError(f"qcoeffs must have shape (nby, nbx, 8, 8), got {qcoeffs.shape}")
    if qcoeffs.shape[:2] != block_grid(height, width):
        raise ValueError(f"block grid {qcoeffs.shape[:2]} does not cover {height}x{width}")
    pixels = idct2_blocks(dequantize(qcoeffs, qmats)) + LEVEL_SHIFT
    return crop(merge_blocks(pixels), height, width)


def upsample_chroma(
    plane: np.ndarray, height: int, width: int, method: str = "bilinear"
) -> np.ndarray:
    """
    Input:  plane - float (ceil(H/2), ceil(W/2)); target height, width;
            method - "nearest" | "bilinear" | "bicubic" (cubic B-spline).
    Output: float64 (height, width) interpolated chroma plane.
            Sample grid: assumes encoder.color.subsample_420 keeps co-sited samples
            (plane[::2, ::2] after low-pass), so output pixel (i, j) reads source (i/2, j/2).
    """
    if method not in _SPLINE_ORDER:
        raise ValueError(f"unknown upsampling method {method!r}")
    plane = np.asarray(plane, dtype=np.float64)
    expected = (-(-height // 2), -(-width // 2))
    if plane.shape != expected:
        raise ValueError(
            f"chroma plane {plane.shape} does not match {expected} for {height}x{width}"
        )
    if method == "nearest":
        return np.repeat(np.repeat(plane, 2, axis=0), 2, axis=1)[:height, :width]
    rows, cols = np.meshgrid(np.arange(height) / 2.0, np.arange(width) / 2.0, indexing="ij")
    return map_coordinates(plane, [rows, cols], order=_SPLINE_ORDER[method], mode="nearest")


def reconstruct_image(parsed: ParsedGu, cfg: CodecConfig) -> tuple[np.ndarray, np.ndarray | None]:
    """
    Input:  parsed - output of decoder.bitstream.parse_gu.
            cfg    - decoder-side options only (cfg.chroma_upsample); all codec parameters
                     (quality, scales, edge_cutoff, mode) are taken from parsed.header.
    Output: (rgb float64 (H, W, 3) before clipping, luma class_map (nby, nbx) or None if FIXED).
            The class map is returned so the bilateral filter can target Texture blocks.
            Raise GuFormatError if side info or a plane payload cannot be decoded.
    """
    header = parsed.header
    sizes = plane_sizes(header)
    nby, nbx = block_grid(*sizes[0])

    class_map = scale_idx = direction_map = None
    if header.quant_mode != GuQuantMode.FIXED:
        try:
            if header.flags:
                class_map, scale_idx, direction_map = decode_side_info(
                    parsed.side_info, nby, nbx, header.n_scales, header.flags
                )
            else:  # v1 layout
                class_map, scale_idx = unpack_side_info(
                    parsed.side_info, nby, nbx, header.n_scales
                )
        except (EOFError, ValueError) as exc:
            raise GuFormatError(f"invalid side info: {exc}") from exc

    planes = []
    for i, ((h, w), payload) in enumerate(zip(sizes, parsed.plane_payloads, strict=True)):
        luma = i == 0
        try:
            q = decode_plane(payload, *block_grid(h, w), is_luma=luma)
        except (EOFError, ValueError) as exc:
            raise GuFormatError(f"invalid payload for plane {i}: {exc}") from exc
        qmats = (
            build_qmatrices(header, class_map, scale_idx, direction_map)
            if luma
            else chroma_qmatrix(header.quality)
        )
        planes.append(reconstruct_plane(q, qmats, h, w))

    if header.flags & FLAG_BILEVEL:  # paint bi-level blocks over the decoded luma
        try:
            modes, masks, lo, hi = decode_bilevel(parsed.bilevel, nby, nbx)
        except (EOFError, ValueError) as exc:
            raise GuFormatError(f"invalid bilevel section: {exc}") from exc
        planes[0] = paint(planes[0], modes, masks, lo, hi)

    if header.color_mode == ColorMode.GRAY:
        return np.repeat(planes[0][..., None], 3, axis=2), class_map

    y, cb, cr = planes
    if header.color_mode == ColorMode.YCBCR_420:
        cb = upsample_chroma(cb, header.height, header.width, cfg.chroma_upsample)
        cr = upsample_chroma(cr, header.height, header.width, cfg.chroma_upsample)
    return ycbcr_to_rgb(np.stack([y, cb, cr], axis=-1)), class_map
