# OWNER: Gopal
"""Dequantize, inverse DCT, reassemble planes, upsample chroma, convert to RGB."""

from __future__ import annotations

import numpy as np

from decoder.bitstream import ParsedGu
from lib.config import CodecConfig


def reconstruct_plane(
    qcoeffs: np.ndarray, qmats: np.ndarray, height: int, width: int
) -> np.ndarray:
    """
    Input:  qcoeffs - int (nby, nbx, 8, 8); qmats - (nby, nbx, 8, 8) or (8, 8);
            height, width - unpadded plane size.
    Output: float64 (height, width) plane: dequantize -> IDCT -> + LEVEL_SHIFT -> merge -> crop.
    """
    raise NotImplementedError


def upsample_chroma(plane: np.ndarray, height: int, width: int, method: str = "bilinear") -> np.ndarray:
    """
    Input:  plane - float (ceil(H/2), ceil(W/2)); target height, width;
            method - "nearest" | "bilinear" | "bicubic".
    Output: float64 (height, width) interpolated chroma plane.
    """
    raise NotImplementedError


def reconstruct_image(parsed: ParsedGu, cfg: CodecConfig) -> tuple[np.ndarray, np.ndarray | None]:
    """
    Input:  parsed - output of decoder.bitstream.parse_gu.
            cfg    - decoder-side options only (cfg.chroma_upsample); all codec parameters
                     (quality, scales, edge_cutoff, mode) are taken from parsed.header.
    Output: (rgb float64 (H, W, 3) before clipping, luma class_map (nby, nbx) or None if FIXED).
            The class map is returned so the bilateral filter can target Texture blocks.
    """
    raise NotImplementedError
