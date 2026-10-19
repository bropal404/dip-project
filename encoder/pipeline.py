# OWNER: Ujjwal
"""End-to-end encoder: RGB image -> .gu bytes.

Steps: load -> YCbCr -> chroma low-pass + 4:2:0 -> pad -> features/classify/scale (luma)
-> subtract LEVEL_SHIFT -> DCT -> quantize -> entropy code -> write .gu.

Agreed rules:
  * Level shift (-128) is done HERE, on every plane, right before dct2_blocks.
  * Luma uses build_qmatrices(header, class_map, scale_idx); chroma uses
    chroma_qmatrix(quality) with no adaptation.
  * FIXED mode: no side info (length 0). ACTIVITY_ONLY: class_map all TEXTURE.
  * Header fields come from cfg (quality, n_scales, scale_min/max, edge_cutoff,
    cfg.quant_mode.file_mode, chroma_subsample).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from lib.config import CodecConfig


def encode_image(rgb: np.ndarray, cfg: CodecConfig) -> tuple[bytes, dict]:
    """
    Input:  rgb - uint8 (H, W, 3); cfg - validated CodecConfig.
    Output: (gu_bytes, info) where info has at least:
              "class_map" (nby, nbx) uint8, "scale_idx" (nby, nbx) uint8,
              "header_bytes", "side_info_bytes", "payload_bytes", "total_bytes".
    """
    raise NotImplementedError


def encode_file(src: str | Path, dst: str | Path, cfg: CodecConfig) -> dict:
    """
    Input:  src - any image file; dst - output .gu path; cfg - CodecConfig.
    Output: the info dict from encode_image (the .gu file is written to dst).
    """
    raise NotImplementedError
