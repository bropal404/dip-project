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

Section sizes in the returned info include their u32 length prefixes, so
total_bytes == header_bytes + side_info_bytes + payload_bytes.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from encoder.activity import compute_block_features
from encoder.blocks import pad_to_multiple, split_blocks
from encoder.classify import classify_blocks
from encoder.color import lowpass_chroma, rgb_to_ycbcr, subsample_420
from encoder.entropy import encode_plane
from encoder.io import load_image
from encoder.quantization import build_qmatrices, chroma_qmatrix, quantize
from encoder.scale import (
    activity_scale,
    apply_class_constraints,
    reference_activity,
    scale_to_index,
)
from encoder.transform import dct2_blocks
from encoder.writer import write_gu
from lib.config import LEVEL_SHIFT, BlockClass, CodecConfig, QuantMode
from lib.format import ColorMode, GuHeader, GuQuantMode, pack_header
from lib.sideinfo import pack_side_info, scale_table

_LEN_PREFIX = 4


def _check_rgb(rgb: np.ndarray) -> None:
    if not isinstance(rgb, np.ndarray) or rgb.dtype != np.uint8:
        raise ValueError("rgb must be a uint8 numpy array")
    if rgb.ndim != 3 or rgb.shape[2] != 3 or rgb.shape[0] == 0 or rgb.shape[1] == 0:
        raise ValueError(f"rgb must have shape (H, W, 3), got {rgb.shape}")


def _plane_to_coeffs(plane: np.ndarray) -> np.ndarray:
    """Pad, split into blocks, level-shift and DCT one plane."""
    blocks = split_blocks(pad_to_multiple(plane)) - LEVEL_SHIFT
    return dct2_blocks(blocks)


def encode_image(rgb: np.ndarray, cfg: CodecConfig) -> tuple[bytes, dict]:
    """
    Input:  rgb - uint8 (H, W, 3); cfg - validated CodecConfig.
    Output: (gu_bytes, info) where info has at least:
              "class_map" (nby, nbx) uint8, "scale_idx" (nby, nbx) uint8,
              "header_bytes", "side_info_bytes", "payload_bytes", "total_bytes".
            class_map / scale_idx describe what was classified and quantized; they are
            only written to the file when cfg.quant_mode is not FIXED (ACTIVITY_ONLY writes
            an all-TEXTURE class map).
    """
    _check_rgb(rgb)
    cfg.validate()
    height, width, _ = rgb.shape
    ycbcr = rgb_to_ycbcr(rgb)
    y, cb, cr = ycbcr[..., 0], ycbcr[..., 1], ycbcr[..., 2]

    # --- luma analysis (on the original, padded luma) ---
    activity, density = compute_block_features(pad_to_multiple(y), cfg)
    class_map = classify_blocks(activity, density, cfg)
    table = scale_table(cfg.n_scales, cfg.scale_min, cfg.scale_max)
    scale = activity_scale(
        activity, reference_activity(activity, cfg.activity_eps), cfg.scale_formula
    )
    scale_idx = scale_to_index(apply_class_constraints(scale, class_map, cfg), table)
    if cfg.quant_mode == QuantMode.FIXED:
        scale_idx = np.zeros_like(scale_idx)
    elif cfg.quant_mode == QuantMode.ACTIVITY_ONLY:
        class_map = np.full_like(class_map, BlockClass.TEXTURE)

    header = GuHeader(
        width=width,
        height=height,
        color_mode=ColorMode.YCBCR_420 if cfg.chroma_subsample else ColorMode.YCBCR_444,
        quant_mode=cfg.quant_mode.file_mode,
        quality=cfg.quality,
        n_scales=cfg.n_scales,
        scale_min=cfg.scale_min,
        scale_max=cfg.scale_max,
        edge_cutoff=cfg.edge_cutoff,
    )
    fixed = header.quant_mode == GuQuantMode.FIXED

    # --- luma payload ---
    qmats_y = build_qmatrices(header, None if fixed else class_map, None if fixed else scale_idx)
    payloads = [encode_plane(quantize(_plane_to_coeffs(y), qmats_y), is_luma=True)]

    # --- chroma payloads (fixed matrix, never adapted) ---
    qmat_c = chroma_qmatrix(cfg.quality)
    for plane in (cb, cr):
        if cfg.chroma_subsample:
            plane = subsample_420(lowpass_chroma(plane, cfg.chroma_kernel, cfg.chroma_sigma))
        payloads.append(encode_plane(quantize(_plane_to_coeffs(plane), qmat_c), is_luma=False))

    side_info = b"" if fixed else pack_side_info(class_map, scale_idx, cfg.n_scales)
    data = write_gu(header, side_info, payloads)

    header_bytes = len(pack_header(header))
    side_bytes = _LEN_PREFIX + len(side_info)
    payload_bytes = sum(_LEN_PREFIX + len(p) for p in payloads)
    info = {
        "class_map": class_map,
        "scale_idx": scale_idx,
        "header_bytes": header_bytes,
        "side_info_bytes": side_bytes,
        "payload_bytes": payload_bytes,
        "total_bytes": len(data),
    }
    return data, info


def encode_file(src: str | Path, dst: str | Path, cfg: CodecConfig) -> dict:
    """
    Input:  src - any image file; dst - output .gu path; cfg - CodecConfig.
    Output: the info dict from encode_image (the .gu file is written to dst).
    """
    data, info = encode_image(load_image(src), cfg)
    dst = Path(dst)
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_bytes(data)
    return info
