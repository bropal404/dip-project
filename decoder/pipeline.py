# OWNER: Gopal
"""End-to-end decoder: .gu bytes -> RGB image."""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np

from decoder.bitstream import parse_gu
from decoder.filters import bilateral_texture, deblock
from decoder.reconstruction import reconstruct_image
from lib.config import CodecConfig
from lib.format import GuQuantMode


def decode_gu(data: bytes, cfg: CodecConfig) -> tuple[np.ndarray, dict]:
    """
    Input:  data - .gu bytes.
            cfg  - decoder-side options: cfg.deblocking and cfg.bilateral_texture
                   (independent switches) plus filter / upsampling parameters.
    Output: (rgb uint8 (H, W, 3) clipped and rounded, info) where info has
            "header", "class_map", "deblocking", "bilateral" (whether each filter actually
            ran) and "decode_s".
            Order: reconstruct -> deblock -> bilateral (Texture only) -> clip/round.
            Bilateral needs real structural classes, so it is skipped (info["bilateral"]
            False) unless the stream is ADAPTIVE.
    """
    t0 = time.perf_counter()
    parsed = parse_gu(data)
    rgb, class_map = reconstruct_image(parsed, cfg)

    if cfg.deblocking:
        rgb = deblock(rgb, cfg)
    run_bilateral = (
        cfg.bilateral_texture
        and class_map is not None
        and parsed.header.quant_mode == GuQuantMode.ADAPTIVE
    )
    if run_bilateral:
        rgb = bilateral_texture(rgb, class_map, cfg)

    out = np.clip(np.round(rgb), 0, 255).astype(np.uint8)
    info = {
        "header": parsed.header,
        "class_map": class_map,
        "deblocking": bool(cfg.deblocking),
        "bilateral": bool(run_bilateral),
        "decode_s": time.perf_counter() - t0,
    }
    return out, info


def decode_file(src: str | Path, cfg: CodecConfig) -> tuple[np.ndarray, dict]:
    """
    Input:  src - path to a .gu file; rest as decode_gu.
    Output: same as decode_gu.
    """
    return decode_gu(Path(src).read_bytes(), cfg)
