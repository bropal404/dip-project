# OWNER: Gopal
"""End-to-end decoder: .gu bytes -> RGB image."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from lib.config import CodecConfig


def decode_gu(data: bytes, cfg: CodecConfig) -> tuple[np.ndarray, dict]:
    """
    Input:  data - .gu bytes.
            cfg  - decoder-side options: cfg.deblocking and cfg.bilateral_texture
                   (independent switches) plus filter / upsampling parameters.
    Output: (rgb uint8 (H, W, 3) clipped and rounded, info) where info has
            "header", "class_map", and decode timing.
    """
    raise NotImplementedError


def decode_file(src: str | Path, cfg: CodecConfig) -> tuple[np.ndarray, dict]:
    """
    Input:  src - path to a .gu file; rest as decode_gu.
    Output: same as decode_gu.
    """
    raise NotImplementedError
