# OWNER: Ujjwal
"""Fixed-threshold block classification: Flat / EdgeText / Texture."""

from __future__ import annotations

import numpy as np

from lib.config import CodecConfig


def classify_blocks(
    activity: np.ndarray, edge_density: np.ndarray, cfg: CodecConfig
) -> np.ndarray:
    """
    Input:  activity     - float (nby, nbx), from encoder.activity.
            edge_density - float (nby, nbx), in [0, 1].
            cfg          - thresholds (flat_activity_max, edge_text_edge_density_min, ...).
    Output: uint8 class map (nby, nbx) with lib.config.BlockClass codes (agreed rule):
              activity <= cfg.flat_activity_max                       -> FLAT (0)
              else edge_density >= cfg.edge_text_edge_density_min     -> EDGE_TEXT (1)
              else                                                    -> TEXTURE (2)
    """
    raise NotImplementedError
