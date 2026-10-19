# OWNER: Ujjwal
"""Fixed-threshold block classification: Flat / EdgeText / Texture.

Rule (comparisons are inclusive on the low side of each cut):
    activity <= flat_activity_max                       -> FLAT
    else edge_density >= edge_text_edge_density_min     -> EDGE_TEXT
    else                                                -> TEXTURE
"""

from __future__ import annotations

import numpy as np

from lib.config import BlockClass, CodecConfig


def classify_blocks(activity: np.ndarray, edge_density: np.ndarray, cfg: CodecConfig) -> np.ndarray:
    """
    Input:  activity     - float (nby, nbx), from encoder.activity.
            edge_density - float (nby, nbx), in [0, 1].
            cfg          - thresholds (flat_activity_max, edge_text_edge_density_min, ...).
    Output: uint8 class map (nby, nbx) with lib.config.BlockClass codes (agreed rule):
              activity <= cfg.flat_activity_max                       -> FLAT (0)
              else edge_density >= cfg.edge_text_edge_density_min     -> EDGE_TEXT (1)
              else                                                    -> TEXTURE (2)
    """
    activity = np.asarray(activity, dtype=np.float64)
    edge_density = np.asarray(edge_density, dtype=np.float64)
    if activity.shape != edge_density.shape:
        raise ValueError(f"shape mismatch: {activity.shape} vs {edge_density.shape}")
    if activity.ndim != 2:
        raise ValueError(f"expected 2-D block maps, got shape {activity.shape}")
    flat = activity <= cfg.flat_activity_max
    edge_text = edge_density >= cfg.edge_text_edge_density_min
    return np.where(
        flat,
        BlockClass.FLAT,
        np.where(edge_text, BlockClass.EDGE_TEXT, BlockClass.TEXTURE),
    ).astype(np.uint8)
