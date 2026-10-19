# OWNER: Ujjwal
"""Activity -> per-block quantization scale, class constraints, and scale index."""

from __future__ import annotations

import numpy as np

from lib.config import CodecConfig


def reference_activity(activity: np.ndarray, eps: float = 1e-6) -> float:
    """
    Input:  activity - float (nby, nbx).
    Output: A_avg = max(mean(activity), eps) over all luma blocks of THIS image (agreed).
            Encoder-only: the decoder never needs A_avg because scales are transmitted.
    """
    raise NotImplementedError


def activity_scale(activity: np.ndarray, a_avg: float, formula: str = "inverse") -> np.ndarray:
    """
    Input:  activity - float (nby, nbx); a_avg - from reference_activity();
            formula  - cfg.scale_formula.
    Output: float64 scale (nby, nbx):
              "inverse" (default): (A + A_avg) / (2 * A_avg)  -> 0.5 at A=0, 1 at A=A_avg
              "literal":           2 * A_avg / (A + A_avg)    -> proposal as printed
            Not yet clipped; apply_class_constraints / scale_to_index clip to the table.
    """
    raise NotImplementedError


def apply_class_constraints(
    scale: np.ndarray, class_map: np.ndarray, cfg: CodecConfig
) -> np.ndarray:
    """
    Input:  scale - float (nby, nbx); class_map - uint8 (nby, nbx); cfg - flat_scale_cap etc.
    Output: float64 scale (nby, nbx): Flat blocks clipped to <= cfg.flat_scale_cap, then
            every block clipped to [cfg.scale_min, cfg.scale_max].
            ACTIVITY_ONLY mode skips the Flat cap (no class conditioning).
            (EdgeText frequency masking happens in encoder.quantization, not here.)
    """
    raise NotImplementedError


def scale_to_index(scale: np.ndarray, table: np.ndarray) -> np.ndarray:
    """
    Input:  scale - float (nby, nbx); table - lib.sideinfo.scale_table(...).
    Output: uint8 (nby, nbx), index of the nearest table entry in log domain.
    """
    raise NotImplementedError
