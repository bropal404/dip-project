# OWNER: Ujjwal
"""Activity -> per-block quantization scale, class constraints, and scale index."""

from __future__ import annotations

import numpy as np

from lib.config import BlockClass, CodecConfig, QuantMode

_SCALE_FORMULAS = ("inverse", "literal", "tm5")


def reference_activity(activity: np.ndarray, eps: float = 1e-6) -> float:
    """
    Input:  activity - float (nby, nbx).
    Output: A_avg = max(mean(activity), eps) over all luma blocks of THIS image (agreed).
            Encoder-only: the decoder never needs A_avg because scales are transmitted.
    """
    activity = np.asarray(activity, dtype=np.float64)
    if activity.size == 0:
        raise ValueError("activity map is empty")
    return max(float(activity.mean()), float(eps))


def activity_scale(activity: np.ndarray, a_avg: float, formula: str = "inverse") -> np.ndarray:
    """
    Input:  activity - float (nby, nbx); a_avg - from reference_activity();
            formula  - cfg.scale_formula.
    Output: float64 scale (nby, nbx):
              "inverse" (default): (A + A_avg) / (2 * A_avg)  -> 0.5 at A=0, 1 at A=A_avg
              "literal":           2 * A_avg / (A + A_avg)    -> proposal as printed
              "tm5":     (2A + A_avg) / (A + 2 * A_avg)       -> MPEG-2 Test Model 5
                         normalized activity, range (0.5, 2), 1 at A = A_avg
            Not yet clipped; apply_class_constraints / scale_to_index clip to the table.
    """
    if formula not in _SCALE_FORMULAS:
        raise ValueError(f"unknown scale formula {formula!r}")
    if not a_avg > 0:
        raise ValueError(f"a_avg must be positive, got {a_avg}")
    activity = np.asarray(activity, dtype=np.float64)
    if formula == "inverse":
        return (activity + a_avg) / (2.0 * a_avg)
    if formula == "tm5":
        return (2.0 * activity + a_avg) / (activity + 2.0 * a_avg)
    return (2.0 * a_avg) / (activity + a_avg)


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
    scale = np.asarray(scale, dtype=np.float64)
    class_map = np.asarray(class_map)
    if scale.shape != class_map.shape:
        raise ValueError(f"shape mismatch: {scale.shape} vs {class_map.shape}")
    if cfg.quant_mode != QuantMode.ACTIVITY_ONLY:
        scale = np.where(class_map == BlockClass.FLAT, np.minimum(scale, cfg.flat_scale_cap), scale)
    return np.clip(scale, cfg.scale_min, cfg.scale_max)


def scale_to_index(scale: np.ndarray, table: np.ndarray) -> np.ndarray:
    """
    Input:  scale - float (nby, nbx); table - lib.sideinfo.scale_table(...).
    Output: uint8 (nby, nbx), index of the nearest table entry in log domain.
    """
    scale = np.asarray(scale, dtype=np.float64)
    table = np.asarray(table, dtype=np.float64)
    if table.ndim != 1 or not (1 <= table.size <= 256) or np.any(table <= 0):
        raise ValueError("table must be a 1-D array of 1..256 positive values")
    if not np.all(np.isfinite(scale)) or np.any(scale <= 0):
        raise ValueError("scale values must be finite and positive")
    dist = np.abs(np.log(scale)[..., None] - np.log(table))
    return np.argmin(dist, axis=-1).astype(np.uint8)
