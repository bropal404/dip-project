# OWNER: Gopal
"""Rate control: pick the quality setting that hits a target bitrate.

The codec has one rate knob, the integer IJG quality 1..100. encode_to_target() binary-
searches it for the highest quality whose TOTAL file size (header + side info + payload)
is at or below the target bpp.

Monotonicity: bpp is almost always non-decreasing in quality, but adaptive modes can have
small non-monotonic steps (scales are quantized to a table). The search keeps the invariant
bpp(lo) <= target < bpp(hi), so the result q always satisfies
    bpp(q) <= target   and   bpp(q + 1) > target   (or q == 100),
i.e. it is a boundary of the feasible set; under monotonicity it is the maximum.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass

import numpy as np

from encoder.pipeline import encode_image
from lib.config import CodecConfig

_Q_MIN, _Q_MAX = 1, 100


def total_bpp(n_bytes: int, height: int, width: int) -> float:
    """Bits per pixel of a whole file (same definition as evaluation.metrics.bpp)."""
    return 8.0 * n_bytes / (height * width)


@dataclass(frozen=True)
class RateResult:
    data: bytes
    info: dict
    quality: int
    bpp: float
    n_encodes: int  # encodes actually run (cache misses)


def encode_to_target(
    rgb: np.ndarray,
    cfg: CodecConfig,
    target_bpp: float,
    cache: dict[int, tuple[bytes, dict]] | None = None,
) -> RateResult:
    """
    Input:  rgb - uint8 (H, W, 3); cfg - codec config (its quality is ignored);
            target_bpp - positive target in bits per pixel (total file size);
            cache - optional {quality: (bytes, info)} shared across calls for the same
                    image and config (e.g. a sweep over several targets).
    Output: RateResult for the chosen quality (see module doc).
            Raise ValueError if target_bpp <= 0 or even quality 1 is above the target.
    """
    if not (target_bpp > 0 and np.isfinite(target_bpp)):
        raise ValueError(f"target_bpp must be positive and finite, got {target_bpp}")
    cache = {} if cache is None else cache
    height, width = rgb.shape[:2]
    misses = 0

    def run(quality: int) -> tuple[bytes, dict, float]:
        nonlocal misses
        if quality not in cache:
            cache[quality] = encode_image(rgb, dataclasses.replace(cfg, quality=quality))
            misses += 1
        data, info = cache[quality]
        return data, info, total_bpp(len(data), height, width)

    if run(_Q_MIN)[2] > target_bpp:
        raise ValueError(
            f"target {target_bpp} bpp is below the smallest achievable rate "
            f"({run(_Q_MIN)[2]:.4f} bpp at quality {_Q_MIN})"
        )
    lo, hi = _Q_MIN, _Q_MAX
    if run(hi)[2] <= target_bpp:
        lo = hi
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if run(mid)[2] <= target_bpp:
            lo = mid
        else:
            hi = mid
    data, info, rate = run(lo)
    return RateResult(data=data, info=info, quality=lo, bpp=rate, n_encodes=misses)
