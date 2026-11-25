# OWNER: Gopal
"""Bjøntegaard delta metrics and per-image statistics.

BD-rate (Bjøntegaard, VCEG-M33, 2001): average bitrate difference between two rate-
distortion curves at equal quality. Here, as in current codec practice (JVET CTC), each curve
is interpolated with a piecewise-cubic Hermite (PCHIP) interpolant instead of the original
single cubic polynomial, which misbehaves on irregular curves; method="cubic" gives the
original polyfit version.

    BD-rate  = exp( mean over the overlapping quality range of
                    [ log R_test(D) - log R_ref(D) ] ) - 1          (in %; negative = saves bits)
    BD-PSNR  = mean over the overlapping log-rate range of [ D_test(R) - D_ref(R) ]  (dB)

Both need at least 4 points per curve. Points with non-increasing quality are dropped
(keeping the lower rate for equal quality), since the interpolant needs strictly
monotone abscissae.

Statistics across images: median, bootstrap CI of the median, win count, and the paired
Wilcoxon signed-rank test (scipy) on per-image values against 0.
"""

from __future__ import annotations

import math

import numpy as np
from scipy import integrate, interpolate, stats

_MIN_POINTS = 4


def _clean(x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Sort by x, keep only strictly increasing x (first occurrence)."""
    x, y = np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64)
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    order = np.lexsort((y, x))
    x, y = x[order], y[order]
    keep = np.concatenate([[True], np.diff(x) > 0]) if x.size else np.array([], bool)
    return x[keep], y[keep]


def _avg_diff(x1, y1, x2, y2, method: str) -> float | None:
    """Mean of (y2 - y1) over the overlap of the x ranges of two curves."""
    x1, y1 = _clean(x1, y1)
    x2, y2 = _clean(x2, y2)
    if min(x1.size, x2.size) < _MIN_POINTS:
        return None
    lo, hi = max(x1.min(), x2.min()), min(x1.max(), x2.max())
    if not hi > lo:
        return None
    if method == "pchip":
        f1 = interpolate.PchipInterpolator(x1, y1)
        f2 = interpolate.PchipInterpolator(x2, y2)
        area1 = integrate.quad(f1, lo, hi, limit=200)[0]
        area2 = integrate.quad(f2, lo, hi, limit=200)[0]
    elif method == "cubic":
        p1, p2 = np.polyint(np.polyfit(x1, y1, 3)), np.polyint(np.polyfit(x2, y2, 3))
        area1 = np.polyval(p1, hi) - np.polyval(p1, lo)
        area2 = np.polyval(p2, hi) - np.polyval(p2, lo)
    else:
        raise ValueError(f"unknown method {method!r}")
    return float((area2 - area1) / (hi - lo))


def bd_rate(
    rate_ref, dist_ref, rate_test, dist_test, method: str = "pchip"
) -> float | None:
    """
    Input:  rate_* - bitrates (e.g. bpp, > 0); dist_* - quality (PSNR, SSIM, ...: higher is
            better) of the reference and test curves; method - "pchip" | "cubic".
    Output: BD-rate of test vs reference in percent (negative = fewer bits for the same
            quality), or None if the curves do not overlap or have < 4 usable points.
    """
    r1, r2 = np.asarray(rate_ref, float), np.asarray(rate_test, float)
    if np.any(r1 <= 0) or np.any(r2 <= 0):
        raise ValueError("rates must be positive")
    diff = _avg_diff(dist_ref, np.log(r1), dist_test, np.log(r2), method)
    return None if diff is None else (math.exp(diff) - 1.0) * 100.0


def bd_quality(
    rate_ref, dist_ref, rate_test, dist_test, method: str = "pchip"
) -> float | None:
    """
    Input:  as bd_rate.
    Output: average quality difference (test - reference) at equal rate, e.g. BD-PSNR in
            dB; None if the curves do not overlap or have < 4 usable points.
    """
    r1, r2 = np.asarray(rate_ref, float), np.asarray(rate_test, float)
    if np.any(r1 <= 0) or np.any(r2 <= 0):
        raise ValueError("rates must be positive")
    return _avg_diff(np.log(r1), dist_ref, np.log(r2), dist_test, method)


def bootstrap_ci(
    values, statistic=np.median, n_resamples: int = 10_000, level: float = 0.95, seed: int = 0
) -> tuple[float, float]:
    """Percentile bootstrap confidence interval of statistic(values) (fixed seed)."""
    values = np.asarray(values, dtype=np.float64)
    values = values[np.isfinite(values)]
    if values.size == 0:
        raise ValueError("no finite values")
    rng = np.random.default_rng(seed)
    samples = rng.choice(values, size=(n_resamples, values.size), replace=True)
    try:
        stats_ = np.asarray(statistic(samples, axis=1), dtype=np.float64)  # numpy reductions
    except TypeError:
        stats_ = np.apply_along_axis(statistic, 1, samples)
    alpha = (1.0 - level) / 2.0
    return float(np.quantile(stats_, alpha)), float(np.quantile(stats_, 1.0 - alpha))


def summarize(values, lower_is_better: bool = True, seed: int = 0) -> dict:
    """
    Input:  per-image values of a paired difference metric (e.g. BD-rate %, where lower
            is better; or BD-PSNR, where higher is better).
    Output: {"n", "median", "mean", "ci_low", "ci_high", "wins", "p_wilcoxon"}.
            wins counts images where the test method is better (value < 0 for
            lower_is_better, > 0 otherwise). p_wilcoxon is the two-sided Wilcoxon
            signed-rank p-value against 0 (None for fewer than 6 images, where the test
            cannot reach p < 0.05, or when all values are 0).
    """
    values = np.asarray([v for v in values if v is not None], dtype=np.float64)
    values = values[np.isfinite(values)]
    if values.size == 0:
        return {"n": 0, "median": None, "mean": None, "ci_low": None, "ci_high": None,
                "wins": 0, "p_wilcoxon": None}  # fmt: skip
    lo, hi = bootstrap_ci(values, seed=seed)
    wins = int(np.sum(values < 0) if lower_is_better else np.sum(values > 0))
    p = None
    if values.size >= 6 and np.any(values != 0):
        p = float(stats.wilcoxon(values).pvalue)
    return {
        "n": int(values.size),
        "median": float(np.median(values)),
        "mean": float(values.mean()),
        "ci_low": lo,
        "ci_high": hi,
        "wins": wins,
        "p_wilcoxon": p,
    }
