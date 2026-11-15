# OWNER: Ujjwal
"""Bjøntegaard metrics (BD-rate, BD-PSNR-style BD-metric) and per-category summary tables.

Codec configurations are compared at matched bitrate: each (image, config) rate-distortion curve
is fitted with a monotone PCHIP interpolant and integrated over the interval where both curves
overlap. Summaries are computed per image against that image's anchor curve, then averaged per
category, and written as CSV + Markdown.
"""

from __future__ import annotations

import csv
import math
from collections import defaultdict
from collections.abc import Iterable, Sequence
from pathlib import Path

import numpy as np
from scipy.interpolate import PchipInterpolator

MIN_POINTS = 4
_STRING_COLUMNS = {"image", "category", "config"}
_INT_COLUMNS = {"quality"}
_CATEGORY_METRICS = ("bpp", "psnr", "y_psnr", "ssim", "blocking", "side_info_fraction", "cer")
_BD_METRICS = ("psnr", "y_psnr", "ssim")
_DB_METRICS = {"psnr", "y_psnr"}


def _curve(x: Sequence[float], y: Sequence[float], x_name: str, label: str) -> PchipInterpolator:
    """Validate one curve, sort by x and fit a PCHIP interpolant (x strictly increasing)."""
    xa = np.asarray(x, dtype=np.float64).ravel()
    ya = np.asarray(y, dtype=np.float64).ravel()
    if xa.shape != ya.shape:
        raise ValueError(f"{label} curve: rate and metric lengths differ ({xa.size} vs {ya.size})")
    if xa.size < MIN_POINTS:
        raise ValueError(f"{label} curve: need at least {MIN_POINTS} points, got {xa.size}")
    if not (np.all(np.isfinite(xa)) and np.all(np.isfinite(ya))):
        raise ValueError(f"{label} curve: all values must be finite")
    order = np.argsort(xa, kind="stable")
    xa, ya = xa[order], ya[order]
    if np.any(np.diff(xa) <= 0):
        dups = sorted({float(v) for v in xa[1:][np.diff(xa) <= 0]})
        raise ValueError(
            f"{label} curve: duplicate {x_name} values {dups}; "
            "x must be strictly increasing (points are not dropped silently)"
        )
    return PchipInterpolator(xa, ya, extrapolate=False)


def _check_rates(rate: Sequence[float], label: str) -> np.ndarray:
    r = np.asarray(rate, dtype=np.float64).ravel()
    if not np.all(np.isfinite(r)):
        raise ValueError(f"{label} curve: all values must be finite")
    if np.any(r <= 0):
        raise ValueError(f"{label} curve: rates must be > 0")
    return r


def _avg_diff(f_anchor: PchipInterpolator, f_test: PchipInterpolator) -> float:
    """Mean of (f_test - f_anchor) over the overlapping x interval."""
    lo = max(float(f_anchor.x[0]), float(f_test.x[0]))
    hi = min(float(f_anchor.x[-1]), float(f_test.x[-1]))
    if not hi > lo:
        raise ValueError(f"curves do not overlap (interval [{lo:.6g}, {hi:.6g}] is empty)")
    return (float(f_test.integrate(lo, hi)) - float(f_anchor.integrate(lo, hi))) / (hi - lo)


def bd_rate(
    rate_anchor: Sequence[float],
    metric_anchor: Sequence[float],
    rate_test: Sequence[float],
    metric_test: Sequence[float],
) -> float:
    """
    Input:  rate_anchor, metric_anchor - anchor RD curve (rate > 0, e.g. bpp; metric, e.g. PSNR);
            rate_test, metric_test - test RD curve. At least 4 finite points each.
    Output: Bjøntegaard delta-rate in percent: average rate change of test vs anchor at equal
            metric over the overlapping metric range. Negative = test needs fewer bits.
            Raises ValueError on too few / non-finite points, rate <= 0, duplicate metric
            values, or no metric overlap.
    """
    ra = _check_rates(rate_anchor, "anchor")
    rt = _check_rates(rate_test, "test")
    f_anchor = _curve(metric_anchor, np.log10(ra), "metric", "anchor")
    f_test = _curve(metric_test, np.log10(rt), "metric", "test")
    return (10.0 ** _avg_diff(f_anchor, f_test) - 1.0) * 100.0


def bd_metric(
    rate_anchor: Sequence[float],
    metric_anchor: Sequence[float],
    rate_test: Sequence[float],
    metric_test: Sequence[float],
) -> float:
    """
    Input:  rate_anchor, metric_anchor - anchor RD curve; rate_test, metric_test - test curve.
            At least 4 finite points each, rates > 0.
    Output: Bjøntegaard delta of the metric (BD-PSNR style) at equal rate, averaged over the
            overlapping log10(rate) range, in the metric's units. Positive = test better.
            Raises ValueError on too few / non-finite points, rate <= 0, duplicate rates, or
            no rate overlap.
    """
    ra = _check_rates(rate_anchor, "anchor")
    rt = _check_rates(rate_test, "test")
    f_anchor = _curve(np.log10(ra), metric_anchor, "rate", "anchor")
    f_test = _curve(np.log10(rt), metric_test, "rate", "test")
    return _avg_diff(f_anchor, f_test)


def _parse(column: str, value: str | None) -> object:
    if value is None or value.strip() == "":
        return None
    if column in _STRING_COLUMNS:
        return value
    if column in _INT_COLUMNS:
        return int(float(value))
    try:
        return float(value)
    except ValueError:
        return value


def load_results(results_csv: str | Path) -> list[dict]:
    """
    Input:  results_csv - CSV written by evaluation.experiments.run_sweep.
    Output: list of row dicts; image/category/config kept as strings, quality as int, other
            numeric cells as float; empty cells become None. Missing columns are simply absent.
    """
    with open(results_csv, newline="") as fh:
        return [{k: _parse(k, v) for k, v in row.items()} for row in csv.DictReader(fh)]


def _num(row: dict, key: str) -> float | None:
    value = row.get(key)
    if value is None or isinstance(value, str):
        return None
    value = float(value)
    return value if math.isfinite(value) else None


def _category(row: dict) -> str:
    return row.get("category") or "all"


def _mean(values: Iterable[float]) -> float | None:
    values = list(values)
    return float(np.mean(values)) if values else None


def bd_table(
    rows: list[dict], anchor: str = "fixed", metrics: Sequence[str] = ("psnr", "y_psnr", "ssim")
) -> list[dict]:
    """
    Input:  rows - from load_results; anchor - config name used as reference;
            metrics - metric columns to evaluate (missing ones are skipped).
    Output: one dict per (category, non-anchor config) with category, config, n_images and,
            per metric m present in rows, bd_rate_<m> (%, mean over images), bd_<m> (mean
            delta at equal bpp) and n_<m> (images that contributed). Each image is compared to
            its own anchor curve; images lacking the metric or whose BD computation raises
            ValueError are skipped. Values are None when no image qualifies.
    """
    present = [m for m in metrics if any(_num(r, m) is not None for r in rows)]
    # category -> config -> image -> list of rows
    curves: dict = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    for row in rows:
        if row.get("config") is None or row.get("image") is None:
            continue
        curves[_category(row)][row["config"]][row["image"]].append(row)

    def points(image_rows: list[dict], metric: str) -> tuple[list[float], list[float]]:
        pairs = [(_num(r, "bpp"), _num(r, metric)) for r in image_rows]
        pairs = [(b, v) for b, v in pairs if b is not None and v is not None]
        return [b for b, _ in pairs], [v for _, v in pairs]

    table = []
    for category in sorted(curves):
        anchor_curves = curves[category].get(anchor, {})
        for config in sorted(c for c in curves[category] if c != anchor):
            images = curves[category][config]
            out: dict = {"category": category, "config": config, "n_images": len(images)}
            for m in present:
                rates, deltas = [], []
                for image, test_rows in images.items():
                    if image not in anchor_curves:
                        continue
                    rate_a, met_a = points(anchor_curves[image], m)
                    rate_t, met_t = points(test_rows, m)
                    try:
                        r = bd_rate(rate_a, met_a, rate_t, met_t)
                        d = bd_metric(rate_a, met_a, rate_t, met_t)
                    except ValueError:
                        continue
                    rates.append(r)
                    deltas.append(d)
                out[f"bd_rate_{m}"] = _mean(rates)
                out[f"bd_{m}"] = _mean(deltas)
                out[f"n_{m}"] = len(rates)
            table.append(out)
    return table


def category_table(rows: list[dict]) -> list[dict]:
    """
    Input:  rows - from load_results.
    Output: one dict per (category, config, quality) with n_images and the mean of bpp, psnr,
            y_psnr, ssim, blocking, side_info_fraction, cer over images (missing values
            ignored; None if no image has the value).
    """
    groups: dict = defaultdict(list)
    for row in rows:
        if row.get("config") is None or row.get("quality") is None:
            continue
        groups[(_category(row), row["config"], row["quality"])].append(row)
    table = []
    for (category, config, quality), group in sorted(groups.items()):
        out: dict = {
            "category": category,
            "config": config,
            "quality": quality,
            "n_images": len({r.get("image") for r in group}),
        }
        for m in _CATEGORY_METRICS:
            out[m] = _mean(v for v in (_num(r, m) for r in group) if v is not None)
        table.append(out)
    return table


def _fmt(key: str, value: object) -> str:
    """Human-readable cell for Markdown tables."""
    if value is None:
        return "—"
    if isinstance(value, (str, int)):
        return str(value)
    v = float(value)
    if key.startswith("bd_rate_"):
        return f"{v:+.1f} %"
    if key.startswith("bd_"):
        return f"{v:+.2f} dB" if key[3:] in _DB_METRICS else f"{v:+.4f}"
    if key in _DB_METRICS:
        return f"{v:.2f}"
    if key == "ssim":
        return f"{v:.4f}"
    return f"{v:.3f}"


def _csv_cell(value: object) -> object:
    return "" if value is None else value


def _write_csv(path: Path, table: list[dict], columns: list[str]) -> None:
    with open(path, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=columns)
        writer.writeheader()
        for row in table:
            writer.writerow({c: _csv_cell(row.get(c)) for c in columns})


def _md_table(table: list[dict], columns: list[str]) -> list[str]:
    lines = ["| " + " | ".join(columns) + " |", "|" + "---|" * len(columns)]
    for row in table:
        lines.append("| " + " | ".join(_fmt(c, row.get(c)) for c in columns) + " |")
    return lines


def write_summary(
    results_csv: str | Path, out_dir: str | Path, anchor: str = "fixed"
) -> dict[str, Path]:
    """
    Input:  results_csv - CSV from evaluation.experiments.run_sweep; out_dir - output folder
            (created if needed); anchor - reference config for BD metrics.
    Output: {"bd_csv", "bd_md", "category_csv", "category_md"} -> paths of bd_summary.csv,
            bd_summary.md, category_summary.csv, category_summary.md written into out_dir.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = load_results(results_csv)

    bd = bd_table(rows, anchor=anchor, metrics=_BD_METRICS)
    bd_cols = ["category", "config", "n_images"]
    for m in _BD_METRICS:
        if bd and f"bd_rate_{m}" in bd[0]:
            bd_cols += [f"bd_rate_{m}", f"bd_{m}", f"n_{m}"]
    cat = category_table(rows)
    cat_cols = ["category", "config", "quality", "n_images", *_CATEGORY_METRICS]

    paths = {
        "bd_csv": out_dir / "bd_summary.csv",
        "bd_md": out_dir / "bd_summary.md",
        "category_csv": out_dir / "category_summary.csv",
        "category_md": out_dir / "category_summary.md",
    }
    _write_csv(paths["bd_csv"], bd, bd_cols)
    _write_csv(paths["category_csv"], cat, cat_cols)

    md = ["# Bjøntegaard summary", "", f"Source: `{Path(results_csv).name}`", ""]
    for category in sorted({r["category"] for r in bd}):
        md += [
            f"## {category}",
            "",
            f"Anchor: `{anchor}`. BD-rate < 0 = fewer bits than the anchor at equal quality; "
            "BD-metric > 0 = better quality than the anchor at equal bpp. "
            "Means over images; n_* = images used.",
            "",
            *_md_table([r for r in bd if r["category"] == category], bd_cols[1:]),
            "",
        ]
    if not bd:
        md += [f"No non-anchor configs to compare against `{anchor}`.", ""]
    paths["bd_md"].write_text("\n".join(md))

    md = ["# Per-category summary", "", "Means over images at each quality.", ""]
    for category in sorted({r["category"] for r in cat}):
        md += [
            f"## {category}",
            "",
            *_md_table([r for r in cat if r["category"] == category], cat_cols[1:]),
            "",
        ]
    paths["category_md"].write_text("\n".join(md))
    return paths
