# OWNER: Gopal
"""Turn results.csv into the report tables (BD statistics, matched-bitrate, legibility, ...).

Every function takes the parsed rows of results.csv (load_results) and returns a list of
flat dicts, so tables can be written as CSV and as Markdown (write_table).

Conventions:
  * BD metrics use the QUALITY sweep (9 points per curve); matched-bitrate tables use the
    TARGET sweep (rate-controlled, bpp <= target).
  * BD-rate is computed per image and then summarized across images (median, bootstrap
    95% CI of the median, wins, Wilcoxon p) - never on averaged curves.
  * For GMSD (lower is better) BD uses -GMSD so that "negative BD-rate = better" holds.
  * rate_key="bpp_no_side" removes the side-info bits from the rate (load_results derives
    it): an "oracle" bound on what the quantization ALLOCATION alone achieves if side info
    were free. It is a diagnostic, never a claim about a real codec.
"""

from __future__ import annotations

import csv
import re
from collections import defaultdict
from pathlib import Path

import numpy as np

from evaluation.bdrate import bd_quality, bd_rate, summarize

_NUMERIC = {
    "target_bpp", "quality", "total_bytes", "side_info_bytes", "bpp", "side_info_fraction",
    "psnr", "y_psnr", "ssim", "ms_ssim", "gmsd", "blocking", "blocking_ratio", "ringing",
    "psnr_flat", "psnr_edge", "psnr_texture", "ssim_flat", "ssim_edge", "ssim_texture",
    "bpp_side", "bpp_luma_flat", "bpp_luma_edge", "bpp_luma_texture", "bpp_chroma",
    "n_edge_directional", "bpp_bilevel", "bilevel_fraction", "cer", "wer", "encode_s", "decode_s", "factor", "bd_rate",
    "psnr_gt_background", "psnr_gt_text", "psnr_gt_picture",
    "ssim_gt_background", "ssim_gt_text", "ssim_gt_picture",
}  # fmt: skip
_LOWER_IS_BETTER = {"gmsd", "blocking", "blocking_ratio", "ringing", "cer", "wer"}
_FONT = re.compile(r"text_(?P<bg>[a-z]+)_(?P<size>\d+)px")


def load_results(path: str | Path) -> list[dict]:
    """Rows of a results CSV with numeric columns converted (empty -> None)."""
    with open(path, newline="") as fh:
        rows = list(csv.DictReader(fh))
    for r in rows:
        for k in list(r):
            if k in _NUMERIC:
                r[k] = None if r[k] in ("", None) else float(r[k])
        if r.get("bpp") is not None:
            r["bpp_no_side"] = r["bpp"] - (r.get("bpp_side") or 0.0)
    return rows


def _curve(rows: list[dict], metric: str, rate_key: str = "bpp") -> tuple[np.ndarray, np.ndarray]:
    pts = [(r[rate_key], r[metric]) for r in rows if r[metric] is not None]
    pts.sort()
    rate = np.array([p[0] for p in pts])
    dist = np.array([p[1] for p in pts])
    if metric in _LOWER_IS_BETTER:
        dist = -dist
    return rate, dist


def per_image_bd(
    rows: list[dict], ref: str, test: str, metric: str, rate_key: str = "bpp"
) -> dict[str, dict]:
    """
    Output: {image: {"category", "bd_rate", "bd_quality"}} for every image that has both
            configs in the quality sweep (values None where the curves do not overlap).
    """
    groups: dict = defaultdict(lambda: defaultdict(list))
    category = {}
    for r in rows:
        if r["sweep"] == "quality" and r["config"] in (ref, test):
            groups[r["image"]][r["config"]].append(r)
            category[r["image"]] = r["category"]
    out = {}
    for image, by_config in groups.items():
        if ref not in by_config or test not in by_config:
            continue
        r1, d1 = _curve(by_config[ref], metric, rate_key)
        r2, d2 = _curve(by_config[test], metric, rate_key)
        out[image] = {
            "category": category[image],
            "bd_rate": bd_rate(r1, d1, r2, d2),
            "bd_quality": bd_quality(r1, d1, r2, d2),
        }
    return out


def bd_summary(
    rows: list[dict], ref: str, configs: list[str], metrics: list[str], rate_key: str = "bpp"
) -> list[dict]:
    """
    Output: one row per (category, config, metric): n, median / CI / wins / Wilcoxon p of
            per-image BD-rate (%), and median BD-quality (metric units, sign so that
            positive = better).
    """
    table = []
    for config in configs:
        if config == ref:
            continue
        for metric in metrics:
            per = per_image_bd(rows, ref, config, metric, rate_key)
            by_cat: dict = defaultdict(list)
            for v in per.values():
                by_cat[v["category"]].append(v)
            for cat, values in sorted(by_cat.items()):
                s = summarize([v["bd_rate"] for v in values], lower_is_better=True)
                q = [v["bd_quality"] for v in values if v["bd_quality"] is not None]
                table.append(
                    {
                        "category": cat,
                        "config": config,
                        "metric": metric,
                        "n": s["n"],
                        "bd_rate_median": s["median"],
                        "ci_low": s["ci_low"],
                        "ci_high": s["ci_high"],
                        "wins": s["wins"],
                        "p_wilcoxon": s["p_wilcoxon"],
                        "bd_quality_median": float(np.median(q)) if q else None,
                    }
                )
    return table


def _mean(values) -> float | None:
    values = [v for v in values if v is not None and np.isfinite(v)]
    return float(np.mean(values)) if values else None


def matched_table(rows: list[dict], metrics: list[str]) -> list[dict]:
    """Mean of each metric per (category, target_bpp, config) over the target sweep."""
    groups: dict = defaultdict(list)
    for r in rows:
        if r["sweep"] == "target":
            groups[r["category"], r["target_bpp"], r["config"]].append(r)
    out = []
    for (cat, target, config), rs in sorted(groups.items()):
        row = {"category": cat, "target_bpp": target, "config": config, "n": len(rs)}
        row["bpp"] = _mean(r["bpp"] for r in rs)
        for m in metrics:
            row[m] = _mean(r[m] for r in rs)
        out.append(row)
    return out


def font_info(image_path: str) -> tuple[str, int] | None:
    """(background, font size px) parsed from a synthetic text file name, or None."""
    m = _FONT.search(Path(image_path).stem)
    return (m["bg"], int(m["size"])) if m else None


def legibility(rows: list[dict], threshold: float = 0.10) -> list[dict]:
    """
    Minimum legible font size: for each (config, target_bpp, background), the smallest
    font size s such that CER <= threshold for s AND every larger tested size (so a lucky
    small size does not count). None if no size qualifies.
    """
    groups: dict = defaultdict(dict)
    for r in rows:
        info = font_info(r["image"])
        if r["sweep"] != "target" or info is None or r["cer"] is None:
            continue
        bg, size = info
        groups[r["config"], r["target_bpp"], bg][size] = r["cer"]
    out = []
    for (config, target, bg), by_size in sorted(groups.items()):
        legible = None
        for size in sorted(by_size, reverse=True):
            if by_size[size] > threshold:
                break
            legible = size
        out.append(
            {
                "config": config,
                "target_bpp": target,
                "background": bg,
                "min_legible_px": legible,
                "mean_cer": _mean(by_size.values()),
            }
        )
    return out


def originals_legibility(path: str | Path, threshold: float = 0.10) -> list[dict]:
    """Same rule as legibility() on the uncompressed images (originals.csv)."""
    rows = load_results(path) if Path(path).exists() else []
    by_bg: dict = defaultdict(dict)
    for r in rows:
        info = font_info(r["image"])
        if info and r["cer"] is not None:
            by_bg[info[0]][info[1]] = r["cer"]
    out = []
    for bg, by_size in sorted(by_bg.items()):
        legible = None
        for size in sorted(by_size, reverse=True):
            if by_size[size] > threshold:
                break
            legible = size
        out.append({"background": bg, "min_legible_px": legible, "mean_cer": _mean(by_size.values())})
    return out


def bit_allocation(rows: list[dict]) -> list[dict]:
    """Mean bpp spent per reference class (luma), side info and chroma, at each target."""
    parts = ["bpp_luma_flat", "bpp_luma_edge", "bpp_luma_texture", "bpp_side", "bpp_chroma"]
    groups: dict = defaultdict(list)
    for r in rows:
        if r["sweep"] == "target" and r["mode"] != "libjpeg":
            groups[r["category"], r["target_bpp"], r["config"]].append(r)
    out = []
    for (cat, target, config), rs in sorted(groups.items()):
        row = {"category": cat, "target_bpp": target, "config": config}
        for p in parts + ["psnr_flat", "psnr_edge", "psnr_texture"]:
            row[p] = _mean(r[p] for r in rs)
        out.append(row)
    return out


def filter_effect(rows: list[dict], without: str, with_: str) -> list[dict]:
    """Paired effect of post-filters (same bitstream decoded twice) at each target."""
    metrics = ["y_psnr", "ssim", "blocking", "blocking_ratio", "ringing", "psnr_edge", "psnr_texture"]
    by_key: dict = {}
    for r in rows:
        if r["sweep"] == "target" and r["config"] in (without, with_):
            by_key[r["image"], r["target_bpp"], r["config"]] = r
    groups: dict = defaultdict(lambda: defaultdict(list))
    for (image, target, config), r in by_key.items():
        if config != with_ or (image, target, without) not in by_key:
            continue
        base = by_key[image, target, without]
        for m in metrics:
            if r[m] is not None and base[m] is not None:
                groups[r["category"], target][m].append((base[m], r[m]))
    out = []
    for (cat, target), by_metric in sorted(groups.items()):
        row = {"category": cat, "target_bpp": target}
        for m in metrics:
            pairs = by_metric.get(m, [])
            row[f"{m}_off"] = _mean(p[0] for p in pairs)
            row[f"{m}_on"] = _mean(p[1] for p in pairs)
        out.append(row)
    return out


def bilevel_usage(rows: list[dict]) -> list[dict]:
    """Share of luma blocks coded bi-level and bpp of the BILEVEL section, target sweep."""
    groups: dict = defaultdict(list)
    for r in rows:
        if r["sweep"] == "target" and (r.get("bilevel_fraction") or 0) > 0:
            groups[r["category"], r["config"], r["target_bpp"]].append(r)
    return [
        {
            "category": cat,
            "config": config,
            "target_bpp": target,
            "bilevel_fraction": _mean(r["bilevel_fraction"] for r in rs),
            "bpp_bilevel": _mean(r["bpp_bilevel"] for r in rs),
            "bpp": _mean(r["bpp"] for r in rs),
        }
        for (cat, config, target), rs in sorted(groups.items())
    ]


def overhead_table(rows: list[dict]) -> list[dict]:
    """Mean side-info fraction and bpp per (category, config, quality) in the quality sweep."""
    groups: dict = defaultdict(list)
    for r in rows:
        if r["sweep"] == "quality" and r["mode"] != "libjpeg":
            groups[r["category"], r["config"], r["quality"]].append(r)
    return [
        {
            "category": cat,
            "config": config,
            "quality": q,
            "bpp": _mean(r["bpp"] for r in rs),
            "bpp_side": _mean(r["bpp_side"] for r in rs),
            "side_info_fraction": _mean(r["side_info_fraction"] for r in rs),
        }
        for (cat, config, q), rs in sorted(groups.items())
    ]


def _fmt(value) -> str:
    if value is None:
        return "–"
    if isinstance(value, float):
        if value != 0 and abs(value) < 0.01:
            return f"{value:.1e}"
        return f"{value:.3f}" if abs(value) < 10 else f"{value:.2f}"
    return str(value)


def write_table(rows: list[dict], path: str | Path, title: str = "") -> tuple[Path, Path]:
    """Write rows as <path>.csv and <path>.md (Markdown table). Returns both paths."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    columns = list(rows[0]) if rows else []
    csv_path = path.with_suffix(".csv")
    with open(csv_path, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)
    lines = [f"### {title}", ""] if title else []
    if rows:
        lines.append("| " + " | ".join(columns) + " |")
        lines.append("|" + "---|" * len(columns))
        lines += ["| " + " | ".join(_fmt(r[c]) for c in columns) + " |" for r in rows]
    else:
        lines.append("_no data_")
    md_path = path.with_suffix(".md")
    md_path.write_text("\n".join(lines) + "\n")
    return csv_path, md_path
