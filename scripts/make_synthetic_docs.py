# OWNER: Ujjwal (ported to main from the ujjwal branch, 2026-12-02)
"""Synthetic document pages with exact ground-truth text, for the document category.

Usage:
    uv run python -m scripts.make_synthetic_docs --out data/documents \\
        --manifest data/manifest_docs.csv --n-test 8 --n-calibration 2

Each page is 640x800 RGB, generated deterministically from (SEED, split, index):
    * one of 6 plain system fonts (DejaVu Sans/Serif/Sans Mono, Liberation Sans/Serif/Mono);
    * body text 11-22 px, a heading 1.4x larger;
    * paragraphs of words from a fixed vocabulary, plus "form" lines with prices, dates
      and IDs (digits and punctuation are what OCR gets wrong first);
    * every third page has one paragraph in a dark colour (blue or red) instead of black;
    * white or lightly textured paper (same recipe as scripts/make_synthetic_text.py).
Outputs per page: <stem>.png, <stem>.txt (exactly the drawn lines, top to bottom) and one
meta.json per split (font, sizes, background for every page). Calibration and test pages
use different random streams, so no page or text is shared between splits.

Like the synthetic text set, this is controlled evidence (layout and fonts of real
documents, exact ground truth); it is not a substitute for real scans.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy import ndimage

from scripts.make_dataset import write_manifest

SEED = 20261202
WIDTH, HEIGHT = 640, 800
MARGIN = 28
CATEGORY = "document"
BODY_SIZES = (11, 22)  # inclusive range, px
FONT_DIRS = (Path("/usr/share/fonts/truetype/dejavu"), Path("/usr/share/fonts/truetype/liberation"))
FONTS = (
    "DejaVuSans.ttf",
    "DejaVuSerif.ttf",
    "DejaVuSansMono.ttf",
    "LiberationSans-Regular.ttf",
    "LiberationSerif-Regular.ttf",
    "LiberationMono-Regular.ttf",
)
COLOURS = ((20, 40, 140), (150, 20, 20))
_VOCAB = (
    "the of and to in for on with by from at as report quarterly review budget account "
    "summary policy service customer order delivery payment invoice section page figure "
    "table result method data value total amount balance period office manager approval "
    "request schedule project contract department annual meeting notice record update "
    "please note that this document was prepared reviewed signed received issued filed "
    "during before after within under above every each other new final draft revised"
).split()
_FORM_LABELS = ("Invoice No.", "Order ID", "Account", "Reference", "Ticket", "Receipt")
_FORM_FIELDS = ("Amount", "Total", "Balance", "Tax", "Fee")


def font_path(name: str) -> Path:
    """Absolute path of one of FONTS; raise FileNotFoundError if it is not installed."""
    for d in FONT_DIRS:
        if (d / name).exists():
            return d / name
    raise FileNotFoundError(f"font {name} not found in {[str(d) for d in FONT_DIRS]}")


def _sentence(rng: np.random.Generator, n_min: int = 8, n_max: int = 16) -> str:
    words = list(rng.choice(_VOCAB, size=int(rng.integers(n_min, n_max + 1))))
    words[0] = words[0].capitalize()
    return " ".join(words) + "."


def _form_line(rng: np.random.Generator) -> str:
    label = _FORM_LABELS[int(rng.integers(len(_FORM_LABELS)))]
    field = _FORM_FIELDS[int(rng.integers(len(_FORM_FIELDS)))]
    ident = f"{chr(65 + int(rng.integers(26)))}{chr(65 + int(rng.integers(26)))}-{int(rng.integers(10000, 99999))}"
    date = f"{int(rng.integers(1, 29)):02d}/{int(rng.integers(1, 13)):02d}/{int(rng.integers(2019, 2027))}"
    amount = f"{int(rng.integers(10, 99999)):,}.{int(rng.integers(0, 100)):02d}"
    return f"{label} {ident}  Date: {date}  {field}: Rs {amount}"


def _wrap(draw: ImageDraw.ImageDraw, text: str, font, width: int) -> list[str]:
    lines, line = [], ""
    for word in text.split():
        candidate = f"{line} {word}".strip()
        if line and draw.textlength(candidate, font=font) > width:
            lines.append(line)
            line = word
        else:
            line = candidate
    return lines + ([line] if line else [])


def render_page(seed: int) -> tuple[np.ndarray, str, dict]:
    """
    Input:  seed - page seed (everything on the page is a function of it).
    Output: (uint8 RGB (HEIGHT, WIDTH, 3), reference text of exactly the drawn lines,
             metadata dict: font, body_px, heading_px, background, coloured).
    """
    rng = np.random.default_rng(seed)
    font_name = FONTS[int(rng.integers(len(FONTS)))]
    body_px = int(rng.integers(BODY_SIZES[0], BODY_SIZES[1] + 1))
    heading_px = int(round(1.4 * body_px))
    kind = "textured" if rng.random() < 0.5 else "white"
    coloured = seed % 3 == 0
    body = ImageFont.truetype(str(font_path(font_name)), body_px)
    heading = ImageFont.truetype(str(font_path(font_name)), heading_px)

    image = Image.fromarray(_paper(kind, seed)).convert("RGB")
    draw = ImageDraw.Draw(image)
    usable = WIDTH - 2 * MARGIN
    drawn: list[str] = []
    y = MARGIN
    bottom = HEIGHT - MARGIN

    def put(lines: list[str], font, size: int, fill: tuple[int, int, int]) -> bool:
        nonlocal y
        step = int(round(1.45 * size))
        for line in lines:
            if y + step > bottom:
                return False
            draw.text((MARGIN, y), line, fill=fill, font=font)
            drawn.append(line)
            y += step
        return True

    black = (20, 20, 20)
    colour_paragraph = int(rng.integers(1, 3)) if coloured else -1
    title = " ".join(w.capitalize() for w in rng.choice(_VOCAB, size=int(rng.integers(3, 6))))
    ok = put([title], heading, heading_px, black)
    paragraph = 0
    while ok:
        y += body_px // 2
        if rng.random() < 0.3:  # a short block of form lines (lines too wide are dropped)
            form = [_form_line(rng) for _ in range(int(rng.integers(2, 4)))]
            form = [f for f in form if draw.textlength(f, font=body) <= usable]
            ok = put(form, body, body_px, black)
            continue
        text = " ".join(_sentence(rng) for _ in range(int(rng.integers(2, 4))))
        fill = COLOURS[paragraph % 2] if paragraph == colour_paragraph else black
        ok = put(_wrap(draw, text, body, usable), body, body_px, fill)
        paragraph += 1
    meta = {"font": font_name, "body_px": body_px, "heading_px": heading_px,
            "background": kind, "coloured": coloured}  # fmt: skip
    return np.asarray(image), "\n".join(drawn) + "\n", meta


def _paper(kind: str, seed: int) -> np.ndarray:
    """uint8 (HEIGHT, WIDTH) paper, same recipe as scripts/make_synthetic_text.background."""
    if kind == "white":
        return np.full((HEIGHT, WIDTH), 255, dtype=np.uint8)
    rng = np.random.default_rng(seed)
    noise = ndimage.gaussian_filter(rng.normal(0.0, 1.0, (HEIGHT, WIDTH)), 6.0)
    noise *= 12.0 / max(float(np.abs(noise).max()), 1e-9)
    yy, xx = np.mgrid[0:HEIGHT, 0:WIDTH]
    gradient = -18.0 * (xx / WIDTH + yy / HEIGHT) / 2.0
    return np.clip(np.round(232.0 + noise + gradient), 0, 255).astype(np.uint8)


def generate(out_dir: str | Path, n_test: int = 8, n_calibration: int = 2) -> list[dict]:
    """
    Input:  out_dir - images go to <out_dir>/<split>/doc_<split>_<index>.png (+ .txt);
            n_test, n_calibration - number of pages per split.
    Output: manifest rows (path, category "document", split, reference).
    """
    out_dir = Path(out_dir)
    rows = []
    for split, n, offset in (("calibration", n_calibration, 0), ("test", n_test, 10_000)):
        meta = {}
        for i in range(n):
            rgb, reference, info = render_page(SEED + offset + i)
            path = out_dir / split / f"doc_{split}_{i:03d}.png"
            path.parent.mkdir(parents=True, exist_ok=True)
            Image.fromarray(rgb).save(path)
            path.with_suffix(".txt").write_text(reference)
            meta[path.name] = info
            rows.append({"path": path.as_posix(), "category": CATEGORY, "split": split,
                         "reference": path.with_suffix(".txt").as_posix()})  # fmt: skip
        if n:
            (out_dir / split / "meta.json").write_text(json.dumps(meta, indent=2))
    return rows


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="make_synthetic_docs", description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=Path("data/documents"))
    parser.add_argument("--manifest", type=Path, default=Path("data/manifest_docs.csv"))
    parser.add_argument("--n-test", type=int, default=8)
    parser.add_argument("--n-calibration", type=int, default=2)
    args = parser.parse_args(argv)
    if args.n_test < 0 or args.n_calibration < 0:
        print("error: page counts must be >= 0", file=sys.stderr)
        return 2
    try:
        rows = generate(args.out, args.n_test, args.n_calibration)
    except FileNotFoundError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    write_manifest(rows, args.manifest)
    print(f"wrote {len(rows)} pages and {args.manifest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
