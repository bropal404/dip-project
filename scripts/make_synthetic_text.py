# OWNER: Gopal
"""Synthetic text images with exact ground truth, for the legibility test.

Usage: uv run python -m scripts.make_synthetic_text --out data/synthetic

Each image is 512x384, dark text (grey 25) in Pillow's bundled "Aileron Regular" font
(ImageFont.load_default(size=...), so no system font is needed) on one of two backgrounds:
    white     - pure white page
    textured  - light paper texture: smoothed Gaussian noise (sigma 6 px, +-12 grey levels)
                plus a gentle diagonal gradient, fixed seed
Font sizes (pixels): calibration {8, 12}; test {6, 7, 8, 9, 10, 12, 14, 16}.
Calibration and test images use DIFFERENT sentences, so nothing is tuned on test text.
The reference .txt holds exactly the drawn lines (one per line).

This set is controlled evidence about text legibility only. It is NOT a substitute for real
scanned documents or screenshots, and results on it are reported separately.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy import ndimage

SEED = 20261125
WIDTH, HEIGHT = 512, 384
MARGIN = 12
TEXT_GREY = 25
TEST_SIZES = (6, 7, 8, 9, 10, 12, 14, 16)
CALIBRATION_SIZES = (8, 12)
BACKGROUNDS = ("white", "textured")

_CALIBRATION_TEXT = """\
The quick brown fox jumps over the lazy dog near the river bank.
Every block of eight by eight pixels is transformed with a cosine basis.
Quantization removes detail that the eye is least likely to notice.
Calibration images are used only to choose thresholds and parameters.
A sharp edge spreads its energy across many high frequency coefficients.
Flat regions such as the sky need very few bits to look smooth.
Texture hides small errors, so it can be quantized more coarsely.
Text is made of thin strokes that ringing artifacts can easily blur.
"""

_TEST_TEXT = """\
Image compression trades a little fidelity for a much smaller file size.
Measurements were recorded at several bit rates for every configuration.
The decoder reads the header, the side information and each plane payload.
Small fonts become unreadable first when the quantizer is too coarse.
Seven bright violet kites drifted above the quiet harbour at noon.
Results are reported with confidence intervals over all test images.
Adaptive schemes spend more bits where structure matters most to readers.
Jackdaws love my big sphinx of quartz, said the patient librarian.
Numbers like 2048, 31.5 and 0.75 must survive compression intact.
Each experiment can be reproduced from one configuration file.
Blocking artifacts appear as visible steps at the eight pixel grid.
Old maps show winding roads, thin rivers and tiny printed labels.
"""


def _lines(text: str) -> list[str]:
    return [line for line in text.splitlines() if line.strip()]


def background(kind: str, seed: int) -> np.ndarray:
    """uint8 (HEIGHT, WIDTH) background: 'white' or 'textured' (see module doc)."""
    if kind == "white":
        return np.full((HEIGHT, WIDTH), 255, dtype=np.uint8)
    if kind != "textured":
        raise ValueError(f"unknown background {kind!r}")
    rng = np.random.default_rng(seed)
    noise = ndimage.gaussian_filter(rng.normal(0.0, 1.0, (HEIGHT, WIDTH)), 6.0)
    noise *= 12.0 / max(float(np.abs(noise).max()), 1e-9)
    yy, xx = np.mgrid[0:HEIGHT, 0:WIDTH]
    gradient = -18.0 * (xx / WIDTH + yy / HEIGHT) / 2.0
    return np.clip(np.round(232.0 + noise + gradient), 0, 255).astype(np.uint8)


def render(lines: list[str], size: int, kind: str, seed: int) -> tuple[np.ndarray, str]:
    """
    Input:  lines - candidate sentences (wrapped to the image width, repeated as needed);
            size - font size in pixels; kind - background; seed - background seed.
    Output: (uint8 RGB (HEIGHT, WIDTH, 3), reference text of exactly the drawn lines).
    """
    font = ImageFont.load_default(size=size)
    image = Image.fromarray(background(kind, seed)).convert("RGB")
    draw = ImageDraw.Draw(image)
    line_height = int(round(size * 1.5))
    usable = WIDTH - 2 * MARGIN
    words = " ".join(lines).split()
    drawn: list[str] = []
    y, k = MARGIN, 0
    while y + line_height <= HEIGHT - MARGIN:
        line = ""
        while True:
            candidate = (line + " " + words[k % len(words)]).strip()
            if line and draw.textlength(candidate, font=font) > usable:
                break
            line = candidate
            k += 1
        draw.text((MARGIN, y), line, fill=(TEXT_GREY,) * 3, font=font)
        drawn.append(line)
        y += line_height
    return np.asarray(image), "\n".join(drawn) + "\n"


def generate(out_dir: str | Path) -> list[dict]:
    """
    Input:  out_dir - e.g. data/synthetic (images go to <out_dir>/<split>/).
    Output: manifest rows (path, category "text_synthetic", split, reference).
    """
    out_dir = Path(out_dir)
    rows = []
    plan = [("calibration", CALIBRATION_SIZES, _CALIBRATION_TEXT), ("test", TEST_SIZES, _TEST_TEXT)]
    for split, sizes, text in plan:
        for size in sizes:
            for b, kind in enumerate(BACKGROUNDS):
                rgb, reference = render(_lines(text), size, kind, SEED + 100 * size + b)
                stem = f"text_{kind}_{size:02d}px"
                path = out_dir / split / f"{stem}.png"
                path.parent.mkdir(parents=True, exist_ok=True)
                Image.fromarray(rgb).save(path)
                ref = path.with_suffix(".txt")
                ref.write_text(reference)
                rows.append(
                    {
                        "path": path.as_posix(),
                        "category": "text_synthetic",
                        "split": split,
                        "reference": ref.as_posix(),
                    }
                )
    return rows


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="make_synthetic_text", description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=Path("data/synthetic"))
    args = parser.parse_args(argv)
    rows = generate(args.out)
    print(f"wrote {len(rows)} images to {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
