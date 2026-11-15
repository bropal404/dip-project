# OWNER: Ujjwal
"""Render synthetic text documents with exact ground-truth transcripts (for OCR CER).

Usage: uv run python -m scripts.make_synthetic_docs data/test/docs --n 10 --seed 0 \
    --manifest data/manifest.csv --split test --category document
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import random
import sys
from dataclasses import dataclass
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

FontType = ImageFont.FreeTypeFont | ImageFont.ImageFont
DEFAULT_FONT_LABEL = "<pillow-default>"
FONT_DIRS = (Path("/usr/share/fonts"),)
# Plain regular faces only (bold/italic/condensed/symbol fonts hurt OCR or lack glyphs).
PREFERRED_FONTS = (
    "DejaVuSans.ttf",
    "DejaVuSerif.ttf",
    "DejaVuSansMono.ttf",
    "LiberationSans-Regular.ttf",
    "LiberationSerif-Regular.ttf",
    "LiberationMono-Regular.ttf",
)
MANIFEST_COLUMNS = ("path", "category", "split", "reference")
SPLITS = ("calibration", "test")
FONT_SIZE_RANGE = (11, 22)
BACKGROUNDS = ((255, 255, 255), (255, 255, 255), (250, 248, 240), (244, 247, 252), (248, 252, 246))
ACCENT_COLOURS = ((20, 40, 200), (200, 20, 30), (0, 120, 40), (150, 0, 160))

WORDS = """
the of and to in is it that for was on are with as his they be at one have this from or had by
not word but what some we can out other were all there when up use your how said an each she
which do their time if will way about many then them write would like so these her long make
thing see him two has look more day could go come did number sound no most people my over know
water than call first who may down side been now find any new work part take get place made live
where after back little only round man year came show every good me give our under name very
through just form sentence great think say help low line differ turn cause much mean before move
right boy old too same tell does set three want air well also play small end put home read hand
port large spell add even land here must big high such follow act why ask men change went light
kind off need house picture try us again animal point mother world near build self earth father
head stand own page should country found answer school grow study still learn plant cover food
sun four between state keep eye never last let thought city tree cross farm hard start might
story saw far sea draw left late run while press close night real life few north open seem
together next white children begin got walk example ease paper group always music those both
mark often letter until mile river car feet care second book carry took science eat room friend
began idea fish mountain stop once base hear horse cut sure watch colour face wood main enough
plain girl usual young ready above ever red list though feel talk bird soon body dog family
direct pose leave song measure door product black short numeral class wind question happen
complete ship area half rock order fire south problem piece told knew pass since top whole king
space heard best hour better during hundred five remember step early hold west ground interest
reach fast verb sing listen six table travel less morning ten simple several vowel toward war
lay against pattern slow centre love person money serve appear road map rain rule govern pull
cold notice voice unit power town fine certain fly fall lead cry dark machine note wait plan
figure star box noun field rest correct able pound done beauty drive stood contain front teach
week final gave green quick develop ocean warm free minute strong special mind behind clear tail
produce fact street inch multiply nothing course stay wheel full force blue object decide surface
deep moon island foot system busy test record boat common gold possible plane age dry wonder
laugh thousand ago ran check game shape equate miss brought heat snow tire bring yes distant fill
east paint language among report office account market budget review meeting project summary
""".split()
HEADINGS = (
    "Quarterly Report",
    "Meeting Minutes",
    "Project Summary",
    "Invoice",
    "Notice to Residents",
    "Annual Review",
    "Field Notes",
    "Account Statement",
    "Course Outline",
    "Technical Memo",
)
MONTHS = ("Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec")


@dataclass(frozen=True)
class PlacedLine:
    """One drawn line: text, top-left position (ascender anchor), font and RGB fill."""

    text: str
    x: int
    y: int
    font: FontType
    fill: tuple[int, int, int]


# ---------------------------------------------------------------- text


def _sentence(rng: random.Random) -> str:
    words = [rng.choice(WORDS) for _ in range(rng.randint(5, 15))]
    if len(words) > 8 and rng.random() < 0.4:
        words[rng.randint(3, len(words) - 4)] += ","
    words[0] = words[0].capitalize()
    return " ".join(words) + rng.choice(".....?")


def _data_line(rng: random.Random) -> str:
    day, month, year = rng.randint(1, 28), rng.randint(1, 12), rng.randint(1995, 2030)
    price = f"{rng.randint(1, 9999):,}.{rng.randint(0, 99):02d}"
    ident = f"{rng.choice('ABCDEFGHJKLMNPQRSTUVWXYZ')}{rng.choice('ABCDEFGHJKLMNPQRSTUVWXYZ')}"
    templates = (
        f"Invoice No. INV-{rng.randint(10000, 99999)} dated {day:02d}/{month:02d}/{year}",
        f"Total amount due: ${price} (incl. {rng.randint(5, 28)}% tax)",
        f"Ref ID: {ident}-{rng.randint(1000, 9999)}-{rng.randint(10, 99)}",
        f"Phone: +{rng.randint(1, 99)} ({rng.randint(100, 999)}) {rng.randint(100, 999)}-"
        f"{rng.randint(1000, 9999)}",
        f"Order #{rng.randint(1000, 99999)}: qty {rng.randint(1, 250)} @ ${price} each",
        f"Meeting on {day} {MONTHS[month - 1]} {year} at {rng.randint(1, 12)}:"
        f"{rng.choice(('00', '15', '30', '45'))} in room {rng.randint(100, 999)}.",
        f"Section {rng.randint(1, 12)}.{rng.randint(1, 9)} - page {rng.randint(1, 400)} of "
        f"{rng.randint(400, 900)}",
    )
    return rng.choice(templates)


def generate_heading(rng: random.Random) -> str:
    """
    Input:  rng - seeded random.Random.
    Output: a short heading string, e.g. "Meeting Minutes 2024".
    """
    return f"{rng.choice(HEADINGS)} {rng.randint(1995, 2030)}"


def generate_text(rng: random.Random, n_paragraphs: int = 12) -> list[str]:
    """
    Input:  rng - seeded random.Random; n_paragraphs - number of paragraphs (>= 1).
    Output: list of paragraphs (unwrapped strings). Roughly one in three is a data line with
            digits and punctuation (dates, prices, IDs); the rest are 2-5 English sentences.
    """
    if n_paragraphs < 1:
        raise ValueError("n_paragraphs must be >= 1")
    paragraphs = []
    for _ in range(n_paragraphs):
        if rng.random() < 0.33:
            paragraphs.append(_data_line(rng))
        else:
            paragraphs.append(" ".join(_sentence(rng) for _ in range(rng.randint(2, 5))))
    return paragraphs


# ---------------------------------------------------------------- fonts


def discover_fonts(font_dirs: tuple[Path, ...] | list[Path] = FONT_DIRS) -> list[Path]:
    """
    Input:  font_dirs - directories searched recursively for *.ttf.
    Output: sorted list of preferred OCR-friendly regular fonts found (see PREFERRED_FONTS);
            empty if none.
    """
    found: list[Path] = []
    for root in font_dirs:
        if Path(root).is_dir():
            found.extend(p for p in Path(root).glob("**/*.ttf") if p.name in PREFERRED_FONTS)
    unique = {p.name: p for p in sorted(found)}  # one path per font name
    return sorted(unique.values())


def load_font(font_path: Path | str | None, size: int) -> FontType:
    """
    Input:  font_path - TrueType file, or None for Pillow's built-in font; size - pixels.
    Output: Pillow font object at that size.
    """
    if font_path is None:
        return ImageFont.load_default(size=size)
    return ImageFont.truetype(str(font_path), size=size)


def select_font(rng: random.Random, fonts: list[Path], size: int) -> tuple[FontType, str]:
    """
    Input:  rng - seeded random.Random; fonts - candidate font files (may be empty);
            size - pixel size.
    Output: (font, label) where label is the font path, or "<pillow-default>" when the list
            is empty and Pillow's built-in scalable font is used.
    """
    if not fonts:
        return load_font(None, size), DEFAULT_FONT_LABEL
    path = rng.choice(sorted(fonts))
    return load_font(path, size), str(path)


# ---------------------------------------------------------------- layout / render


def wrap_text(text: str, font: FontType, max_width: float) -> list[str]:
    """
    Input:  text - one paragraph; font - Pillow font; max_width - pixels.
    Output: lines (words joined by single spaces) each no wider than max_width per
            font.getlength. A single word wider than max_width gets its own line; the caller
            (layout_page) refuses to draw such a line.
    """
    lines: list[str] = []
    current = ""
    for word in text.split():
        candidate = f"{current} {word}" if current else word
        if current and font.getlength(candidate) > max_width:
            lines.append(current)
            current = word
        else:
            current = candidate
    if current:
        lines.append(current)
    return lines


def _line_height(font: FontType) -> int:
    ascent, descent = font.getmetrics()
    return ascent + descent


def layout_page(
    heading: str | None,
    paragraphs: list[str],
    body_font: FontType,
    heading_font: FontType | None,
    width: int,
    height: int,
    margin: int,
    text_colour: tuple[int, int, int] = (20, 20, 20),
    coloured: dict[int, tuple[int, int, int]] | None = None,
) -> list[PlacedLine]:
    """
    Input:  heading - optional heading text (drawn with heading_font); paragraphs - body text;
            body_font / heading_font - Pillow fonts; width, height, margin - page geometry px;
            text_colour - default fill; coloured - {paragraph index: RGB} overrides.
    Output: lines that fit entirely inside the margins, in reading order. Layout stops at the
            first line that would cross the bottom margin, so the result is a prefix of the
            text; lines wider than the text area (an over-long word) are skipped.
    """
    coloured = coloured or {}
    max_width = width - 2 * margin
    bottom = height - margin
    y = margin
    placed: list[PlacedLine] = []
    blocks: list[tuple[str, FontType, tuple[int, int, int], float]] = []
    if heading and heading_font is not None:
        blocks.append((heading, heading_font, text_colour, 0.6))
    for i, para in enumerate(paragraphs):
        blocks.append((para, body_font, coloured.get(i, text_colour), 0.6))
    for text, font, fill, gap in blocks:
        line_h = _line_height(font)
        step = int(round(line_h * 1.2))
        for line in wrap_text(text, font, max_width):
            if y + line_h > bottom:
                return placed
            left, _, right, low = font.getbbox(line, anchor="la")
            if right > max_width or left < 0:
                continue
            if y + max(low, line_h) > bottom:
                return placed
            placed.append(PlacedLine(line, margin, y, font, fill))
            y += step
        y += int(round(step * gap))
    return placed


def render_page(
    lines: list[PlacedLine],
    size: tuple[int, int],
    background: tuple[int, int, int] = (255, 255, 255),
) -> Image.Image:
    """
    Input:  lines - from layout_page; size - (width, height); background - RGB.
    Output: RGB PIL image with every line drawn (ascender-left anchor at (x, y)).
    """
    img = Image.new("RGB", size, background)
    draw = ImageDraw.Draw(img)
    for line in lines:
        draw.text((line.x, line.y), line.text, font=line.font, fill=line.fill, anchor="la")
    return img


# ---------------------------------------------------------------- dataset


def _validate(n: int, width: int, height: int, margin: int) -> None:
    if n < 1:
        raise ValueError(f"n must be >= 1, got {n}")
    if width <= 0 or height <= 0:
        raise ValueError(f"width and height must be positive, got {width}x{height}")
    if margin < 0 or 2 * margin >= min(width, height):
        raise ValueError(f"margin {margin} leaves no room on a {width}x{height} page")


def make_page(
    seed: int,
    width: int,
    height: int,
    fonts: list[Path],
    size_range: tuple[int, int] = FONT_SIZE_RANGE,
) -> tuple[Image.Image, list[str], dict]:
    """
    Input:  seed - page seed; width, height - pixels; fonts - candidate font files (may be
            empty -> Pillow default); size_range - inclusive body font size range px.
    Output: (RGB image, drawn lines in order, metadata dict with font/size/colour info).
            Raise ValueError if no text fits on the page.
    """
    rng = random.Random(seed)
    size = rng.randint(*size_range)
    font, font_label = select_font(rng, fonts, size)
    margin = max(4, min(width, height) // 16)
    heading_font = None
    heading = None
    if rng.random() < 0.7:
        heading = generate_heading(rng)
        heading_font = load_font(
            None if font_label == DEFAULT_FONT_LABEL else font_label, int(round(size * 1.6))
        )
    paragraphs = generate_text(rng, n_paragraphs=40)  # more than fits; layout truncates
    background = rng.choice(BACKGROUNDS)
    grey = rng.randint(0, 40)
    text_colour = (grey, grey, grey)
    coloured: dict[int, tuple[int, int, int]] = {}
    accent = None
    if rng.random() < 0.5:
        accent = rng.choice(ACCENT_COLOURS)
        coloured[rng.randint(0, min(2, len(paragraphs) - 1))] = accent
    placed = layout_page(
        heading, paragraphs, font, heading_font, width, height, margin, text_colour, coloured
    )
    if not placed:
        raise ValueError(f"no text fits on a {width}x{height} page at font size {size}")
    accent_drawn = accent is not None and any(p.fill == accent for p in placed)
    meta = {
        "seed": seed,
        "font": font_label,
        "font_size": size,
        "heading": heading is not None and placed[0].font is heading_font,
        "background": list(background),
        "coloured_paragraph": accent_drawn,
        "colour": list(accent) if accent_drawn else None,
        "n_lines": len(placed),
    }
    return render_page(placed, (width, height), background), [p.text for p in placed], meta


def generate_documents(
    out_dir: str | Path,
    n: int = 10,
    seed: int = 0,
    width: int = 768,
    height: int = 1024,
    prefix: str = "doc",
    fonts: list[Path] | None = None,
) -> list[tuple[Path, Path]]:
    """
    Input:  out_dir - output folder (created); n - pages; seed - base seed (page i uses
            seed + i); width, height - page size px; prefix - file name prefix;
            fonts - candidate fonts (None -> discover_fonts(); [] -> Pillow default).
    Output: [(png path, txt path), ...]. Writes <prefix>_<i:03d>.png (lossless RGB),
            <prefix>_<i:03d>.txt (drawn lines joined by "\\n", trailing newline) and
            <prefix>_meta.json. Same arguments -> byte-identical files.
    """
    margin = max(4, min(width, height) // 16)
    _validate(n, width, height, margin)
    if not prefix or any(c in prefix for c in "/\\"):
        raise ValueError(f"invalid prefix {prefix!r}")
    fonts = discover_fonts() if fonts is None else list(fonts)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    pairs: list[tuple[Path, Path]] = []
    pages = []
    for i in range(n):
        img, lines, meta = make_page(seed + i, width, height, fonts)
        png = out_dir / f"{prefix}_{i:03d}.png"
        txt = out_dir / f"{prefix}_{i:03d}.txt"
        img.save(png, format="PNG")
        txt.write_text("\n".join(lines) + "\n", encoding="utf-8")
        pairs.append((png, txt))
        pages.append({"image": png.name, "text": txt.name, **meta})
    meta_doc = {"seed": seed, "n": n, "width": width, "height": height, "pages": pages}
    (out_dir / f"{prefix}_meta.json").write_text(json.dumps(meta_doc, indent=2) + "\n")
    return pairs


# ---------------------------------------------------------------- manifest


def _display_path(path: Path) -> str:
    """Path relative to the current directory when possible, POSIX separators."""
    if path.is_absolute():
        try:
            path = Path(os.path.relpath(path, Path.cwd()))
        except ValueError:
            return path.as_posix()
        if path.parts and path.parts[0] == "..":
            return Path(os.path.abspath(path)).as_posix()
    return path.as_posix()


def append_manifest(manifest: str | Path, rows: list[dict]) -> int:
    """
    Input:  manifest - CSV path; rows - dicts with keys path, category, split, reference.
    Output: number of rows appended. Creates the file with header path,category,split,reference
            if missing/empty; otherwise checks the header has those columns (ValueError if not)
            and skips rows whose path is already listed (also duplicates within rows).
    """
    manifest = Path(manifest)
    if not manifest.exists() or manifest.stat().st_size == 0:
        manifest.parent.mkdir(parents=True, exist_ok=True)
        manifest.write_text(",".join(MANIFEST_COLUMNS) + "\n")
    with open(manifest, newline="") as fh:
        reader = csv.DictReader(fh)
        fieldnames = list(reader.fieldnames or [])
        missing = set(MANIFEST_COLUMNS) - set(fieldnames)
        if missing:
            raise ValueError(f"manifest {manifest} is missing columns {sorted(missing)}")
        seen = {(r.get("path") or "").strip() for r in reader}
    if not manifest.read_bytes().endswith(b"\n"):
        with open(manifest, "a", newline="") as fh:
            fh.write("\n")
    new = []
    for row in rows:
        if row["path"] in seen:
            continue
        seen.add(row["path"])
        new.append({k: row.get(k, "") for k in fieldnames})
    with open(manifest, "a", newline="") as fh:
        csv.DictWriter(fh, fieldnames=fieldnames, lineterminator="\n").writerows(new)
    return len(new)


# ---------------------------------------------------------------- CLI


def main(argv: list[str] | None = None) -> int:
    """
    Input:  argv - command-line args (OUT_DIR, --n, --seed, --width, --height, --prefix,
            --manifest, --split, --category).
    Output: exit code 0; writes the pages, transcripts and meta JSON (and manifest rows).
    """
    parser = argparse.ArgumentParser(
        prog="make_synthetic_docs", description=__doc__.splitlines()[0]
    )
    parser.add_argument("out_dir")
    parser.add_argument("--n", type=int, default=10)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--width", type=int, default=768)
    parser.add_argument("--height", type=int, default=1024)
    parser.add_argument("--prefix", default="doc")
    parser.add_argument("--manifest", default=None, help="CSV to append rows to")
    parser.add_argument("--split", choices=SPLITS, default=None)
    parser.add_argument("--category", default="document")
    args = parser.parse_args(argv)
    if args.manifest and args.split is None:
        parser.error("--manifest requires --split {calibration,test}")
    fonts = discover_fonts()
    try:
        pairs = generate_documents(
            args.out_dir, args.n, args.seed, args.width, args.height, args.prefix, fonts=fonts
        )
    except ValueError as exc:
        parser.error(str(exc))
    base = Path(args.out_dir)
    names = [f.name for f in fonts] or [DEFAULT_FONT_LABEL]
    print(f"wrote {len(pairs)} pages to {base} (fonts: {', '.join(names)})")
    if args.manifest:
        rows = [
            {
                "path": _display_path(base / png.name),
                "category": args.category,
                "split": args.split,
                "reference": _display_path(base / txt.name),
            }
            for png, txt in pairs
        ]
        added = append_manifest(args.manifest, rows)
        print(f"appended {added} rows to {args.manifest}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
