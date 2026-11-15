# OWNER: Ujjwal
"""Tests for scripts/make_synthetic_docs.py (synthetic OCR documents with ground truth)."""

from __future__ import annotations

import csv
import json
import random
from pathlib import Path

import numpy as np
import pytest

from encoder.io import load_image
from scripts import make_synthetic_docs as msd

W, H = 320, 240


@pytest.fixture(scope="module")
def fonts() -> list[Path]:
    return msd.discover_fonts()


def _files(d: Path) -> dict[str, bytes]:
    return {p.name: p.read_bytes() for p in sorted(d.iterdir())}


def test_files_created_with_expected_names(tmp_path, fonts):
    pairs = msd.generate_documents(tmp_path, n=2, seed=0, width=W, height=H, fonts=fonts)
    assert [(p.name, t.name) for p, t in pairs] == [
        ("doc_000.png", "doc_000.txt"),
        ("doc_001.png", "doc_001.txt"),
    ]
    assert sorted(p.name for p in tmp_path.iterdir()) == [
        "doc_000.png",
        "doc_000.txt",
        "doc_001.png",
        "doc_001.txt",
        "doc_meta.json",
    ]
    meta = json.loads((tmp_path / "doc_meta.json").read_text())
    assert [p["image"] for p in meta["pages"]] == ["doc_000.png", "doc_001.png"]
    for page in meta["pages"]:
        assert {"seed", "font", "font_size", "coloured_paragraph"} <= page.keys()
        assert msd.FONT_SIZE_RANGE[0] <= page["font_size"] <= msd.FONT_SIZE_RANGE[1]


def test_deterministic_and_seed_sensitive(tmp_path, fonts):
    a, b, c = tmp_path / "a", tmp_path / "b", tmp_path / "c"
    msd.generate_documents(a, n=2, seed=3, width=W, height=H, fonts=fonts)
    msd.generate_documents(b, n=2, seed=3, width=W, height=H, fonts=fonts)
    msd.generate_documents(c, n=2, seed=4, width=W, height=H, fonts=fonts)
    assert _files(a) == _files(b)
    fa, fc = _files(a), _files(c)
    assert fa["doc_000.png"] != fc["doc_000.png"]
    assert fa["doc_000.txt"] != fc["doc_000.txt"]


def test_text_nonempty_and_lines_fit(tmp_path, fonts):
    msd.generate_documents(tmp_path, n=2, seed=0, width=W, height=H, fonts=fonts)
    meta = json.loads((tmp_path / "doc_meta.json").read_text())
    for page in meta["pages"]:
        text = (tmp_path / page["text"]).read_text()
        assert text.endswith("\n") and text.strip()
        lines = text.rstrip("\n").split("\n")
        assert len(lines) == page["n_lines"]
        font_path = None if page["font"] == msd.DEFAULT_FONT_LABEL else page["font"]
        # Body size is the smaller one; a heading is 1.6x, so check against the larger too.
        body = msd.load_font(font_path, page["font_size"])
        big = msd.load_font(font_path, int(round(page["font_size"] * 1.6)))
        margin = max(4, min(W, H) // 16)
        for i, line in enumerate(lines):
            assert line and line == " ".join(line.split())
            font = big if (i == 0 and page["heading"]) else body
            assert font.getlength(line) <= W - 2 * margin


def test_layout_matches_drawn_text_and_bounds():
    rng = random.Random(0)
    font = msd.load_font(None, 14)
    paras = msd.generate_text(rng, n_paragraphs=30)
    placed = msd.layout_page("Heading 2024", paras, font, msd.load_font(None, 22), W, H, 20)
    assert placed and placed[0].text == "Heading 2024"
    flat = " ".join(" ".join(paras).split())
    drawn = " ".join(p.text for p in placed[1:])
    assert flat.startswith(drawn)  # body is an untruncated prefix, in order
    for p in placed:
        left, top, right, bottom = p.font.getbbox(p.text, anchor="la")
        assert p.x + left >= 0 and p.x + right <= W - 20
        assert p.y + bottom <= H - 20


def test_generate_text_has_digits_and_words():
    paras = msd.generate_text(random.Random(1), n_paragraphs=40)
    joined = " ".join(paras)
    assert any(ch.isdigit() for ch in joined)
    assert any(ch in "$#/:-" for ch in joined)
    with pytest.raises(ValueError):
        msd.generate_text(random.Random(0), n_paragraphs=0)


def test_png_loads_as_rgb_uint8(tmp_path, fonts):
    pairs = msd.generate_documents(tmp_path, n=2, seed=0, width=W, height=H, fonts=fonts)
    for png, _ in pairs:
        img = load_image(png)
        assert img.dtype == np.uint8 and img.shape == (H, W, 3)
        assert img.min() < 100 and img.max() > 200  # dark text on light paper


def test_fallback_font_without_truetype(tmp_path):
    font, label = msd.select_font(random.Random(0), [], 14)
    assert label == msd.DEFAULT_FONT_LABEL and font.getlength("abc") > 0
    pairs = msd.generate_documents(tmp_path, n=1, seed=0, width=W, height=H, fonts=[])
    meta = json.loads((tmp_path / "doc_meta.json").read_text())
    assert meta["pages"][0]["font"] == msd.DEFAULT_FONT_LABEL
    assert pairs[0][1].read_text().strip()


def test_discover_fonts_missing_dir(tmp_path):
    assert msd.discover_fonts([tmp_path / "nope"]) == []


def test_invalid_arguments(tmp_path):
    with pytest.raises(ValueError):
        msd.generate_documents(tmp_path, n=0)
    with pytest.raises(ValueError):
        msd.generate_documents(tmp_path, n=1, width=0)
    with pytest.raises(SystemExit):
        msd.main([str(tmp_path), "--manifest", str(tmp_path / "m.csv"), "--split", "train"])
    with pytest.raises(SystemExit):
        msd.main([str(tmp_path), "--manifest", str(tmp_path / "m.csv")])


def test_manifest_create_then_append_without_duplicates(tmp_path):
    manifest = tmp_path / "sub" / "manifest.csv"
    rows = [
        {
            "path": f"data/test/docs/doc_{i:03d}.png",
            "category": "document",
            "split": "test",
            "reference": f"data/test/docs/doc_{i:03d}.txt",
        }
        for i in range(2)
    ]
    assert msd.append_manifest(manifest, rows) == 2
    extra = {**rows[0], "path": "data/test/docs/doc_002.png"}
    assert msd.append_manifest(manifest, rows + [extra]) == 1
    with open(manifest, newline="") as fh:
        reader = csv.DictReader(fh)
        assert reader.fieldnames == list(msd.MANIFEST_COLUMNS)
        paths = [r["path"] for r in reader]
    assert paths == [r["path"] for r in rows] + ["data/test/docs/doc_002.png"]


def test_manifest_bad_header(tmp_path):
    manifest = tmp_path / "m.csv"
    manifest.write_text("path,split\n")
    with pytest.raises(ValueError, match="missing columns"):
        msd.append_manifest(manifest, [])


def test_cli_main(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    argv = [
        "docs",
        "--n",
        "2",
        "--width",
        str(W),
        "--height",
        str(H),
        "--seed",
        "5",
        "--manifest",
        "manifest.csv",
        "--split",
        "calibration",
    ]
    assert msd.main(argv) == 0
    assert msd.main(argv) == 0  # rerun: no duplicate rows
    with open(tmp_path / "manifest.csv", newline="") as fh:
        rows = list(csv.DictReader(fh))
    assert [r["path"] for r in rows] == ["docs/doc_000.png", "docs/doc_001.png"]
    assert rows[0]["reference"] == "docs/doc_000.txt"
    assert rows[0]["split"] == "calibration" and rows[0]["category"] == "document"
    assert all(Path(r["path"]).exists() and Path(r["reference"]).exists() for r in rows)
