# OWNER: Gopal
"""Build a clean submission archive from an explicit allow-list.

Usage:
    uv run python -m scripts.package_release                    # dist/dct-codec-release.zip
    uv run python -m scripts.package_release --with-data        # also bundle data/ (~17 MB)
    uv run python -m scripts.package_release --with-results     # also bundle results/ tables + figures

Only the files listed below go in. Scratch files in the repo root (RAW photos, .bmp/.gu/.jpeg
leftovers, old archives, editor/agent folders, __pycache__) are never included, so the archive
looks the same no matter what is lying around in the working tree.
"""

import argparse
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TOP_FILES = ("README.md", "DOCS.md", "AGENTS.md", "plan.md", "TODO.md", "pyproject.toml", "uv.lock")
PROPOSAL = "Adaptive DCT-Based Image Compression - Ujjwal, Gopal.pdf"
CODE_DIRS = ("encoder", "decoder", "evaluation", "lib", "scripts", "tests", "configs", "report")
SKIP_PARTS = {"__pycache__", ".pytest_cache", ".ruff_cache", "raw"}  # raw = download cache
SKIP_SUFFIXES = {".pyc", ".pyo", ".gu", ".ARW", ".zip", ".parquet"}


def _walk(directory: Path):
    for path in sorted(directory.rglob("*")):
        if path.is_file() and not SKIP_PARTS & set(path.parts) and path.suffix not in SKIP_SUFFIXES:
            yield path


def collect(with_data: bool, with_results: bool) -> list[Path]:
    """Return the repo-relative files that belong in the release."""
    files = [ROOT / name for name in (*TOP_FILES, PROPOSAL) if (ROOT / name).is_file()]
    dirs = list(CODE_DIRS)
    if with_data:
        dirs.append("data")
    if with_results:
        dirs.append("results")
    for name in dirs:
        if (ROOT / name).is_dir():
            files.extend(_walk(ROOT / name))
    return files


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, default=ROOT / "dist" / "dct-codec-release.zip")
    parser.add_argument("--with-data", action="store_true", help="bundle data/ (Kodak + synthetic text)")
    parser.add_argument("--with-results", action="store_true", help="bundle results/ (tables, figures, manifest)")
    args = parser.parse_args(argv)

    files = collect(args.with_data, args.with_results)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    prefix = args.out.stem
    with zipfile.ZipFile(args.out, "w", zipfile.ZIP_DEFLATED) as zf:
        for path in files:
            zf.write(path, f"{prefix}/{path.relative_to(ROOT).as_posix()}")
    size_mb = args.out.stat().st_size / 1e6
    print(f"wrote {args.out} ({len(files)} files, {size_mb:.1f} MB)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
