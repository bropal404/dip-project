# OWNER: Ujjwal
"""Input standardization: any image file -> RGB uint8 array / BMP."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

# Camera RAW formats, decoded with the optional rawpy package (uv sync --extra raw).
RAW_SUFFIXES = frozenset(
    {".dng", ".cr2", ".cr3", ".nef", ".nrw", ".arw", ".orf", ".rw2", ".raf", ".pef", ".srw"}
)

_HIGH_DEPTH_MODES = ("I;16", "I;16L", "I;16B", "I;16N", "I")


def _wide_to_uint8(img: Image.Image) -> np.ndarray:
    """Scale a 16-bit (or 32-bit integer) grayscale image to 8 bits, shape (H, W)."""
    arr = np.asarray(img).astype(np.float64)
    if img.mode == "I" and arr.max(initial=0) <= 255:
        scaled = arr  # an "I" image that already holds 8-bit values
    else:
        scaled = arr / 257.0  # 65535 -> 255
    return np.clip(np.rint(scaled), 0, 255).astype(np.uint8)


def _to_rgb_uint8(img: Image.Image) -> np.ndarray:
    if img.width == 0 or img.height == 0:
        raise ValueError("image is empty")
    mode = img.mode
    if mode in _HIGH_DEPTH_MODES:
        gray = _wide_to_uint8(img)
        return np.repeat(gray[..., None], 3, axis=2)
    if mode == "F":
        gray = np.clip(np.rint(np.asarray(img)), 0, 255).astype(np.uint8)
        return np.repeat(gray[..., None], 3, axis=2)
    if mode == "P" and "transparency" in img.info:
        img = img.convert("RGBA")
        mode = "RGBA"
    if mode in ("RGBA", "LA", "PA", "La", "RGBa"):
        rgba = img.convert("RGBA")
        white = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
        img = Image.alpha_composite(white, rgba).convert("RGB")
    elif mode != "RGB":
        img = img.convert("RGB")  # 1, L, P, CMYK, YCbCr, ...
    return np.ascontiguousarray(np.asarray(img, dtype=np.uint8))


def _load_raw(path: Path) -> np.ndarray:
    """Demosaic a camera RAW file to RGB uint8 (camera white balance, sRGB, 8-bit)."""
    try:
        import rawpy
    except ImportError as exc:
        raise ValueError(
            f"{path.name} is a camera RAW file; install the optional decoder with "
            "`uv sync --extra raw`"
        ) from exc
    try:
        with rawpy.imread(str(path)) as raw:
            rgb = raw.postprocess(use_camera_wb=True, output_bps=8)
    except FileNotFoundError:
        raise
    except Exception as exc:  # rawpy raises its own LibRaw error types
        raise ValueError(f"cannot read RAW image {path}: {exc}") from exc
    return np.ascontiguousarray(rgb, dtype=np.uint8)


def load_image(path: str | Path) -> np.ndarray:
    """
    Input:  path - any Pillow-readable image (PNG, JPEG, BMP, TIFF, ...).
    Output: uint8 array (H, W, 3) RGB.
            Alpha is composited on white; grayscale is replicated to 3 channels;
            16-bit is scaled to 8-bit. Raise ValueError for unreadable / empty images.
            EXIF orientation is applied; EXIF/ICC metadata is otherwise ignored.
            Camera RAW files (RAW_SUFFIXES) are demosaiced with rawpy (optional extra).
    """
    path = Path(path)
    if path.suffix.lower() in RAW_SUFFIXES:
        if not path.is_file():
            raise FileNotFoundError(f"no such file: {path}")
        return _load_raw(path)
    try:
        with Image.open(path) as img:
            img.load()
            return _to_rgb_uint8(ImageOps.exif_transpose(img))
    except FileNotFoundError:
        raise
    except (UnidentifiedImageError, OSError, SyntaxError) as exc:
        raise ValueError(f"cannot read image {path}: {exc}") from exc


def to_bmp(src: str | Path, dst: str | Path) -> Path:
    """
    Input:  src - any input image path; dst - output .bmp path.
    Output: path of the written 24-bit RGB BMP (the standardized input).
            Alpha is flattened onto white and metadata is dropped (see load_image).
    """
    rgb = load_image(src)
    dst = Path(dst)
    dst.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(rgb, mode="RGB").save(dst, format="BMP")
    return dst
