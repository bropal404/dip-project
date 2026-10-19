# OWNER: Gopal
"""Test doubles for Ujjwal's functions that Gopal's code depends on.

These are minimal reference versions so the decoder can be tested before Ujjwal's
implementations land. They follow the frozen contract (docstrings in the real modules);
they are NOT the project implementation. Tests that exercise the real encoder live in
tests/test_end_to_end.py and skip while it is still a stub.
"""

from __future__ import annotations

import math

import numpy as np

from encoder.entropy import encode_plane
from encoder.quantization import build_qmatrices, chroma_qmatrix, quantize
from encoder.transform import dct2_blocks
from lib.bitio import BitReader, BitWriter
from lib.config import LEVEL_SHIFT, CodecConfig
from lib.format import LENGTH, ColorMode, GuHeader, block_grid, pack_header, plane_sizes

# --- encoder.color ------------------------------------------------------------

_RGB2YCC = np.array(
    [[0.299, 0.587, 0.114], [-0.168736, -0.331264, 0.5], [0.5, -0.418688, -0.081312]]
)
_YCC2RGB = np.linalg.inv(_RGB2YCC)


def rgb_to_ycbcr(rgb: np.ndarray) -> np.ndarray:
    ycc = np.asarray(rgb, dtype=np.float64) @ _RGB2YCC.T
    ycc[..., 1:] += 128.0
    return ycc


def ycbcr_to_rgb(ycbcr: np.ndarray) -> np.ndarray:
    ycc = np.asarray(ycbcr, dtype=np.float64).copy()
    ycc[..., 1:] -= 128.0
    return ycc @ _YCC2RGB.T


def subsample_420(plane: np.ndarray) -> np.ndarray:
    return np.asarray(plane, dtype=np.float64)[::2, ::2]


# --- encoder.blocks -----------------------------------------------------------


def pad_to_multiple(plane: np.ndarray, block: int = 8) -> np.ndarray:
    h, w = plane.shape
    return np.pad(plane, ((0, -h % block), (0, -w % block)), mode="edge").astype(np.float64)


def crop(plane: np.ndarray, height: int, width: int) -> np.ndarray:
    return plane[:height, :width]


def split_blocks(plane: np.ndarray, block: int = 8) -> np.ndarray:
    h, w = plane.shape
    return plane.reshape(h // block, block, w // block, block).swapaxes(1, 2)


def merge_blocks(blocks: np.ndarray) -> np.ndarray:
    nby, nbx, b, _ = blocks.shape
    return blocks.swapaxes(1, 2).reshape(nby * b, nbx * b)


# --- lib.sideinfo -------------------------------------------------------------


def scale_table(n_scales: int, scale_min: float, scale_max: float) -> np.ndarray:
    return np.geomspace(scale_min, scale_max, n_scales)


def _idx_bits(n_scales: int) -> int:
    return max(1, math.ceil(math.log2(n_scales)))


def pack_side_info(class_map: np.ndarray, scale_idx: np.ndarray, n_scales: int) -> bytes:
    w = BitWriter()
    for c, i in zip(class_map.ravel(), scale_idx.ravel(), strict=True):
        w.write(int(c), 2)
        w.write(int(i), _idx_bits(n_scales))
    return w.to_bytes()


def unpack_side_info(
    data: bytes, n_blocks_y: int, n_blocks_x: int, n_scales: int
) -> tuple[np.ndarray, np.ndarray]:
    r = BitReader(data)
    n = n_blocks_y * n_blocks_x
    cls = np.empty(n, np.uint8)
    idx = np.empty(n, np.uint8)
    for k in range(n):
        cls[k] = r.read(2)
        idx[k] = r.read(_idx_bits(n_scales))
        if cls[k] > 2 or idx[k] >= n_scales:
            raise ValueError("invalid side info")
    return cls.reshape(n_blocks_y, n_blocks_x), idx.reshape(n_blocks_y, n_blocks_x)


# --- encoder.writer / encoder.pipeline (reference only) -----------------------


def write_gu(header: GuHeader, side_info: bytes, payloads: list[bytes]) -> bytes:
    out = pack_header(header) + LENGTH.pack(len(side_info)) + side_info
    for p in payloads:
        out += LENGTH.pack(len(p)) + p
    return out


def header_for(cfg: CodecConfig, height: int, width: int, gray: bool = False) -> GuHeader:
    color = (
        ColorMode.GRAY
        if gray
        else (ColorMode.YCBCR_420 if cfg.chroma_subsample else ColorMode.YCBCR_444)
    )
    return GuHeader(
        width=width,
        height=height,
        color_mode=color,
        quant_mode=cfg.quant_mode.file_mode,
        quality=cfg.quality,
        n_scales=cfg.n_scales,
        scale_min=cfg.scale_min,
        scale_max=cfg.scale_max,
        edge_cutoff=cfg.edge_cutoff,
    )


def _code_plane(plane: np.ndarray, qmats: np.ndarray, is_luma: bool) -> bytes:
    blocks = split_blocks(pad_to_multiple(plane)) - LEVEL_SHIFT
    return encode_plane(quantize(dct2_blocks(blocks), qmats), is_luma)


def reference_encode(
    image: np.ndarray,
    cfg: CodecConfig,
    class_map: np.ndarray | None = None,
    scale_idx: np.ndarray | None = None,
) -> bytes:
    """Encode (H, W) gray or (H, W, 3) RGB with caller-chosen side info (default: random)."""
    image = np.asarray(image, dtype=np.float64)
    gray = image.ndim == 2
    h, w = image.shape[:2]
    header = header_for(cfg, h, w, gray)
    grid = block_grid(h, w)
    side = b""
    if cfg.quant_mode.file_mode != 0:
        rng = np.random.default_rng(0)
        if class_map is None:
            class_map = rng.integers(0, 3, grid).astype(np.uint8)
        if scale_idx is None:
            scale_idx = rng.integers(0, cfg.n_scales, grid).astype(np.uint8)
        side = pack_side_info(class_map, scale_idx, cfg.n_scales)
    else:
        class_map = scale_idx = None

    planes = [image] if gray else list(np.moveaxis(rgb_to_ycbcr(image), -1, 0))
    if not gray and header.color_mode == ColorMode.YCBCR_420:
        planes = [planes[0], subsample_420(planes[1]), subsample_420(planes[2])]
    assert [p.shape for p in planes] == plane_sizes(header)

    payloads = [_code_plane(planes[0], build_qmatrices(header, class_map, scale_idx), True)]
    for p in planes[1:]:
        payloads.append(_code_plane(p, chroma_qmatrix(cfg.quality), False))
    return write_gu(header, side, payloads)


def sample_image(height: int = 45, width: int = 61, seed: int = 0) -> np.ndarray:
    """Smooth colour image with a sharp bar and mild noise, uint8 (H, W, 3)."""
    yy, xx = np.mgrid[0:height, 0:width].astype(np.float64)
    base = 128 + 50 * np.sin(xx / 9.0) * np.cos(yy / 11.0)
    img = np.stack([base, base * 0.8 + 30, 255 - base], axis=-1)
    img[height // 3 : height // 3 + 4, :, :] = 20.0
    img += np.random.default_rng(seed).normal(0, 2, img.shape)
    return np.clip(np.round(img), 0, 255).astype(np.uint8)
