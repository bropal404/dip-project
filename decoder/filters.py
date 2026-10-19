# OWNER: Gopal
"""Optional post-processing: 8x8 deblocking and Texture-only bilateral filtering.

Deblocking (H.264-inspired, no side information): for every 8x8 boundary with pixels
p1 p0 | q0 q1, filter only if
    |p0 - q0| < alpha   (small step -> likely a quantization artifact, not a real edge)
    |p1 - p0| < beta and |q1 - q0| < beta   (both sides locally smooth)
then  delta = (4 (q0 - p0) + (p1 - q1)) / 8
      p0 += delta, q0 -= delta, p1 += delta / 2, q1 -= delta / 2
which turns a pure step of size s into a monotone ramp (3/16, 6/16, 10/16, 13/16 of s).
Vertical boundaries are filtered first, then horizontal ones on the result.

Bilateral (Tomasi & Manduchi 1998): Gaussian spatial weight x Gaussian range weight on the
joint (all-channel) intensity difference; applied only to pixels of Texture blocks.
"""

from __future__ import annotations

import numpy as np

from lib.config import BLOCK_SIZE, BlockClass, CodecConfig


def _check_image(image: np.ndarray) -> np.ndarray:
    image = np.asarray(image, dtype=np.float64)
    if image.ndim not in (2, 3) or (image.ndim == 3 and image.shape[2] not in (1, 3)):
        raise ValueError(f"image must be (H, W) or (H, W, 3), got {image.shape}")
    return image


def _deblock_columns(img: np.ndarray, alpha: float, beta: float) -> np.ndarray:
    """Filter vertical 8x8 boundaries (between columns b-1 and b)."""
    out = img.copy()
    for b in range(BLOCK_SIZE, img.shape[1] - 1, BLOCK_SIZE):
        p1, p0, q0, q1 = img[:, b - 2], img[:, b - 1], img[:, b], img[:, b + 1]
        apply = (np.abs(p0 - q0) < alpha) & (np.abs(p1 - p0) < beta) & (np.abs(q1 - q0) < beta)
        delta = np.where(apply, (4.0 * (q0 - p0) + (p1 - q1)) / 8.0, 0.0)
        out[:, b - 2] = p1 + delta / 2.0
        out[:, b - 1] = p0 + delta
        out[:, b] = q0 - delta
        out[:, b + 1] = q1 - delta / 2.0
    return out


def deblock(image: np.ndarray, cfg: CodecConfig) -> np.ndarray:
    """
    Input:  image - float (H, W) or (H, W, 3), reconstructed (before clipping).
            cfg   - cfg.deblock_alpha, cfg.deblock_beta (H.264-style thresholds).
    Output: float64 same shape; pixels next to 8x8 boundaries smoothed only where the
            step across the boundary is small (quantization artifact), not at real edges.
    """
    image = _check_image(image)
    if cfg.deblock_alpha <= 0 or cfg.deblock_beta <= 0:
        raise ValueError("deblock_alpha and deblock_beta must be positive")
    out = _deblock_columns(image, cfg.deblock_alpha, cfg.deblock_beta)
    out = _deblock_columns(out.swapaxes(0, 1), cfg.deblock_alpha, cfg.deblock_beta)
    return out.swapaxes(0, 1).copy()


def _bilateral(img: np.ndarray, sigma_s: float, sigma_r: float, window: int) -> np.ndarray:
    x = img[..., None] if img.ndim == 2 else img
    r = window // 2
    h, w = x.shape[:2]
    padded = np.pad(x, ((r, r), (r, r), (0, 0)), mode="edge")
    num = np.zeros_like(x)
    den = np.zeros((h, w))
    for dy in range(-r, r + 1):
        for dx in range(-r, r + 1):
            nb = padded[r + dy : r + dy + h, r + dx : r + dx + w]
            w_s = np.exp(-(dy * dy + dx * dx) / (2.0 * sigma_s**2))
            w_r = np.exp(-np.sum((nb - x) ** 2, axis=2) / (2.0 * sigma_r**2))
            weight = w_s * w_r
            num += weight[..., None] * nb
            den += weight
    out = num / den[..., None]
    return out[..., 0] if img.ndim == 2 else out


def texture_pixel_mask(class_map: np.ndarray, height: int, width: int) -> np.ndarray:
    """
    Input:  class_map - uint8 (nby, nbx) covering the padded image; target height, width.
    Output: bool (height, width), True on pixels belonging to Texture blocks.
    """
    class_map = np.asarray(class_map)
    expected = (-(-height // BLOCK_SIZE), -(-width // BLOCK_SIZE))
    if class_map.shape != expected:
        raise ValueError(
            f"class_map {class_map.shape} does not match {expected} for {height}x{width}"
        )
    texture = class_map == BlockClass.TEXTURE
    return np.repeat(np.repeat(texture, BLOCK_SIZE, 0), BLOCK_SIZE, 1)[:height, :width]


def bilateral_texture(image: np.ndarray, class_map: np.ndarray, cfg: CodecConfig) -> np.ndarray:
    """
    Input:  image     - float (H, W) or (H, W, 3).
            class_map - uint8 (nby, nbx) luma classes.
            cfg       - bilateral sigma_spatial, sigma_range, window size.
    Output: float64 same shape; bilateral filter applied ONLY inside Texture blocks,
            Flat and EdgeText blocks are left unchanged.
    """
    image = _check_image(image)
    if cfg.bilateral_sigma_spatial <= 0 or cfg.bilateral_sigma_range <= 0:
        raise ValueError("bilateral sigmas must be positive")
    if cfg.bilateral_window < 3 or cfg.bilateral_window % 2 == 0:
        raise ValueError("bilateral_window must be odd and >= 3")
    mask = texture_pixel_mask(class_map, image.shape[0], image.shape[1])
    if not mask.any():
        return image.copy()
    filtered = _bilateral(
        image, cfg.bilateral_sigma_spatial, cfg.bilateral_sigma_range, cfg.bilateral_window
    )
    if image.ndim == 3:
        mask = mask[..., None]
    return np.where(mask, filtered, image)
