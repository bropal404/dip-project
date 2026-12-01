# OWNER: Gopal
"""Evaluation metrics: PSNR, SSIM, bpp, side-info fraction, blocking.

Extended metrics (all on BT.601 luma Y unless stated, inputs 0..255):
  * y_psnr           - PSNR of the luma plane (primary PSNR in the report).
  * ms_ssim          - multi-scale SSIM (Wang, Simoncelli & Bovik 2003): 5 scales, weights
                       (0.0448, 0.2856, 0.3001, 0.2363, 0.1333), Gaussian window sigma 1.5,
                       2x2 average-pool between scales, negative cs/l values clipped to 0.
  * gmsd             - gradient magnitude similarity deviation (Xue et al. 2014): 2x2
                       average-pool, Prewitt/3 gradients, c = 170; lower is better, 0 = same.
  * blocking_ratio   - GBIM-style: mean |step| across 8x8 grid lines divided by mean |step|
                       between all other adjacent pixel pairs. ~1 = no visible grid; global
                       blur lowers both terms, so it cannot win by blurring.
  * ringing          - mean |error| in a band 1..3 px away from Canny edges of the ORIGINAL
                       luma (edge pixels themselves excluded): mosquito noise around edges.
  * region_psnr / region_ssim - luma PSNR / mean SSIM-map value over the pixels of the
                       blocks of one class in a REFERENCE class map (same map for every
                       method, so all methods are scored on the same pixels).

OCR lives in evaluation/ocr.py (Ujjwal).
"""

from __future__ import annotations

from typing import Optional

import numpy as np
from scipy import ndimage

try:
    from skimage.metrics import structural_similarity

    _HAS_SKIMAGE = True
except Exception:  # pragma: no cover - optional dependency
    structural_similarity = None
    _HAS_SKIMAGE = False


def psnr(original: np.ndarray, reconstructed: np.ndarray, max_val: float = 255.0) -> float:
    """Peak Signal-to-Noise Ratio in dB."""
    original = np.asarray(original, dtype=np.float64)
    reconstructed = np.asarray(reconstructed, dtype=np.float64)
    if original.shape != reconstructed.shape:
        raise ValueError(f"shape mismatch: {original.shape} vs {reconstructed.shape}")
    mse = float(np.mean((original - reconstructed) ** 2))
    if mse == 0.0:
        return float("inf")
    return float(10.0 * np.log10((max_val**2) / mse))


def ssim(original: np.ndarray, reconstructed: np.ndarray) -> Optional[float]:
    """Structural Similarity Index. Returns None if scikit-image unavailable."""
    if not _HAS_SKIMAGE:
        return None
    original = np.asarray(original, dtype=np.float64)
    reconstructed = np.asarray(reconstructed, dtype=np.float64)
    if original.shape != reconstructed.shape:
        raise ValueError(f"shape mismatch: {original.shape} vs {reconstructed.shape}")
    if original.ndim == 3:
        return float(
            structural_similarity(original, reconstructed, channel_axis=2, data_range=255.0)
        )
    return float(structural_similarity(original, reconstructed, data_range=255.0))


def bpp(total_bytes: int, height: int, width: int) -> float:
    """Bits per pixel from total bitstream size (header + side info + payload)."""
    if height <= 0 or width <= 0:
        raise ValueError("height and width must be positive")
    return (total_bytes * 8.0) / (height * width)


def blocking_metric(image: np.ndarray, block_size: int = 8) -> float:
    """Mean absolute discontinuity across 8x8 block boundaries (lower is better)."""
    image = np.asarray(image, dtype=np.float64)
    h, w = image.shape[:2]
    discs = []
    # horizontal boundaries
    for b in range(block_size, h, block_size):
        if b < h:
            discs.append(np.mean(np.abs(image[b - 1, :] - image[b, :])))
    # vertical boundaries
    for b in range(block_size, w, block_size):
        if b < w:
            discs.append(np.mean(np.abs(image[:, b - 1] - image[:, b])))
    if not discs:
        return 0.0
    return float(np.mean(discs))


def side_info_fraction(side_info_bytes: int, total_bytes: int) -> float:
    """
    Input:  side_info_bytes - bytes of the SIDE INFO section (incl. its length field);
            total_bytes - full .gu file size.
    Output: side_info_bytes / total_bytes in [0, 1]. Raise ValueError if total_bytes <= 0.
    """
    if total_bytes <= 0:
        raise ValueError("total_bytes must be positive")
    if not (0 <= side_info_bytes <= total_bytes):
        raise ValueError(f"side_info_bytes {side_info_bytes} not in [0, {total_bytes}]")
    return side_info_bytes / total_bytes


# ---------------------------------------------------------------------------
# Extended metrics
# ---------------------------------------------------------------------------

_BT601 = np.array([0.299, 0.587, 0.114])
_MS_SSIM_WEIGHTS = np.array([0.0448, 0.2856, 0.3001, 0.2363, 0.1333])
_SSIM_K1, _SSIM_K2, _SSIM_SIGMA = 0.01, 0.03, 1.5
_GMSD_C = 170.0


def luma(image: np.ndarray) -> np.ndarray:
    """BT.601 luma (float64, 0..255) of an RGB image; a 2-D image is returned as float."""
    image = np.asarray(image, dtype=np.float64)
    if image.ndim == 2:
        return image
    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError(f"expected (H, W) or (H, W, 3), got {image.shape}")
    return image @ _BT601


def _pair(original: np.ndarray, reconstructed: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    a, b = luma(original), luma(reconstructed)
    if a.shape != b.shape:
        raise ValueError(f"shape mismatch: {a.shape} vs {b.shape}")
    return a, b


def y_psnr(original: np.ndarray, reconstructed: np.ndarray) -> float:
    """PSNR (dB) of the BT.601 luma planes."""
    return psnr(*_pair(original, reconstructed))


def _ssim_maps(a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(luminance map l, contrast-structure map cs) with a Gaussian window."""
    c1, c2 = (_SSIM_K1 * 255.0) ** 2, (_SSIM_K2 * 255.0) ** 2

    def blur(x: np.ndarray) -> np.ndarray:
        return ndimage.gaussian_filter(x, _SSIM_SIGMA, truncate=3.5, mode="reflect")

    mu_a, mu_b = blur(a), blur(b)
    var_a = blur(a * a) - mu_a**2
    var_b = blur(b * b) - mu_b**2
    cov = blur(a * b) - mu_a * mu_b
    lum = (2 * mu_a * mu_b + c1) / (mu_a**2 + mu_b**2 + c1)
    cs = (2 * cov + c2) / (var_a + var_b + c2)
    return lum, cs


def ssim_map(original: np.ndarray, reconstructed: np.ndarray) -> np.ndarray:
    """Per-pixel luma SSIM map (Gaussian window, sigma 1.5)."""
    lum, cs = _ssim_maps(*_pair(original, reconstructed))
    return lum * cs


def _pool2(x: np.ndarray) -> np.ndarray:
    h, w = (x.shape[0] // 2) * 2, (x.shape[1] // 2) * 2
    return x[:h, :w].reshape(h // 2, 2, w // 2, 2).mean(axis=(1, 3))


def ms_ssim(original: np.ndarray, reconstructed: np.ndarray) -> float:
    """Multi-scale SSIM of the luma planes (see module doc). Needs >= 32 px per side."""
    a, b = _pair(original, reconstructed)
    if min(a.shape) < 2 ** (len(_MS_SSIM_WEIGHTS) - 1) * 2:
        raise ValueError(f"image {a.shape} too small for {len(_MS_SSIM_WEIGHTS)}-scale MS-SSIM")
    values = []
    for scale in range(len(_MS_SSIM_WEIGHTS)):
        lum, cs = _ssim_maps(a, b)
        last = scale == len(_MS_SSIM_WEIGHTS) - 1
        values.append(max(float((lum * cs).mean() if last else cs.mean()), 0.0))
        a, b = _pool2(a), _pool2(b)
    return float(np.prod(np.power(values, _MS_SSIM_WEIGHTS)))


def gmsd(original: np.ndarray, reconstructed: np.ndarray) -> float:
    """Gradient magnitude similarity deviation of the luma planes (lower is better)."""
    a, b = (_pool2(x) for x in _pair(original, reconstructed))
    kx = np.array([[1, 0, -1], [1, 0, -1], [1, 0, -1]], dtype=np.float64) / 3.0

    def magnitude(x: np.ndarray) -> np.ndarray:
        gx = ndimage.correlate(x, kx, mode="nearest")
        gy = ndimage.correlate(x, kx.T, mode="nearest")
        return np.hypot(gx, gy)

    ma, mb = magnitude(a), magnitude(b)
    gms = (2 * ma * mb + _GMSD_C) / (ma**2 + mb**2 + _GMSD_C)
    return float(gms.std())


def blocking_ratio(image: np.ndarray, block_size: int = 8) -> float:
    """
    Input:  image - (H, W) or (H, W, 3); block_size - grid period.
    Output: mean |step| across block boundaries / mean |step| elsewhere (luma). Returns
            1.0 for an image with no steps at all. Raise ValueError if the image is
            smaller than two blocks in both directions.
    """
    y = luma(image)
    h, w = y.shape
    if h <= block_size and w <= block_size:
        raise ValueError("image must span at least one block boundary")
    dx = np.abs(np.diff(y, axis=1))  # step between column j and j+1
    dy = np.abs(np.diff(y, axis=0))
    bx = (np.arange(w - 1) % block_size) == block_size - 1
    by = (np.arange(h - 1) % block_size) == block_size - 1
    boundary = np.concatenate([dx[:, bx].ravel(), dy[by, :].ravel()])
    inner = np.concatenate([dx[:, ~bx].ravel(), dy[~by, :].ravel()])
    d_b = float(boundary.mean()) if boundary.size else 0.0
    d_n = float(inner.mean()) if inner.size else 0.0
    if d_b == 0.0 and d_n == 0.0:
        return 1.0
    return d_b / max(d_n, 1e-9)


def ringing(
    original: np.ndarray, reconstructed: np.ndarray, band: tuple[int, int] = (1, 3)
) -> Optional[float]:
    """
    Input:  original, reconstructed - same-shape images; band - (min, max) distance in
            pixels from the nearest Canny edge (sigma 1) of the original luma.
    Output: mean |luma error| over the band pixels, or None if the original has no edges.
    """
    from skimage import feature

    a, b = _pair(original, reconstructed)
    lo, hi = band
    if not (0 < lo <= hi):
        raise ValueError(f"band must satisfy 0 < min <= max, got {band}")
    edges = feature.canny(a / 255.0, sigma=1.0)
    if not edges.any():
        return None
    dist = ndimage.distance_transform_edt(~edges)
    mask = (dist >= lo) & (dist <= hi)
    if not mask.any():
        return None
    return float(np.abs(a - b)[mask].mean())


def class_pixel_mask(class_map: np.ndarray, block_class: int, height: int, width: int) -> np.ndarray:
    """bool (height, width): pixels of the blocks whose class is block_class."""
    class_map = np.asarray(class_map)
    expected = (-(-height // 8), -(-width // 8))
    if class_map.shape != expected:
        raise ValueError(f"class map {class_map.shape} does not cover {height}x{width}")
    blocks = class_map == block_class
    return np.repeat(np.repeat(blocks, 8, axis=0), 8, axis=1)[:height, :width]


def region_psnr(
    original: np.ndarray, reconstructed: np.ndarray, class_map: np.ndarray, block_class: int
) -> Optional[float]:
    """Luma PSNR over the pixels of one class (None if the class is absent)."""
    a, b = _pair(original, reconstructed)
    mask = class_pixel_mask(class_map, block_class, *a.shape)
    if not mask.any():
        return None
    return psnr(a[mask], b[mask])


def region_ssim(
    original: np.ndarray, reconstructed: np.ndarray, class_map: np.ndarray, block_class: int
) -> Optional[float]:
    """Mean luma SSIM-map value over the pixels of one class (None if absent)."""
    smap = ssim_map(original, reconstructed)
    mask = class_pixel_mask(class_map, block_class, *smap.shape)
    if not mask.any():
        return None
    return float(smap[mask].mean())


def mask_psnr(original: np.ndarray, reconstructed: np.ndarray, mask: np.ndarray) -> Optional[float]:
    """Luma PSNR over the pixels where mask is True (None if the mask is empty)."""
    a, b = _pair(original, reconstructed)
    mask = np.asarray(mask, dtype=bool)
    if mask.shape != a.shape:
        raise ValueError(f"mask {mask.shape} does not match image {a.shape}")
    if not mask.any():
        return None
    return psnr(a[mask], b[mask])


def mask_ssim(original: np.ndarray, reconstructed: np.ndarray, mask: np.ndarray) -> Optional[float]:
    """Mean luma SSIM-map value over the pixels where mask is True (None if empty)."""
    smap = ssim_map(original, reconstructed)
    mask = np.asarray(mask, dtype=bool)
    if mask.shape != smap.shape:
        raise ValueError(f"mask {mask.shape} does not match image {smap.shape}")
    if not mask.any():
        return None
    return float(smap[mask].mean())
