# OWNER: Gopal
"""Shared configuration, constants, and data structures for the adaptive DCT codec.

Kept intentionally small: algorithm parameters, the JPEG quantization matrices,
block class codes, and the experiment-mode enum. Nothing else lives here.

FROZEN CONTRACT: field names and meanings are shared by both owners. Add or change a
field only after both Ujjwal and Gopal agree; tuning a default value is fine.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import Enum, IntEnum
from typing import Final

import numpy as np

from lib.format import GuQuantMode

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

BLOCK_SIZE: Final[int] = 8

# Level shift applied to every plane (Y, Cb, Cr) before the forward DCT and undone
# after the inverse DCT. The CALLER does it: encoder/pipeline.py subtracts it,
# decoder/reconstruction.py adds it back. transform.py never shifts.
LEVEL_SHIFT: Final[float] = 128.0

# Standard JPEG luminance quantization matrix (quality 50 basis).
JPEG_LUMINANCE_QMATRIX: Final[np.ndarray] = np.array(
    [
        [16, 11, 10, 16, 24, 40, 51, 61],
        [12, 12, 14, 19, 26, 58, 60, 55],
        [14, 13, 16, 24, 40, 57, 69, 56],
        [14, 17, 22, 29, 51, 87, 80, 62],
        [18, 22, 37, 56, 68, 109, 103, 77],
        [24, 35, 55, 64, 81, 104, 113, 74],
        [49, 64, 78, 87, 103, 121, 120, 101],
        [72, 92, 95, 98, 112, 100, 103, 99],
    ],
    dtype=np.float64,
)

# Standard JPEG chrominance quantization matrix (quality 50 basis, Annex K).
JPEG_CHROMINANCE_QMATRIX: Final[np.ndarray] = np.array(
    [
        [17, 18, 24, 47, 99, 99, 99, 99],
        [18, 21, 26, 66, 99, 99, 99, 99],
        [24, 26, 56, 99, 99, 99, 99, 99],
        [47, 66, 99, 99, 99, 99, 99, 99],
        [99, 99, 99, 99, 99, 99, 99, 99],
        [99, 99, 99, 99, 99, 99, 99, 99],
        [99, 99, 99, 99, 99, 99, 99, 99],
        [99, 99, 99, 99, 99, 99, 99, 99],
    ],
    dtype=np.float64,
)

# Zig-zag order for an 8x8 block (row, col) pairs.
ZIG_ZAG_ORDER: Final[list[tuple[int, int]]] = [
    (0, 0),
    (0, 1),
    (1, 0),
    (2, 0),
    (1, 1),
    (0, 2),
    (0, 3),
    (1, 2),
    (2, 1),
    (3, 0),
    (4, 0),
    (3, 1),
    (2, 2),
    (1, 3),
    (0, 4),
    (0, 5),
    (1, 4),
    (2, 3),
    (3, 2),
    (4, 1),
    (5, 0),
    (6, 0),
    (5, 1),
    (4, 2),
    (3, 3),
    (2, 4),
    (1, 5),
    (0, 6),
    (0, 7),
    (1, 6),
    (2, 5),
    (3, 4),
    (4, 3),
    (5, 2),
    (6, 1),
    (7, 0),
    (7, 1),
    (6, 2),
    (5, 3),
    (4, 4),
    (3, 5),
    (2, 6),
    (1, 7),
    (2, 7),
    (3, 6),
    (4, 5),
    (5, 4),
    (6, 3),
    (7, 2),
    (7, 3),
    (6, 4),
    (5, 5),
    (4, 6),
    (3, 7),
    (4, 7),
    (5, 6),
    (6, 5),
    (7, 4),
    (7, 5),
    (6, 6),
    (5, 7),
    (6, 7),
    (7, 6),
    (7, 7),
]

# ---------------------------------------------------------------------------
# Enums
# ---------------------------------------------------------------------------


class BlockClass(IntEnum):
    """Structural class of a luma 8x8 block. Values are the 2-bit codes stored in .gu."""

    FLAT = 0
    EDGE_TEXT = 1
    TEXTURE = 2


class EdgeDirection(IntEnum):
    """Dominant edge direction of an EdgeText block (directional mask, format v2).

    HORIZONTAL: edges run horizontally (gradient mostly vertical) -> energy in DCT column 0.
    VERTICAL:   edges run vertically (gradient mostly horizontal) -> energy in DCT row 0.
    MIXED:      no single direction (low coherence or diagonal) -> zig-zag edge_cutoff rule.
    """

    MIXED = 0
    HORIZONTAL = 1
    VERTICAL = 2


class QuantMode(Enum):
    """The four experiment configurations (baselines / ablations)."""

    FIXED = "fixed"
    ACTIVITY_ONLY = "activity_only"
    ADAPTIVE_NO_FILTERS = "adaptive_no_filters"
    FULL_PIPELINE = "full_pipeline"

    @property
    def file_mode(self) -> GuQuantMode:
        """Quantization mode written to the .gu header."""
        return _FILE_MODE[self]

    @property
    def post_filters(self) -> bool:
        """True if deblocking + Texture bilateral are enabled at decode time."""
        return self is QuantMode.FULL_PIPELINE


_FILE_MODE: Final[dict[QuantMode, GuQuantMode]] = {
    QuantMode.FIXED: GuQuantMode.FIXED,
    QuantMode.ACTIVITY_ONLY: GuQuantMode.ACTIVITY_ONLY,
    QuantMode.ADAPTIVE_NO_FILTERS: GuQuantMode.ADAPTIVE,
    QuantMode.FULL_PIPELINE: GuQuantMode.ADAPTIVE,
}


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------


@dataclass
class CodecConfig:
    """Configuration shared by encoder, decoder, and evaluation.

    Fields marked [header] are written to the .gu file; the decoder reads them from the
    header, not from its own config. All other encoder fields affect only the encoder.
    """

    # --- Mode / rate ------------------------------------------------- (shared)
    quant_mode: QuantMode = QuantMode.ADAPTIVE_NO_FILTERS  # [header] via file_mode
    quality: int = 50  # [header] IJG quality 1..100, applied to luma and chroma bases

    # --- Colour / chroma ------------------------------------------- (Ujjwal)
    chroma_subsample: bool = True  # [header] True -> YCBCR_420, False -> YCBCR_444
    chroma_kernel: str = "gaussian"  # "gaussian" | "box" (3x3 anti-alias filter)
    chroma_sigma: float = 1.0  # Gaussian sigma for the 3x3 kernel

    # --- Activity / edges ------------------------------------------ (Ujjwal)
    edge_detector: str = "canny"  # "canny" | "sobel_otsu"
    canny_sigma: float = 1.0
    canny_low: float | None = None  # None -> skimage default
    canny_high: float | None = None

    # --- Classification (calibrate on data/calibration only) ------- (Ujjwal)
    flat_activity_max: float = 8.0  # activity <= this -> Flat
    edge_text_edge_density_min: float = 0.10  # else density >= this -> EdgeText, else Texture

    # --- Activity scale ---------------------------------------------- (Ujjwal)
    # "inverse" (agreed default): scale = (A + A_avg) / (2 * A_avg)
    #     -> flat blocks finer (scale < 1), busy blocks coarser; matches proposal text.
    # "literal": scale = 2 * A_avg / (A + A_avg), proposal formula as printed.
    # "tm5":     scale = (2A + A_avg) / (A + 2 * A_avg), MPEG-2 Test Model 5 (prior work).
    scale_formula: str = "inverse"
    activity_eps: float = 1e-6  # floor on A_avg (constant images)
    flat_scale_cap: float = 1.0  # Flat: scale <= this

    # --- Scale table / side info ---------------------------------- (shared)
    n_scales: int = 16  # [header] -> 4-bit index; side info = 2 + 4 = 6 bits/block
    scale_min: float = 0.5  # [header] log-spaced table endpoints; scales are clipped here
    scale_max: float = 4.0  # [header]

    # --- Side-info coding (format v2) ----------------------------- (shared)
    # "raw": fixed-width fields (6 bits/block by default).
    # "context": adaptive arithmetic coding with neighbour contexts (lib/sideinfo.py).
    # "auto": encode both, keep the smaller (never worse than raw).
    side_info_coding: str = "raw"

    # --- Directional EdgeText mask (format v2) ---------------------- (shared)
    edge_directional: bool = False  # [header flag] per-EdgeText-block direction
    coherence_min: float = 0.5  # structure-tensor coherence below this -> MIXED
    direction_angle_max: float = 22.5  # degrees from an axis still counted as that axis
    direction_band: int = 1  # [header] DCT rows/cols (0..band) kept unscaled

    # --- Bi-level block mode (format v2, FLAG_BILEVEL) -------------- (Gopal)
    # A luma block may be coded as two grey levels + a context-coded binary mask instead
    # of DCT coefficients, when that has lower rate-distortion cost (encoder/bilevel.py).
    bilevel: bool = False  # [header flag]
    bilevel_lambda_mult: float = 0.25  # lambda = mult * ln2/6 * median(Q)^2; calibrated
    bilevel_classes: str = "edge"  # "edge": only EdgeText blocks may switch; "all": ablation

    # --- Quantization --------------------------------------------- (Gopal)
    # EdgeText: zig-zag positions < edge_cutoff (anti-diagonals u+v <= 6) are scaled,
    # positions >= edge_cutoff keep the unscaled quality matrix.
    edge_cutoff: int = 28  # [header]

    # --- Reconstruction / post-processing ------------------------- (Gopal)
    chroma_upsample: str = "bilinear"  # "nearest" | "bilinear" | "bicubic"
    deblocking: bool = False  # decode-time switch, not stored in .gu
    bilateral_texture: bool = False  # decode-time switch, not stored in .gu
    deblock_alpha: float = 20.0  # max boundary step treated as artifact
    deblock_beta: float = 6.0  # max step inside each side of the boundary
    bilateral_sigma_spatial: float = 1.5
    bilateral_sigma_range: float = 20.0
    bilateral_window: int = 5

    @classmethod
    def for_experiment(cls, mode: QuantMode, quality: int, **overrides: object) -> CodecConfig:
        """Config for one experiment cell; post-filters follow mode.post_filters."""
        cfg = cls(
            quant_mode=mode,
            quality=quality,
            deblocking=mode.post_filters,
            bilateral_texture=mode.post_filters,
            **overrides,  # type: ignore[arg-type]
        )
        cfg.validate()
        return cfg

    def validate(self) -> None:
        """Raise ValueError if any field is out of range."""
        if not (1 <= self.quality <= 100):
            raise ValueError(f"quality must be in [1, 100], got {self.quality}")
        if self.chroma_kernel not in ("gaussian", "box"):
            raise ValueError(f"unknown chroma_kernel {self.chroma_kernel!r}")
        if self.edge_detector not in ("canny", "sobel_otsu"):
            raise ValueError(f"unknown edge_detector {self.edge_detector!r}")
        if self.scale_formula not in ("inverse", "literal", "tm5"):
            raise ValueError(f"unknown scale_formula {self.scale_formula!r}")
        if not (0.0 < self.scale_min <= self.scale_max):
            raise ValueError("require 0 < scale_min <= scale_max")
        if not (2 <= self.n_scales <= 255):
            raise ValueError("n_scales must be in [2, 255] (stored as u8)")
        if not (0 <= self.edge_cutoff <= 64):
            raise ValueError("edge_cutoff must be in [0, 64]")
        if self.flat_scale_cap <= 0:
            raise ValueError("flat_scale_cap must be positive")
        if not (0.0 <= self.edge_text_edge_density_min <= 1.0):
            raise ValueError("edge_text_edge_density_min must be in [0, 1]")
        if self.chroma_upsample not in ("nearest", "bilinear", "bicubic"):
            raise ValueError(f"unknown chroma_upsample {self.chroma_upsample!r}")
        if self.bilateral_window < 3 or self.bilateral_window % 2 == 0:
            raise ValueError("bilateral_window must be odd and >= 3")
        if self.side_info_coding not in ("raw", "context", "auto"):
            raise ValueError(f"unknown side_info_coding {self.side_info_coding!r}")
        if self.bilevel_classes not in ("edge", "all"):
            raise ValueError(f"unknown bilevel_classes {self.bilevel_classes!r}")
        if not (self.bilevel_lambda_mult > 0 and math.isfinite(self.bilevel_lambda_mult)):
            raise ValueError("bilevel_lambda_mult must be finite and positive")
        if not (0.0 <= self.coherence_min <= 1.0):
            raise ValueError("coherence_min must be in [0, 1]")
        if not (0.0 < self.direction_angle_max <= 45.0):
            raise ValueError("direction_angle_max must be in (0, 45] degrees")
        if not (0 <= self.direction_band <= 7):
            raise ValueError("direction_band must be in [0, 7]")
