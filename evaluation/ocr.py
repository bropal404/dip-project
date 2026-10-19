# OWNER: Ujjwal
"""Optional OCR evaluation (pytesseract). Reported as a task-level metric only.

pytesseract and the tesseract binary are optional; every function degrades gracefully
(returns False / None) when they are missing.
"""

from __future__ import annotations

import numpy as np


def ocr_available() -> bool:
    """
    Input:  nothing.
    Output: True if pytesseract and the tesseract binary are both usable.
    """
    try:
        import pytesseract

        pytesseract.get_tesseract_version()
    except ImportError:
        return False
    except Exception:  # tesseract binary missing or broken (pytesseract raises its own errors)
        return False
    return True


def ocr_text(rgb: np.ndarray) -> str | None:
    """
    Input:  rgb - uint8 (H, W, 3).
    Output: recognized text, or None if OCR is unavailable.
    """
    if not ocr_available():
        return None
    import pytesseract
    from PIL import Image

    rgb = np.asarray(rgb)
    if rgb.dtype != np.uint8 or rgb.ndim != 3 or rgb.shape[2] != 3:
        raise ValueError(f"expected uint8 (H, W, 3), got {rgb.dtype} {rgb.shape}")
    return pytesseract.image_to_string(Image.fromarray(rgb))


def _normalize(text: str) -> str:
    return " ".join(text.split())


def _edit_distance(a: str, b: str) -> int:
    """Levenshtein distance with a two-row table."""
    if len(a) < len(b):
        a, b = b, a
    previous = list(range(len(b) + 1))
    for i, ca in enumerate(a, start=1):
        current = [i]
        for j, cb in enumerate(b, start=1):
            current.append(min(previous[j] + 1, current[j - 1] + 1, previous[j - 1] + (ca != cb)))
        previous = current
    return previous[-1]


def character_error_rate(reference: str, hypothesis: str) -> float:
    """
    Input:  reference - ground-truth text; hypothesis - OCR output.
    Output: Levenshtein edit distance / len(reference) (whitespace-normalized), >= 0.
            Raise ValueError if the reference is empty after normalization.
    """
    ref = _normalize(reference)
    if not ref:
        raise ValueError("reference text is empty")
    return _edit_distance(ref, _normalize(hypothesis)) / len(ref)
