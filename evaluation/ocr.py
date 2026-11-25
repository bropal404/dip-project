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


def ocr_text(rgb: np.ndarray, upscale: int = 1, psm: int = 6) -> str | None:
    """
    Input:  rgb - uint8 (H, W, 3).
            upscale - integer factor for bicubic upsampling before OCR (Tesseract is tuned
                      for ~30 px capitals; small fonts need upsampling). Same for all methods.
            psm - Tesseract page segmentation mode (6 = one uniform block of text).
    Output: recognized text, or None if OCR is unavailable.
    """
    if not ocr_available():
        return None
    import pytesseract
    from PIL import Image

    rgb = np.asarray(rgb)
    if rgb.dtype != np.uint8 or rgb.ndim != 3 or rgb.shape[2] != 3:
        raise ValueError(f"expected uint8 (H, W, 3), got {rgb.dtype} {rgb.shape}")
    if upscale < 1:
        raise ValueError(f"upscale must be >= 1, got {upscale}")
    image = Image.fromarray(rgb)
    if upscale > 1:
        image = image.resize((rgb.shape[1] * upscale, rgb.shape[0] * upscale), Image.BICUBIC)
    return pytesseract.image_to_string(image, config=f"--psm {psm}")


def _normalize(text: str) -> str:
    return " ".join(text.split())


def _edit_distance(a: str | list[int], b: str | list[int]) -> int:
    """Levenshtein distance, one numpy-vectorized DP row per character of a.

    Row update: tmp[j] = min(prev[j] + 1, prev[j-1] + (a_i != b_j)), then the insertion
    chain cur[j] = min_k<=j (tmp[k] + j - k) is a running minimum of tmp[k] - k.
    """
    if len(a) < len(b):
        a, b = b, a
    if not b:
        return len(a)
    a_codes = [ord(c) for c in a] if isinstance(a, str) else list(a)
    b_codes = np.array([ord(c) for c in b] if isinstance(b, str) else list(b), dtype=np.int64)
    offsets = np.arange(len(b) + 1)
    previous = offsets.copy()
    for i, ca in enumerate(a_codes, start=1):
        cost = (b_codes != ca).astype(np.int64)
        tmp = np.empty(len(b) + 1, dtype=np.int64)
        tmp[0] = i
        tmp[1:] = np.minimum(previous[1:] + 1, previous[:-1] + cost)
        previous = np.minimum.accumulate(tmp - offsets) + offsets
    return int(previous[-1])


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


def word_error_rate(reference: str, hypothesis: str) -> float:
    """
    Input:  reference, hypothesis - texts (split on whitespace).
    Output: word-level Levenshtein distance / number of reference words, >= 0.
            Raise ValueError if the reference has no words.
    """
    ref, hyp = reference.split(), hypothesis.split()
    if not ref:
        raise ValueError("reference text is empty")
    vocab: dict[str, int] = {}
    ref_ids = [vocab.setdefault(w, len(vocab)) for w in ref]
    hyp_ids = [vocab.setdefault(w, len(vocab)) for w in hyp]
    return _edit_distance(ref_ids, hyp_ids) / len(ref)
