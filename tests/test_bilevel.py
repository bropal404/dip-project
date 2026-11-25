"""Bi-level block mode: Lloyd-Max fit, section coding, RD decision, codec round trip."""

from __future__ import annotations

import dataclasses

import numpy as np
import pytest

from decoder.bitstream import GuFormatError, parse_gu
from decoder.pipeline import decode_gu
from encoder.bilevel import choose_bilevel, fit_bilevel, lagrange_lambda
from encoder.pipeline import encode_image
from lib.bilevel import decode_bilevel, encode_bilevel, estimate_bits, paint
from lib.config import BlockClass, CodecConfig, QuantMode
from lib.format import FLAG_BILEVEL


def _text_like(seed: int = 0, size: tuple[int, int] = (48, 64)) -> np.ndarray:
    """Dark strokes on a light background (RGB uint8)."""
    rng = np.random.default_rng(seed)
    img = np.full(size, 235.0)
    for _ in range(25):
        y, x = rng.integers(0, size[0] - 6), rng.integers(0, size[1] - 6)
        if rng.random() < 0.5:
            img[y : y + 1 + rng.integers(1, 3), x : x + 6] = 30
        else:
            img[y : y + 6, x : x + 1 + rng.integers(1, 3)] = 30
    return np.repeat(img[..., None], 3, axis=2).astype(np.uint8)


def _random_section(seed: int, nby: int = 3, nbx: int = 4):
    rng = np.random.default_rng(seed)
    modes = (rng.random((nby, nbx)) < 0.5).astype(np.uint8)
    masks = (rng.random((nby, nbx, 8, 8)) < 0.3).astype(np.uint8)
    lo = rng.integers(0, 256, (nby, nbx))
    hi = rng.integers(0, 256, (nby, nbx))
    return modes, masks, lo, hi


# --- fit -----------------------------------------------------------------------------


def test_fit_exact_on_two_level_block():
    block = np.where(np.arange(64).reshape(1, 1, 8, 8) % 8 < 3, 20.0, 200.0)
    mask, lo, hi, sse = fit_bilevel(block)
    assert (lo[0, 0], hi[0, 0]) == (20, 200)
    assert sse[0, 0] == 0
    assert mask[0, 0].sum() == 5 * 8  # columns 3..7 are the bright side


def test_fit_constant_block():
    mask, lo, hi, sse = fit_bilevel(np.full((1, 1, 8, 8), 77.0))
    assert lo[0, 0] == hi[0, 0] == 77
    assert mask.sum() == 0 and sse[0, 0] == 0


def test_lloyd_not_worse_than_midpoint_threshold():
    rng = np.random.default_rng(1)
    blocks = rng.uniform(0, 255, (5, 5, 8, 8))
    _, _, _, sse = fit_bilevel(blocks)
    lo, hi = blocks.min(axis=(2, 3)), blocks.max(axis=(2, 3))
    mask = blocks > ((lo + hi) / 2)[..., None, None]
    m1 = (blocks * mask).sum(axis=(2, 3)) / np.maximum(mask.sum(axis=(2, 3)), 1)
    m0 = (blocks * ~mask).sum(axis=(2, 3)) / np.maximum((~mask).sum(axis=(2, 3)), 1)
    one_step = ((blocks - np.where(mask, m1[..., None, None], m0[..., None, None])) ** 2).sum(
        axis=(2, 3)
    )
    assert np.all(sse <= one_step + 64 * 0.25 + 1e-9)  # + rounding of levels to integers


# --- section coding ------------------------------------------------------------------


@pytest.mark.parametrize("seed", range(4))
def test_section_round_trip(seed):
    modes, masks, lo, hi = _random_section(seed)
    data, block_bits = encode_bilevel(modes, masks, lo, hi)
    m2, k2, lo2, hi2 = decode_bilevel(data, *modes.shape)
    on = modes.astype(bool)
    assert np.array_equal(m2, modes)
    assert np.array_equal(k2[on], masks[on]) and not k2[~on].any()
    assert np.array_equal(lo2[on], lo[on]) and np.array_equal(hi2[on], hi[on])
    assert block_bits.sum() <= 8 * len(data) + 1e-9


def test_section_rejects_padded_and_never_silently_accepts_truncated():
    section = _random_section(7)
    data, _ = encode_bilevel(*section)
    with pytest.raises(ValueError):
        decode_bilevel(data + b"\x00", 3, 4)
    # An arithmetic decoder cannot always notice a missing tail (it reads zeros and the
    # length check can match by chance); it must then at least decode something different.
    try:
        modes, masks, lo, hi = decode_bilevel(data[:-1], 3, 4)
    except ValueError:
        return
    assert not (
        np.array_equal(modes, section[0])
        and np.array_equal(masks * modes[..., None, None], section[1] * section[0][..., None, None])
    )


def test_estimate_close_to_real_size():
    modes, masks, lo, hi = _random_section(3, 6, 6)
    data, _ = encode_bilevel(modes, masks, lo, hi)
    est = estimate_bits(modes, masks, lo, hi).sum()
    assert abs(est - 8 * len(data)) <= 16  # ideal length vs real coder: a few bits apart


def test_regular_masks_cost_less_than_one_bit_per_pixel():
    stripes = np.zeros((4, 4, 8, 8), np.uint8)
    stripes[..., ::2, :] = 1
    modes = np.ones((4, 4), np.uint8)
    lev = np.full((4, 4), 100)
    data, _ = encode_bilevel(modes, stripes, lev, lev + 50)
    assert 8 * len(data) < 0.5 * stripes.size


def test_paint_crops_to_plane():
    modes = np.array([[1, 0]], np.uint8)
    masks = np.ones((1, 2, 8, 8), np.uint8)
    out = paint(np.zeros((5, 12)), modes, masks, np.array([[0, 0]]), np.array([[9, 9]]))
    assert out.shape == (5, 12)
    assert np.all(out[:, :8] == 9) and np.all(out[:, 8:] == 0)


# --- RD decision ---------------------------------------------------------------------


def test_choice_respects_class_gate_and_cost():
    blocks = np.where(np.arange(64).reshape(1, 1, 8, 8) % 8 < 4, 20.0, 220.0)
    blocks = np.broadcast_to(blocks, (2, 2, 8, 8)).copy()
    classes = np.array([[BlockClass.EDGE_TEXT, BlockClass.FLAT],
                        [BlockClass.TEXTURE, BlockClass.EDGE_TEXT]], np.uint8)  # fmt: skip
    q = np.full((8, 8), 16.0)
    cfg = CodecConfig()
    expensive = choose_bilevel(
        blocks, classes, np.full((2, 2), 500.0), np.full((2, 2), 300), q, cfg
    )
    assert expensive["modes"].tolist() == [[1, 0], [0, 1]]  # only EdgeText may switch
    cheap = choose_bilevel(blocks, classes, np.zeros((2, 2)), np.full((2, 2), 2), q, cfg)
    assert not cheap["modes"].any()  # DCT is already perfect and nearly free
    gate_off = dataclasses.replace(cfg, bilevel_classes="all")
    every = choose_bilevel(
        blocks, classes, np.full((2, 2), 500.0), np.full((2, 2), 300), q, gate_off
    )
    assert every["modes"].all()


def test_lambda_formula():
    assert lagrange_lambda(np.full((8, 8), 6.0), 1.0) == pytest.approx(np.log(2) / 6 * 36)


def test_config_validation():
    with pytest.raises(ValueError):
        CodecConfig(bilevel_classes="flat").validate()
    with pytest.raises(ValueError):
        CodecConfig(bilevel_lambda_mult=0).validate()


# --- codec ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "mode", [QuantMode.FIXED, QuantMode.ADAPTIVE_NO_FILTERS, QuantMode.ACTIVITY_ONLY]
)
def test_codec_round_trip_and_flag(mode):
    rgb = _text_like()
    cfg = CodecConfig.for_experiment(mode, 50, bilevel=True, side_info_coding="auto")
    data, info = encode_image(rgb, cfg)
    parsed = parse_gu(data)
    assert parsed.header.flags & FLAG_BILEVEL
    assert info["total_bytes"] == len(data)
    out, _ = decode_gu(data, cfg)
    assert out.shape == rgb.shape
    # the decoder paints exactly the encoder's choice: bi-level blocks show 2 grey levels
    on = np.repeat(np.repeat(info["bilevel_map"].astype(bool), 8, 0), 8, 1)[
        : rgb.shape[0], : rgb.shape[1]
    ]
    if on.any():
        assert len(np.unique(out[..., 0][on])) <= 2 * int(info["bilevel_map"].sum()) + 2


def test_text_uses_bilevel_and_saves_bits():
    rgb = _text_like(seed=2, size=(64, 96))
    base = CodecConfig.for_experiment(QuantMode.FIXED, 75)
    data0, _ = encode_image(rgb, base)
    data1, info = encode_image(rgb, dataclasses.replace(base, bilevel=True))
    assert info["bilevel_map"].any()
    assert len(data1) < len(data0)


def test_bilevel_off_is_unchanged():
    rgb = _text_like(seed=3)
    cfg = CodecConfig.for_experiment(QuantMode.FIXED, 50)
    data, info = encode_image(rgb, cfg)
    assert not parse_gu(data).header.flags & FLAG_BILEVEL
    assert info["bilevel_bytes"] == 0 and not info["bilevel_map"].any()


def test_truncated_bilevel_section_raises():
    rgb = _text_like(seed=4)
    cfg = CodecConfig.for_experiment(QuantMode.FIXED, 50, bilevel=True)
    data, _ = encode_image(rgb, cfg)
    with pytest.raises(GuFormatError):
        decode_gu(data[:-1], cfg)
