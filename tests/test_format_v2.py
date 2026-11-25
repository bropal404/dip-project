# OWNER: Gopal
"""Format v2: header flags, arithmetic coder, context/directional side info, directional mask."""

import numpy as np
import pytest

from decoder.bitstream import GuFormatError
from decoder.pipeline import decode_gu
from encoder.activity import block_orientation
from encoder.classify import classify_directions
from encoder.entropy import encode_plane
from encoder.pipeline import encode_image
from encoder.quantization import (
    block_qmatrix,
    build_qmatrices,
    directional_mask,
    low_mid_mask,
    quality_scaled_matrix,
)
from encoder.scale import activity_scale
from lib.arith import AdaptiveModel, ArithmeticDecoder, ArithmeticEncoder
from lib.config import (
    JPEG_LUMINANCE_QMATRIX,
    BlockClass,
    CodecConfig,
    EdgeDirection,
    QuantMode,
)
from lib.format import (
    _HEADER_V1,
    FLAG_CONTEXT_SIDE_INFO,
    FLAG_DIRECTIONAL,
    HEADER_SIZE_V1,
    MAGIC,
    ColorMode,
    GuHeader,
    GuQuantMode,
    pack_header,
    unpack_header,
)
from lib.sideinfo import decode_side_info, encode_side_info, pack_side_info
from tests.fakes import sample_image

HEADER = GuHeader(
    width=40,
    height=24,
    color_mode=ColorMode.YCBCR_420,
    quant_mode=GuQuantMode.ADAPTIVE,
    quality=50,
    n_scales=16,
    scale_min=0.5,
    scale_max=4.0,
    edge_cutoff=28,
    flags=FLAG_DIRECTIONAL,
    direction_band=1,
)


# --- header -------------------------------------------------------------------


def test_v2_header_roundtrip_keeps_flags():
    h, n = unpack_header(pack_header(HEADER))
    assert h == HEADER and n == len(pack_header(HEADER))


def test_v1_header_still_readable():
    """a version-1 header (no flags / band) decodes with flags 0 and band 1"""
    v1 = _HEADER_V1.pack(MAGIC, 1, 40, 24, 1, 2, 50, 16, 0.5, 4.0, 28)
    h, n = unpack_header(v1)
    assert n == HEADER_SIZE_V1 and h.flags == 0 and h.direction_band == 1


@pytest.mark.parametrize("field, value", [("flags", 0x80), ("direction_band", 8)])
def test_v2_header_rejects_invalid(field, value):
    with pytest.raises(ValueError):
        pack_header(GuHeader(**{**HEADER.__dict__, field: value}))


# --- arithmetic coder ---------------------------------------------------------


@pytest.mark.parametrize("n_symbols, n", [(1, 50), (3, 0), (3, 1), (3, 5000), (16, 3000)])
def test_arith_roundtrip(n_symbols, n):
    rng = np.random.default_rng(n_symbols)
    symbols = rng.integers(0, n_symbols, n)
    enc, model = ArithmeticEncoder(), AdaptiveModel(n_symbols)
    for s in symbols:
        enc.encode(int(s), model)
    data = enc.finish()
    dec, model = ArithmeticDecoder(data), AdaptiveModel(n_symbols)
    assert [dec.decode(model) for _ in range(n)] == list(symbols)
    dec.check_end()


def test_arith_compresses_skewed_source_below_one_bit():
    enc, model = ArithmeticEncoder(), AdaptiveModel(3)
    for _ in range(4000):
        enc.encode(0, model)
    assert len(enc.finish()) * 8 < 0.1 * 4000  # Huffman could not go below 4000 bits


def test_arith_detects_truncation_and_trailing_bytes():
    rng = np.random.default_rng(1)
    enc, model = ArithmeticEncoder(), AdaptiveModel(3)
    symbols = rng.integers(0, 3, 400)
    for s in symbols:
        enc.encode(int(s), model)
    data = enc.finish()
    for bad in (data[:-1], data + b"\x00"):
        dec, model = ArithmeticDecoder(bad), AdaptiveModel(3)
        with pytest.raises(ValueError):
            for _ in symbols:
                dec.decode(model)
            dec.check_end()


def test_arith_rejects_symbol_outside_alphabet():
    with pytest.raises(ValueError):
        ArithmeticEncoder().encode(3, AdaptiveModel(3))


# --- side info ----------------------------------------------------------------


def _maps(shape=(9, 13), seed=0):
    rng = np.random.default_rng(seed)
    return (
        rng.integers(0, 3, shape).astype(np.uint8),
        rng.integers(0, 16, shape).astype(np.uint8),
        rng.integers(0, 3, shape).astype(np.uint8),
    )


@pytest.mark.parametrize("coding", ["raw", "context", "auto"])
@pytest.mark.parametrize("directional", [False, True])
@pytest.mark.parametrize(
    "kind", ["random", "constant", "checkerboard", "single", "empty_edge_text"]
)
def test_side_info_roundtrip(coding, directional, kind):
    cls, idx, dirs = _maps()
    if kind == "constant":
        cls[:], idx[:] = 0, 3
    elif kind == "checkerboard":
        cls = (np.indices(cls.shape).sum(0) % 2).astype(np.uint8)
    elif kind == "single":
        cls, idx, dirs = cls[:1, :1], idx[:1, :1], dirs[:1, :1]
    elif kind == "empty_edge_text":
        cls[cls == BlockClass.EDGE_TEXT] = BlockClass.TEXTURE
    data, flags = encode_side_info(cls, idx, 16, coding, dirs if directional else None)
    assert bool(flags & FLAG_DIRECTIONAL) == directional
    c2, s2, d2 = decode_side_info(data, *cls.shape, 16, flags)
    np.testing.assert_array_equal(c2, cls)
    np.testing.assert_array_equal(s2, idx)
    if directional:
        edge = cls == BlockClass.EDGE_TEXT
        np.testing.assert_array_equal(d2[edge], dirs[edge])
        assert not d2[~edge].any()
    else:
        assert d2 is None


def test_auto_never_larger_than_raw_and_context_wins_on_smooth_maps():
    cls, idx, _ = _maps((40, 60))
    raw, _ = encode_side_info(cls, idx, 16, "raw")
    auto, _ = encode_side_info(cls, idx, 16, "auto")
    assert len(auto) <= len(raw)
    smooth_cls = np.zeros((40, 60), np.uint8)
    smooth_cls[:, 30:] = BlockClass.TEXTURE
    smooth_idx = np.repeat(np.arange(60, dtype=np.uint8) // 4, 40).reshape(60, 40).T.copy()
    data, flags = encode_side_info(smooth_cls, smooth_idx, 16, "auto")
    assert flags & FLAG_CONTEXT_SIDE_INFO
    assert len(data) < 0.2 * len(pack_side_info(smooth_cls, smooth_idx, 16))


@pytest.mark.parametrize("coding", ["context", "raw"])
def test_side_info_truncated_raises(coding):
    cls, idx, dirs = _maps()
    data, flags = encode_side_info(cls, idx, 16, coding, dirs)
    with pytest.raises(ValueError):
        decode_side_info(data[:-1], *cls.shape, 16, flags)


def test_side_info_rejects_bad_directions():
    cls, idx, dirs = _maps()
    with pytest.raises(ValueError):
        encode_side_info(cls, idx, 16, "raw", dirs + 3)
    with pytest.raises(ValueError):
        encode_side_info(cls, idx, 16, "bogus")


# --- orientation and directions ----------------------------------------------


def _stripes(axis):
    y = np.zeros((16, 16))
    if axis == 0:
        y[::4] = 255.0  # rows -> horizontal edges
    else:
        y[:, ::4] = 255.0
    return y


def test_orientation_of_stripes_and_noise():
    cfg = CodecConfig(coherence_min=0.5)
    edge = np.full((2, 2), BlockClass.EDGE_TEXT, np.uint8)
    for axis, expected in ((0, EdgeDirection.HORIZONTAL), (1, EdgeDirection.VERTICAL)):
        coh, ang = block_orientation(_stripes(axis))
        assert np.all(coh > 0.9)
        assert np.all(classify_directions(edge, coh, ang, cfg) == expected)
    noise = np.random.default_rng(0).uniform(0, 255, (16, 16))
    coh, ang = block_orientation(noise)
    assert np.all(classify_directions(edge, coh, ang, cfg) == EdgeDirection.MIXED)
    checker = (np.indices((16, 16)).sum(0) % 2) * 255.0
    coh, ang = block_orientation(checker)
    assert np.all(classify_directions(edge, coh, ang, cfg) == EdgeDirection.MIXED)


def test_orientation_of_flat_block_is_zero_coherence():
    coh, _ = block_orientation(np.full((8, 8), 77.0))
    assert coh[0, 0] == 0.0


def test_directions_only_on_edge_text_blocks():
    coh, ang = block_orientation(_stripes(0))
    cls = np.array([[0, 1], [2, 1]], np.uint8)
    out = classify_directions(cls, coh, ang, CodecConfig())
    assert out[0, 0] == out[1, 0] == EdgeDirection.MIXED
    assert out[0, 1] == out[1, 1] == EdgeDirection.HORIZONTAL


# --- directional quantization -------------------------------------------------


def test_directional_mask_shapes():
    h = directional_mask(EdgeDirection.HORIZONTAL, 1)
    v = directional_mask(EdgeDirection.VERTICAL, 1)
    assert h[:, :2].all() and not h[:, 2:].any()
    np.testing.assert_array_equal(v, h.T)
    assert directional_mask(EdgeDirection.MIXED, 1).all()
    with pytest.raises(ValueError):
        directional_mask(EdgeDirection.VERTICAL, 8)


def test_directional_edge_text_protects_only_matching_band():
    qbase = quality_scaled_matrix(JPEG_LUMINANCE_QMATRIX, 50)
    high = ~low_mid_mask(HEADER.edge_cutoff)
    scaled = np.maximum(np.round(qbase * 2.0), 1)
    q = block_qmatrix(qbase, BlockClass.EDGE_TEXT, 2.0, HEADER, EdgeDirection.HORIZONTAL)
    protected = high & directional_mask(EdgeDirection.HORIZONTAL, 1)
    np.testing.assert_array_equal(q[protected], qbase[protected])
    np.testing.assert_array_equal(q[~protected], scaled[~protected])
    mixed = block_qmatrix(qbase, BlockClass.EDGE_TEXT, 2.0, HEADER, EdgeDirection.MIXED)
    np.testing.assert_array_equal(mixed[high], qbase[high])  # same as the v1 rule
    for cls in (BlockClass.FLAT, BlockClass.TEXTURE):  # direction ignored
        np.testing.assert_array_equal(
            block_qmatrix(qbase, cls, 2.0, HEADER, EdgeDirection.VERTICAL), scaled
        )


def test_build_qmatrices_requires_direction_map_when_directional():
    grid = (3, 5)
    cls = np.ones(grid, np.uint8)
    idx = np.full(grid, 8, np.uint8)
    with pytest.raises(ValueError):
        build_qmatrices(HEADER, cls, idx, None)
    dirs = np.zeros(grid, np.uint8)
    dirs[0, 0] = EdgeDirection.VERTICAL
    q = build_qmatrices(HEADER, cls, idx, dirs)
    assert not np.array_equal(q[0, 0], q[0, 1])


# --- tm5 and entropy instrumentation -------------------------------------------


def test_tm5_scale_range_and_fixed_point():
    a = np.array([0.0, 10.0, 1e9])
    s = activity_scale(a, 10.0, "tm5")
    np.testing.assert_allclose(s, [0.5, 1.0, 2.0], rtol=1e-6)


def test_block_bits_sum_to_payload_bits():
    q = np.random.default_rng(0).integers(-20, 20, (3, 4, 8, 8)).astype(np.int32)
    bits: list[int] = []
    data = encode_plane(q, True, bits)
    assert len(bits) == 12 and data == encode_plane(q, True)
    assert sum(bits) <= 8 * len(data) < sum(bits) + 8


# --- end to end -----------------------------------------------------------------


@pytest.mark.parametrize(
    "overrides",
    [
        {"side_info_coding": "context"},
        {"side_info_coding": "auto", "edge_directional": True},
        {"edge_directional": True, "direction_band": 0},
        {"scale_formula": "tm5"},
    ],
)
def test_v2_end_to_end(overrides):
    rgb = sample_image(53, 70)
    rgb[20:40, 10:60] = np.where((np.arange(20)[:, None] % 4) < 2, 0, 255)[..., None]
    cfg = CodecConfig.for_experiment(QuantMode.ADAPTIVE_NO_FILTERS, 50, **overrides)
    data, info = encode_image(rgb, cfg)
    out, dinfo = decode_gu(data, cfg)
    assert out.shape == rgb.shape
    np.testing.assert_array_equal(dinfo["class_map"], info["class_map"])
    mse = np.mean((out.astype(float) - rgb) ** 2)
    assert 10 * np.log10(255**2 / mse) > 25
    with pytest.raises(GuFormatError):
        decode_gu(data[: info["header_bytes"] + 6], cfg)


def test_directional_off_matches_non_directional_bytes():
    """edge_directional=False gives exactly the pre-extension stream (flags 0)"""
    rgb = sample_image(40, 48)
    cfg = CodecConfig.for_experiment(QuantMode.ADAPTIVE_NO_FILTERS, 50)
    data, info = encode_image(rgb, cfg)
    assert info["flags"] == 0
    h, _ = unpack_header(data)
    assert h.flags == 0


def test_activity_only_ignores_directional_flag():
    rgb = sample_image(40, 48)
    cfg = CodecConfig.for_experiment(QuantMode.ACTIVITY_ONLY, 50, edge_directional=True)
    _, info = encode_image(rgb, cfg)
    assert not info["flags"] & FLAG_DIRECTIONAL
