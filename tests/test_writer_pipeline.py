# OWNER: Ujjwal
"""Tests for encoder.writer and encoder.pipeline.

Gopal's modules (header packing, DCT, quantization, entropy coding) may not be implemented
yet, so the unit tests replace them with small fakes via monkeypatch. The last test runs the
real chain and skips while any of Gopal's functions is still a stub.
"""

import struct

import numpy as np
import pytest

import encoder.pipeline as pipeline
import encoder.writer as writer
from encoder.io import load_image
from lib.config import BlockClass, CodecConfig, QuantMode
from lib.format import ColorMode, GuHeader, GuQuantMode
from lib.sideinfo import unpack_side_info

FAKE_HEADER_LEN = 4


def _fake_pack_header(header):
    return b"HDR" + bytes([header.quality])


def _install_fakes(monkeypatch, dct_inputs=None):
    def dct(blocks):
        if dct_inputs is not None:
            dct_inputs.append(np.array(blocks))
        return np.asarray(blocks, dtype=np.float64)

    def build_qmatrices(header, class_map, scale_idx, direction_map=None):
        nby, nbx = -(-header.height // 8), -(-header.width // 8)
        if header.quant_mode == GuQuantMode.FIXED:
            assert class_map is None and scale_idx is None
        else:
            assert class_map.shape == scale_idx.shape == (nby, nbx)
        return np.ones((nby, nbx, 8, 8))

    def encode_plane(q, is_luma, block_bits=None):
        if block_bits is not None:
            block_bits.extend([8] * (q.shape[0] * q.shape[1]))
        return (b"L" if is_luma else b"C") + bytes(q.shape[0] * q.shape[1])

    monkeypatch.setattr(writer, "pack_header", _fake_pack_header)
    monkeypatch.setattr(pipeline, "pack_header", _fake_pack_header)
    monkeypatch.setattr(pipeline, "dct2_blocks", dct)
    monkeypatch.setattr(pipeline, "build_qmatrices", build_qmatrices)
    monkeypatch.setattr(pipeline, "chroma_qmatrix", lambda quality: np.ones((8, 8)))
    monkeypatch.setattr(pipeline, "quantize", lambda c, q: np.rint(c / q).astype(np.int32))
    monkeypatch.setattr(pipeline, "encode_plane", encode_plane)


def _image(h=21, w=30, seed=0):
    rng = np.random.default_rng(seed)
    rgb = np.zeros((h, w, 3), dtype=np.uint8)
    rgb[:, w // 2 :] = 255  # a strong edge
    rgb[: h // 3] = rng.integers(0, 256, (h // 3, w, 3), dtype=np.uint8)  # a noisy band
    return rgb


def _sections(data):
    """Split fake-header .gu bytes into (side_info, [payloads])."""
    pos = FAKE_HEADER_LEN
    out = []
    while pos < len(data):
        (n,) = struct.unpack(">I", data[pos : pos + 4])
        out.append(data[pos + 4 : pos + 4 + n])
        pos += 4 + n
    assert pos == len(data)
    return out[0], out[1:]


def _header(**kw):
    base = dict(
        width=8, height=8, color_mode=ColorMode.YCBCR_420, quant_mode=GuQuantMode.ADAPTIVE,
        quality=50, n_scales=16, scale_min=0.5, scale_max=4.0, edge_cutoff=28,
    )  # fmt: skip
    return GuHeader(**{**base, **kw})


def test_write_gu_layout(monkeypatch):
    """header + u32-prefixed side info + u32-prefixed planes"""
    monkeypatch.setattr(writer, "pack_header", _fake_pack_header)
    data = writer.write_gu(_header(), b"ab", [b"Y", b"Cb", b"Cr"])
    assert data == b"HDR2" + b"\0\0\0\2ab" + b"\0\0\0\1Y" + b"\0\0\0\2Cb" + b"\0\0\0\2Cr"


def test_write_gu_validates(monkeypatch):
    """plane count must match the colour mode; FIXED carries no side info"""
    monkeypatch.setattr(writer, "pack_header", _fake_pack_header)
    with pytest.raises(ValueError):
        writer.write_gu(_header(), b"", [b"Y"])
    with pytest.raises(ValueError):
        writer.write_gu(_header(color_mode=ColorMode.GRAY), b"", [b"Y", b"C", b"C"])
    with pytest.raises(ValueError):
        writer.write_gu(_header(quant_mode=GuQuantMode.FIXED), b"x", [b"Y", b"C", b"C"])
    assert writer.write_gu(_header(color_mode=ColorMode.GRAY), b"", [b"Y"])


@pytest.mark.parametrize("mode", list(QuantMode))
def test_encode_returns_sizes(monkeypatch, mode):
    """info total_bytes == header + side info + payload sizes"""
    _install_fakes(monkeypatch)
    data, info = pipeline.encode_image(_image(), CodecConfig(quant_mode=mode))
    assert info["total_bytes"] == len(data)
    assert info["header_bytes"] == FAKE_HEADER_LEN
    assert info["total_bytes"] == (
        info["header_bytes"] + info["side_info_bytes"] + info["payload_bytes"]
    )
    assert info["class_map"].shape == info["scale_idx"].shape == (3, 4)


def test_fixed_mode_no_side_info(monkeypatch):
    """FIXED mode writes side-info length 0"""
    _install_fakes(monkeypatch)
    data, info = pipeline.encode_image(_image(), CodecConfig(quant_mode=QuantMode.FIXED))
    side, planes = _sections(data)
    assert side == b"" and info["side_info_bytes"] == 4
    assert len(planes) == 3


def test_adaptive_side_info_roundtrip(monkeypatch):
    """side info in the file decodes back to the info class_map / scale_idx"""
    _install_fakes(monkeypatch)
    cfg = CodecConfig(quant_mode=QuantMode.ADAPTIVE_NO_FILTERS)
    data, info = pipeline.encode_image(_image(), cfg)
    side, _ = _sections(data)
    assert len(side) == -(-12 * 6 // 8)  # 12 blocks x 6 bits
    c, s = unpack_side_info(side, 3, 4, cfg.n_scales)
    assert np.array_equal(c, info["class_map"]) and np.array_equal(s, info["scale_idx"])
    assert set(np.unique(c)) <= {int(b) for b in BlockClass}


def test_activity_only_writes_all_texture_classes(monkeypatch):
    """ACTIVITY_ONLY keeps the layout but every class is TEXTURE"""
    _install_fakes(monkeypatch)
    _, info = pipeline.encode_image(_image(), CodecConfig(quant_mode=QuantMode.ACTIVITY_ONLY))
    assert (info["class_map"] == BlockClass.TEXTURE).all()


def test_flat_image_gets_fine_scale_and_flat_class(monkeypatch):
    """a constant image is all FLAT with the finest scale index"""
    _install_fakes(monkeypatch)
    rgb = np.full((16, 16, 3), 120, dtype=np.uint8)
    _, info = pipeline.encode_image(rgb, CodecConfig())
    assert (info["class_map"] == BlockClass.FLAT).all()
    assert (info["scale_idx"] == 0).all()


def test_level_shift_applied_before_dct(monkeypatch):
    """every plane is shifted by -128 before dct2_blocks (luma, Cb, Cr)"""
    inputs = []
    _install_fakes(monkeypatch, inputs)
    rgb = np.full((8, 8, 3), 200, dtype=np.uint8)  # grey: Y=200, Cb=Cr=128
    pipeline.encode_image(rgb, CodecConfig())
    assert len(inputs) == 3
    assert np.allclose(inputs[0], 200 - 128)
    assert np.allclose(inputs[1], 0) and np.allclose(inputs[2], 0)


def test_chroma_subsampling_halves_chroma_blocks(monkeypatch):
    """4:2:0 -> chroma planes use ceil(ceil(H/2)/8) x ceil(ceil(W/2)/8) blocks; 4:4:4 keeps full"""
    inputs = []
    _install_fakes(monkeypatch, inputs)
    pipeline.encode_image(_image(40, 40), CodecConfig(chroma_subsample=True))
    assert [a.shape[:2] for a in inputs] == [(5, 5), (3, 3), (3, 3)]
    inputs.clear()
    pipeline.encode_image(_image(40, 40), CodecConfig(chroma_subsample=False))
    assert [a.shape[:2] for a in inputs] == [(5, 5)] * 3


def test_deterministic(monkeypatch):
    """encoding the same image twice gives identical bytes"""
    _install_fakes(monkeypatch)
    a, _ = pipeline.encode_image(_image(), CodecConfig())
    b, _ = pipeline.encode_image(_image(), CodecConfig())
    assert a == b


def test_rejects_bad_input(monkeypatch):
    """non-uint8 or wrongly shaped images raise ValueError"""
    _install_fakes(monkeypatch)
    with pytest.raises(ValueError):
        pipeline.encode_image(np.zeros((8, 8, 3), dtype=np.float64), CodecConfig())
    with pytest.raises(ValueError):
        pipeline.encode_image(np.zeros((8, 8), dtype=np.uint8), CodecConfig())


def test_encode_file_writes_gu(monkeypatch, tmp_path):
    """encode_file reads any image and writes the .gu bytes"""
    from PIL import Image

    _install_fakes(monkeypatch)
    Image.fromarray(_image()).save(tmp_path / "in.png")
    info = pipeline.encode_file(tmp_path / "in.png", tmp_path / "sub" / "out.gu", CodecConfig())
    assert (tmp_path / "sub" / "out.gu").stat().st_size == info["total_bytes"]
    assert load_image(tmp_path / "in.png").shape == (21, 30, 3)


def test_real_gopal_modules_if_available():
    """with Gopal's real modules, all modes encode and FIXED omits side info"""
    sizes = {}
    for mode in QuantMode:
        try:
            _, info = pipeline.encode_image(_image(), CodecConfig(quant_mode=mode))
        except NotImplementedError:
            pytest.skip("Gopal's modules are not implemented yet")
        sizes[mode] = info
    assert sizes[QuantMode.FIXED]["side_info_bytes"] == 4
    assert sizes[QuantMode.ADAPTIVE_NO_FILTERS]["side_info_bytes"] > 4
