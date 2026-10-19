# TODO — work split

Every source and test file starts with `# OWNER: <name>`. One file, one owner.
Edit someone else's file only after talking to them.

- **Ujjwal: encoder and spatial analysis.** Turns pixels into class maps and quantization scales, and writes the `.gu` file.
- **Gopal: frequency domain and decoder.** DCT, quantization matrices, entropy coding, parsing, reconstruction, filters.

The contract between the two sides is [lib/format.py](lib/format.py) (`.gu` layout) and
[lib/sideinfo.py](lib/sideinfo.py) (per-block class and scale). Change either only after both agree.

---

## 0. Agreed decisions (frozen 2026-10-19; change only together)

All values are fields in `CodecConfig` ([lib/config.py](lib/config.py)). The reasons are in [README.md](README.md).

- [x] **Activity-scale formula**: `scale_formula = "inverse"`, i.e. `(A + A_avg) / (2·A_avg)`.
      Flat blocks get finer quantization (0.5 at A = 0), busy blocks coarser. This matches the proposal's text,
      not its printed formula. `"literal"` is kept as an ablation.
- [x] **`A_avg`**: mean block activity of the current image, floored at `activity_eps`. Only the encoder uses it.
- [x] **Scale table**: `n_scales = 16` (4-bit index), log-spaced over `[scale_min, scale_max] = [0.5, 4.0]`.
      Side info is 2 + 4 = **6 bits per luma block**.
- [x] **EdgeText cut-off**: `edge_cutoff = 28`. Zig-zag positions 0–27 (anti-diagonals u+v ≤ 6) are scaled;
      the high frequencies keep the unscaled quality matrix.
- [x] **Class codes** = `BlockClass`: 0 Flat, 1 EdgeText, 2 Texture (3 is invalid).
- [x] **Chroma**: fixed JPEG chroma matrix × quality. No adaptation.
- [x] **Level shift**: the callers do it. `encoder/pipeline.py` subtracts `LEVEL_SHIFT` (128) before
      `dct2_blocks`; `decoder/reconstruction.py` adds it back after `idct2_blocks`. `transform.py` never shifts.
- [x] **Mode mapping**: `QuantMode.file_mode` gives the header mode and `QuantMode.post_filters` gives the filters.
      Build experiment configs with `CodecConfig.for_experiment(mode, quality)`.
- [x] **Post-filters** are decode-time switches (`cfg.deblocking`, `cfg.bilateral_texture`) and are not stored in `.gu`.
- [x] **Frozen contract**: [lib/format.py](lib/format.py), [lib/sideinfo.py](lib/sideinfo.py), `CodecConfig` field
      names, and every function signature in the scaffold. Each owner can change function bodies and default values.
- [ ] **Datasets**: Gopal collects photos, Ujjwal collects documents and screenshots. Split each into `data/calibration/`
      and `data/test/`, and record the image list (with a category per image) in `data/manifest.csv`.

---

## Ujjwal

### Encoder: spatial analysis
- [ ] [encoder/io.py](encoder/io.py): `load_image` (any format → RGB uint8; handle alpha, gray, 16-bit), `to_bmp`
- [ ] [encoder/color.py](encoder/color.py): BT.601 `rgb_to_ycbcr` / `ycbcr_to_rgb`, `lowpass_chroma` (3×3 Gaussian or box), `subsample_420`
- [ ] [encoder/blocks.py](encoder/blocks.py): `pad_to_multiple`, `crop`, `split_blocks`, `merge_blocks`
- [ ] [encoder/activity.py](encoder/activity.py): Sobel `gradient_magnitude`, `edge_map` (Canny or Otsu), `block_activity`, `block_edge_density`
- [ ] [encoder/classify.py](encoder/classify.py): `classify_blocks` into Flat / EdgeText / Texture. Document the exact comparison rules.
- [ ] [encoder/scale.py](encoder/scale.py): `reference_activity`, `activity_scale` (agreed formula), `apply_class_constraints` (Flat ≤ 1), `scale_to_index`
- [ ] [lib/sideinfo.py](lib/sideinfo.py): `scale_table`, `index_to_scale`, `pack_side_info`, `unpack_side_info`

### Encoder: file output and orchestration
- [ ] [encoder/writer.py](encoder/writer.py): `write_gu` (header, side info, planes, each with a length prefix)
- [ ] [encoder/pipeline.py](encoder/pipeline.py): `encode_image`, `encode_file`. Calls Gopal's `dct2_blocks`, `build_qmatrices`, `quantize`, `encode_plane`.

### Calibration and evaluation
- [ ] [scripts/calibrate.py](scripts/calibrate.py): feature histograms and proposed thresholds, on `data/calibration/` only
- [ ] [evaluation/ocr.py](evaluation/ocr.py): optional pytesseract, `character_error_rate`
- [ ] [evaluation/experiments.py](evaluation/experiments.py): config loading, `run_single`, `run_sweep`, run manifest (versions, parameters, image list)
- [ ] [evaluation/plots.py](evaluation/plots.py): RD curves (PSNR and SSIM vs bpp, per category), class-map overlays, crops
- [ ] [scripts/run_experiments.py](scripts/run_experiments.py): one command reproduces every result; add `configs/experiment.toml`

### Tests
`tests/test_io.py`, `test_color.py`, `test_blocks.py`, `test_activity.py`, `test_classify.py`,
`test_scale.py`, `test_sideinfo.py`, `test_writer_pipeline.py`, `test_ocr.py`

---

## Gopal

**Status: all Gopal code done (2026-10-19).** `uv run pytest` gives 142 passed, 31 skipped (Ujjwal's stub tests,
plus 5 end-to-end tests that wait for `encoder.pipeline`). Until Ujjwal's functions are implemented, the decoder is tested
through the doubles in [tests/fakes.py](tests/fakes.py) (the `fake_ujjwal` fixture). Sanity check on `skimage.data.astronaut()`
(512×512), FIXED mode: 0.82 bpp at 32.0 dB for quality 50. Pillow's libjpeg gives 0.85 bpp at 32.1 dB at the same quality.

### Shared infrastructure
- [x] [lib/config.py](lib/config.py): all fields added, `_LOW_MID_MASK` and `side_info_bits_per_block` removed, mode mapping added. `n_scales` ≤ 255 (stored as u8).
- [x] [lib/bitio.py](lib/bitio.py): `BitWriter`, `BitReader` (+ `peek`, `skip`, `bit_length`)
- [x] [lib/format.py](lib/format.py): `pack_header`, `unpack_header`, plus helpers **`plane_sizes(header)`** and **`block_grid(h, w)`**. Ujjwal's encoder should use these so the plane sizes match the decoder's.

### Frequency domain (used by Ujjwal's encoder pipeline)
- [x] [encoder/transform.py](encoder/transform.py): `dct2_blocks`, `idct2_blocks` (orthonormal), `zigzag`, `inverse_zigzag`
- [x] [encoder/quantization.py](encoder/quantization.py): `quality_scaled_matrix` (IJG formula, clipped to 1..255), `low_mid_mask`,
      `block_qmatrix`, `build_qmatrices`, `chroma_qmatrix`, `quantize`, `dequantize`. Matrix entries are rounded to integers ≥ 1.
- [x] [encoder/entropy.py](encoder/entropy.py): Annex K tables, `size_category`, `build_huffman_codes`, `rle_ac`, `encode_plane`, `decode_plane`

### Decoder
- [x] [decoder/bitstream.py](decoder/bitstream.py): `parse_gu` with validation (`GuFormatError`)
- [x] [decoder/reconstruction.py](decoder/reconstruction.py): `reconstruct_plane`, `upsample_chroma` (nearest / bilinear / cubic B-spline), `reconstruct_image`
- [x] [decoder/filters.py](decoder/filters.py): `deblock` (H.264-style, α/β thresholds), `bilateral_texture` (Texture blocks only), `texture_pixel_mask`
- [x] [decoder/pipeline.py](decoder/pipeline.py): `decode_gu`, `decode_file`. Order: deblock, then bilateral. Bilateral only runs on ADAPTIVE streams.
- [x] [decoder/output.py](decoder/output.py): `show_image` (matplotlib), `save_bmp`
- [x] [scripts/cli.py](scripts/cli.py): `tobmp`, `encode`, `decode` (`-o`, `--show`, `--deblock`, `--bilateral`, `--upsample`)

### Metrics
- [x] [evaluation/metrics.py](evaluation/metrics.py): PSNR, SSIM, bpp and blocking reviewed and tested; `side_info_fraction` implemented

### Tests
- [x] `tests/test_bitio.py`, `test_format.py`, `test_transform.py`, `test_quantization.py`, `test_entropy.py`,
      `test_bitstream.py`, `test_reconstruction.py`, `test_filters.py`, `test_end_to_end.py`, `test_metrics.py`
- [x] `tests/fakes.py` and `tests/conftest.py`: doubles for Ujjwal's functions, used by the `fake_ujjwal` fixture

### Contract notes for Ujjwal (follow these so the real encoder matches the decoder)
- `subsample_420` must keep **co-sited** samples, i.e. `low-pass(plane)[::2, ::2]`. `upsample_chroma` assumes this.
- Pad each plane **after** subsampling, to `block_grid(*plane_sizes(header)[i])`.
- Subtract `LEVEL_SHIFT` before `dct2_blocks` on every plane. Luma uses `build_qmatrices(header, class_map, scale_idx)`; chroma uses `chroma_qmatrix(quality)`.
- Quantize with `quantize()` and code each plane with `encode_plane(q, is_luma)`. Plane order: Y, Cb, Cr.
- `encode_image` must return `info["total_bytes"]` and `info["side_info_bytes"]`; the CLI prints both.
- `tests/fakes.py` contains a working reference for each of your functions the decoder uses. Use them as a cross-check for your implementations, not as code to copy.

---

## Order of work

| Week | Ujjwal | Gopal |
|---|---|---|
| 1 | io, color, blocks; activity and edge maps; first class-map plots | bitio, format, transform, fixed quantization, entropy. **Fixed-mode round trip works.** Use a temporary uniform class map until Ujjwal's classifier exists. |
| 2 | classify, scale, sideinfo, writer, encoder pipeline | bitstream parser, `build_qmatrices` for all modes, reconstruction and chroma upsampling, display, BMP output, CLI |
| 3 | **Integration:** the adaptive modes run end to end. Then calibration, OCR. | deblocking and bilateral filters, metrics, end-to-end tests |
| 4 | experiments sweep, plots, report | experiments sweep, results analysis, report |

## Rules (from AGENTS.md)
- Use `uv run pytest` and `uv run ruff check .`, and keep both passing before you push.
- Tune thresholds on `data/calibration/` only. Never tune on `data/test/`.
- Report total file bytes (header, side info and payload) for every result.
- Don't claim the `.gu` stream is a JPEG file.
