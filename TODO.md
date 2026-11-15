# TODO: work split

Every source and test file starts with `# OWNER: <name>`. One file, one owner.
Edit someone else's file only after talking to them.

- **Ujjwal: encoder and spatial analysis.** Turns pixels into class maps and quantization scales, writes the `.gu` file, runs calibration and experiments.
- **Gopal: frequency domain and decoder.** DCT, quantization matrices, entropy coding, parsing, reconstruction, filters, metrics, CLI.

**Status (2026-11-15):** All code from both owners is implemented and merged into `main`. `uv run pytest` gives
222 passed, 0 skipped, and `ruff` is clean. Not done yet: datasets and `data/manifest.csv`, calibration, the
experiment sweep, results and the report.

---

## 1. Before you start working separately

- [x] Scaffolding: every file has one owner, and each stub's docstring gives its inputs and outputs
- [x] Shared contract frozen: `lib/config.py`, `lib/format.py`, `lib/sideinfo.py` (see section 2)
- [x] Design decisions recorded (section 2 and [README.md](README.md))
- [x] `data/calibration/`, `data/test/` created; images and `results/` are git-ignored
- [x] **Ujjwal reads section 2 and agrees** (or both of you change it together now). Done 2026-11-15; proposed changes are in section 2.1.
- [x] `TODO.md` and `AGENTS.md` are listed in `.gitignore`. Delete those two lines so they are shared through git, or send them another way.
- [x] Gopal commits and pushes the scaffolding
- [x] Ujjwal clones the repo and runs `uv sync && uv run pytest`. Expected: 222 passed (done 2026-11-15: 222 passed).
- [x] Agree the workflow: two long-lived branches, `ujjwal` and `gopal`. Each person works only on their own branch, and
      changes reach `main` through PRs that the other person reviews. `ruff` and `pytest` must pass before merging.
- [ ] Datasets: Gopal collects photos, Ujjwal collects documents and screenshots. Split each into `data/calibration/` and `data/test/`,
      and list every image with its category and split in `data/manifest.csv` (columns: `path,category,split`).
      Share the images outside git.

---

## 2. Agreed decisions (frozen 2026-10-19; change only together)

Every value below is a field of `CodecConfig` in [lib/config.py](lib/config.py). The reasons are in [README.md](README.md).

| Topic | Decision |
|---|---|
| Activity-scale formula | `scale_formula = "inverse"`: `(A + A_avg) / (2·A_avg)`. Flat blocks get finer quantization (0.5 at A = 0), busy blocks coarser. This matches the proposal's text, not its printed formula, and the README records it as a deviation. `"literal"` is kept as an ablation. |
| `A_avg` | Mean block activity of the current image, floored at `activity_eps`. Only the encoder uses it. |
| Scale table | `n_scales = 16` (a 4-bit index), log-spaced over `[0.5, 4.0]`. Side info is 2 + 4 = **6 bits per luma block**. |
| Class rule | `activity <= flat_activity_max` → Flat; else `edge_density >= edge_text_edge_density_min` → EdgeText; else Texture. |
| Class codes | `BlockClass`: 0 Flat, 1 EdgeText, 2 Texture (3 is invalid). |
| Flat rule | Scale is capped at `flat_scale_cap = 1.0`, then every scale is clipped to `[scale_min, scale_max]`. |
| EdgeText rule | `edge_cutoff = 28`. Zig-zag positions 0–27 (u+v ≤ 6) are scaled; higher frequencies keep the unscaled quality matrix. |
| Activity-only mode | The class map is all Texture and the Flat cap is skipped. The side-info layout stays the same. |
| Fixed mode | No side info (its length field is 0). |
| Chroma | Fixed JPEG chroma matrix × quality, never adapted. 4:2:0 with a 3×3 Gaussian (`chroma_sigma = 1.0`). |
| Level shift | The callers do it. `encoder/pipeline.py` subtracts `LEVEL_SHIFT` (128) before `dct2_blocks`; `decoder/reconstruction.py` adds it back after `idct2_blocks`. `transform.py` never shifts. |
| Modes | `QuantMode.file_mode` gives the header mode and `QuantMode.post_filters` says whether the filters run. Build every experiment config with `CodecConfig.for_experiment(mode, quality)`. |
| Post-filters | Switched at decode time (`cfg.deblocking`, `cfg.bilateral_texture`) and not stored in `.gu`. |
| Decoder parameters | The decoder takes every codec parameter from the `.gu` header, never from its own config. |

**Frozen contract** (change only together, and bump `VERSION` in `lib/format.py` if the file layout changes):

- [lib/format.py](lib/format.py): the `.gu` header layout
- [lib/sideinfo.py](lib/sideinfo.py): the side-info bit layout
- `CodecConfig` field names
- every function signature in the scaffold

Each owner can change function bodies and default values.

### 2.1 Proposed changes (Ujjwal, 2026-11-15; need Gopal's agreement where they touch his files)

Full reasoning and the options considered are in the project status notes (D1–D11). The table in [README.md](README.md)
records these under "Decided 2026-11-15, not implemented yet".

| # | Topic | Decision | Touches |
|---|---|---|---|
| D1 | Side info | Entropy-code it (`VERSION` → 2), keep raw as an ablation, compare both. | `lib/sideinfo.py`, `lib/format.py`, decoder (**Gopal**) |
| D2 | DC prediction | Predict from the previous block's dequantized DC. Measure first (DC vs AC bits per mode); revert if it doesn't help. | `encoder/entropy.py` (**Gopal**) |
| D3 | Scale formula | Keep `inverse`. A bounded third formula is an optional ablation if time allows. | — |
| D4 | Metrics | BD-rate on RGB-PSNR and SSIM, plus Y-PSNR. State that PSNR is biased against masking. | `evaluation/metrics.py` (**Gopal**), `experiments.py` |
| D5 | Blocking metric | **Gopal decides.** The current one can't be used on text. | `evaluation/metrics.py` (**Gopal**) |
| D6 | OCR reference | Synthetic documents with known text, plus tesseract on the uncompressed image for real scans. Add `pytesseract` as an optional dependency group. | `evaluation/ocr.py`, new generator script |
| D7 | CER at matched bitrate | Interpolate CER along the RD curve. | `evaluation/experiments.py` |
| D8 | Post-filter baseline | Add a fifth arm: `fixed` + deblocking. | `evaluation/experiments.py` |
| D9 | Filter calibration | Grid search on `data/calibration/` if it fits in about a day, otherwise keep the defaults and disclose it. | `scripts/calibrate.py`, `decoder/filters.py` (**Gopal**) |
| D10 | `dev_response.txt` items | Yes to a 4:4:4 ablation. No to chroma classes and to padding luma to 16. `dev_response.txt` removed from the repo. | `evaluation/experiments.py` |
| D11 | Datasets | Per category, about 3 calibration images and 8–10 test images. Photos from Kodak; documents mostly synthetic plus a few scans; mixed from screenshots and figures. Check licences. | `data/manifest.csv` |

---

## 3. Who calls whose code

| Caller (owner) | Calls (owner) |
|---|---|
| `encoder/pipeline.py` (Ujjwal) | `dct2_blocks`, `build_qmatrices`, `chroma_qmatrix`, `quantize`, `encode_plane` (Gopal) |
| `encoder/writer.py` (Ujjwal) | `pack_header` (Gopal) |
| `lib/sideinfo.py` (Ujjwal) | `BitWriter`, `BitReader` (Gopal) |
| `decoder/reconstruction.py` (Gopal) | `ycbcr_to_rgb`, `merge_blocks`, `crop` (Ujjwal), `unpack_side_info`, `index_to_scale` (Ujjwal) |
| `encoder/quantization.py` (Gopal) | `scale_table`, `index_to_scale` (Ujjwal) |
| `evaluation/experiments.py` (Ujjwal) | `decode_gu` and the metrics (Gopal) |
| `scripts/cli.py` (Gopal) | `to_bmp`, `encode_file` (Ujjwal) |

**Write first** (the other person needs these early):

- **Ujjwal, days 1–2:** `color.py`, `blocks.py`, `lib/sideinfo.py`. They are small, and Gopal's round trip uses them.
- **Gopal, days 1–2:** `lib/bitio.py`, `lib/format.py`, `transform.py`. `sideinfo.py` and `writer.py` use them.

Until then, mock the other person's functions in your own tests, or test on a single grayscale plane.

---

## 4. Ujjwal

### Encoder: spatial analysis
- [x] [encoder/io.py](encoder/io.py): `load_image` (any format → RGB uint8; alpha composited on white, gray → 3 channels, 16-bit → 8-bit), `to_bmp`
- [x] [encoder/color.py](encoder/color.py): BT.601 `rgb_to_ycbcr` / `ycbcr_to_rgb` (exact inverses), `lowpass_chroma`, `subsample_420`
- [x] [encoder/blocks.py](encoder/blocks.py): `pad_to_multiple` (edge replication), `crop`, `split_blocks`, `merge_blocks`
- [x] [encoder/activity.py](encoder/activity.py): Sobel `gradient_magnitude`, `edge_map` (`canny` or `sobel_otsu`), `block_activity`, `block_edge_density`, `compute_block_features`
- [x] [encoder/classify.py](encoder/classify.py): `classify_blocks` (rule in section 2)
- [x] [encoder/scale.py](encoder/scale.py): `reference_activity`, `activity_scale` (both formulas), `apply_class_constraints`, `scale_to_index` (nearest in log domain)
- [x] [lib/sideinfo.py](lib/sideinfo.py): `scale_table`, `index_to_scale`, `pack_side_info`, `unpack_side_info`

### Encoder: file output and orchestration
- [x] [encoder/writer.py](encoder/writer.py): `write_gu` (header, then side info and each plane, each preceded by a u32 length)
- [x] [encoder/pipeline.py](encoder/pipeline.py): `encode_image`, `encode_file`. Return byte counts per section.

### Calibration and evaluation
- [x] [scripts/calibrate.py](scripts/calibrate.py): feature histograms and proposed thresholds, using **`data/calibration/` only**; write the result to `results/calibration.json`
- [x] [evaluation/ocr.py](evaluation/ocr.py): optional pytesseract (skip cleanly if it isn't installed), `character_error_rate`. Text images need a reference `.txt` file.
- [x] [evaluation/experiments.py](evaluation/experiments.py): `load_experiment_config`, `run_single`, `run_sweep`, run manifest (versions, parameters, image list)
- [x] [evaluation/plots.py](evaluation/plots.py): RD curves (PSNR and SSIM vs bpp, per category), class-map overlays, crops
- [x] [scripts/run_experiments.py](scripts/run_experiments.py) and `configs/experiment.toml`: one command reproduces every result (implemented; not yet run, since there is no data)

### Tests
`tests/test_io.py`, `test_color.py`, `test_blocks.py`, `test_activity.py`, `test_classify.py`,
`test_scale.py`, `test_sideinfo.py`, `test_writer_pipeline.py`, `test_ocr.py`

---

## Gopal

**Status: all Gopal code done (2026-10-19).** With Ujjwal's encoder merged, `uv run pytest` now gives 222 passed,
0 skipped (checked 2026-11-15). The doubles in [tests/fakes.py](tests/fakes.py) (the `fake_ujjwal` fixture) were written
so the decoder could be tested before the encoder existed; they now serve as a cross-check. Sanity check on `skimage.data.astronaut()`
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

## 6. Order of work

| Week | Ujjwal | Gopal |
|---|---|---|
| 1 | **color, blocks, sideinfo first**; then io, activity and edge maps, first class-map plots | **bitio, format, transform first**; then fixed quantization and entropy. The fixed-mode round trip works. |
| 2 | classify, scale, writer, encoder pipeline | bitstream parser, `build_qmatrices` for all modes, reconstruction and chroma upsampling, display, BMP output, CLI |
| 3 | **Integration together:** the adaptive modes run end to end. Then calibration and OCR. | deblocking and bilateral filters, metrics, end-to-end tests |
| 4 | experiment sweep, plots, report | experiment sweep, results analysis, report |

## 7. Rules (from AGENTS.md)
- Run `uv run pytest` and `uv run ruff check .`; both must pass before you push.
- Tune thresholds and filter parameters on `data/calibration/` only. Never tune on `data/test/`.
- Report total file bytes (header, side info and payload) for every result.
- Compare methods across a range of quality settings (RD curves), never at a single setting.
- Don't claim the `.gu` stream is a JPEG file.
- Record any deviation from the proposal in `README.md`.
