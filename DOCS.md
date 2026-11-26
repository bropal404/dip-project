# Documentation: Adaptive DCT Codec (`.gu`)

This is the reference for the CLI, the `.gu` file format, the codec pipeline, configuration and testing.
For the work split and status, see `TODO.md`. For the project summary and the deviations from the
proposal, see [README.md](README.md).

> **Status (2026-11-25).** Encoder, decoder, CLI and evaluation are implemented and tested end to end.
> Branch `extensions-gopal` adds format v2 (context-coded side info, direction-aware EdgeText mask),
> rate control (`--target-bpp`), extended metrics and statistics, and an interactive demo.
> See [plan.md](plan.md) and the report in [report/report.md](report/report.md).

---

## 1. Quick start

```bash
uv sync                      # install dependencies (Python ≥ 3.12)
uv run pytest                # run tests
uv run ruff check .          # lint

uv run python -m scripts.cli tobmp  photo.png photo.bmp
uv run python -m scripts.cli encode photo.png photo.gu --quality 50 --mode adaptive
uv run python -m scripts.cli encode photo.png photo.gu --target-bpp 0.5 --side-info auto --directional
uv run python -m scripts.cli decode photo.gu -o photo_out.bmp
uv run python -m scripts.cli decode photo.gu --show --deblock --bilateral
uv run python -m scripts.cli compare photo.bmp photo_out.bmp -o diff.png
```

---

## 2. CLI reference

Entry point: [scripts/cli.py](scripts/cli.py). Run it as `uv run python -m scripts.cli <command> ...`.
`--help` works on every command.

### `tobmp`: standardize an input image

```
tobmp SRC DST
```

| Argument | Meaning |
|---|---|
| `SRC` | Any image Pillow can read (PNG, JPEG, TIFF, BMP, ...), or a camera RAW file (see below) |
| `DST` | Output path for a 24-bit RGB `.bmp` file |

Alpha is composited onto white, grayscale is copied into all three channels, and 16-bit images are scaled down to 8 bits.
You don't need this step before `encode`, which accepts any of these formats directly. It exists so that every experiment
can start from the same standardized files.

**Camera RAW** (`.dng .cr2 .cr3 .nef .nrw .arw .orf .rw2 .raf .pef .srw`) is demosaiced with
[rawpy](https://pypi.org/project/rawpy/) using the camera white balance, giving 8-bit sRGB. rawpy is an optional extra:
install it with `uv sync --extra raw`. Without it, RAW input stops with an error that says so. `encode` reads RAW directly too.
This path is covered by tests with a faked rawpy only; try it on one of your own RAW files before relying on it.

### `encode`: image → `.gu`

```
encode SRC DST [--quality Q | --target-bpp B] [--mode {fixed,activity_only,adaptive}]
               [--side-info {raw,context,auto}] [--directional]
               [--scale-formula {inverse,literal,tm5}]
```

| Option | Default | Meaning |
|---|---|---|
| `SRC` | — | Input image (any Pillow-readable format) |
| `DST` | — | Output `.gu` file |
| `--quality` | `50` | IJG quality, 1–100. Scales both the luma and chroma base matrices. |
| `--target-bpp` | — | Rate control: the highest quality whose **total** file size is ≤ B bits per pixel ([encoder/ratecontrol.py](encoder/ratecontrol.py)). Cannot be combined with `--quality`. Fails if even quality 1 is above B. |
| `--mode` | `adaptive` | `fixed`: standard JPEG matrices with no adaptation. `activity_only`: per-block scale from activity, ignoring class. `adaptive`: per-block scale plus the class rules. |
| `--side-info` | `raw` | `raw`: fixed-width fields. `context`: adaptive arithmetic coding with neighbour contexts. `auto`: code both, keep the smaller. |
| `--directional` | off | Direction-aware EdgeText mask (adaptive mode only). |
| `--scale-formula` | `inverse` | `inverse` (default), `literal` (proposal as printed), `tm5` (MPEG-2 TM5). |

Prints a line like:

```
photo.png -> photo.gu: 512x512, 26954 bytes, 0.823 bpp, side info 1.5%
```

The byte count is the size of the **whole file**: header, side info and coefficients.

### `decode`: `.gu` → image

```
decode SRC [-o OUT.bmp] [--show] [--deblock] [--bilateral] [--upsample {nearest,bilinear,bicubic}]
```

| Option | Default | Meaning |
|---|---|---|
| `SRC` | — | Input `.gu` file |
| `-o`, `--output` | — | Write the decoded image as a 24-bit BMP |
| `--show` | off | Display the image in a matplotlib window |
| `--deblock` | off | Apply the 8×8 boundary deblocking filter |
| `--bilateral` | off | Apply the bilateral filter to Texture blocks only. Runs only on `adaptive` files; otherwise a note is printed and the filter is skipped. |
| `--upsample` | `bilinear` | How chroma is interpolated back to full size |

You must give at least one of `-o` and `--show`. The filters are chosen when you decode, so the same `.gu` file can be
decoded with and without them.

Prints a line like:

```
decoded photo.gu: 512x512, mode ADAPTIVE, quality 50, deblock=True, bilateral=True, 0.09s
```

### `compare`: visualize the difference between two images

```
compare ORIGINAL PROCESSED [-o OUT.bmp|OUT.png] [--show] [--max-diff N]
```

| Option | Default | Meaning |
|---|---|---|
| `ORIGINAL`, `PROCESSED` | — | Two images of the same size (any readable format, typically BMP) |
| `-o`, `--output` | — | Write the visualization (`.bmp` or `.png`) |
| `--show` | off | Display with matplotlib |
| `--max-diff` | largest difference in the pair | Difference (1–765) that maps to full red. Use a fixed value, e.g. `765`, to put several pairs on one scale. |

For each pixel it computes the Manhattan distance `|ΔR| + |ΔG| + |ΔB|` (0–765). The original is converted to grayscale
(BT.601 luma) and blended toward pure red in proportion to that difference, so unchanged pixels stay gray and larger
changes are redder. At least one of `-o` and `--show` is required; differing sizes give an error (exit code 1).
It also prints the share of changed pixels, mean and max difference, and PSNR. Code: [evaluation/compare.py](evaluation/compare.py).

### Exit codes

| Code | Meaning |
|---|---|
| 0 | Success |
| 1 | User or data error: missing file, invalid argument, an unreadable image or RAW file, differing image sizes in `compare`, or a malformed or truncated `.gu` file. The message is printed to stderr as `error: ...`. |
| 2 | A pipeline step is not implemented yet, or argparse rejected the arguments |

### The four experiment configurations

How the four baseline and ablation configurations map to CLI flags:

| Configuration | `encode --mode` | `decode` flags |
|---|---|---|
| Fixed quantization | `fixed` | — |
| Activity-only | `activity_only` | — |
| Adaptive, no post-processing | `adaptive` | — |
| Full pipeline | `adaptive` | `--deblock --bilateral` |

---

## 3. The `.gu` file format (version 2)

Defined in [lib/format.py](lib/format.py), which is the frozen contract between the encoder and the decoder.
`.gu` is a **custom container**. Its coefficients use JPEG's entropy-coding scheme, but it is **not** a JPEG/JFIF file
and no standard viewer can open it.

### 3.1 Layout

All multi-byte integers are big-endian.

```
+--------------------+  28 bytes (26 in version 1)
| HEADER             |
+--------------------+
| u32 side_len       |
| side_len bytes     |  SIDE INFO   (0 bytes in FIXED mode)
+--------------------+
| u32 len | Y data   |
| u32 len | Cb data  |  PAYLOAD     (Y only for GRAY)
| u32 len | Cr data  |
+--------------------+
| u32 len | bilevel  |  BILEVEL     (only when FLAG_BILEVEL is set)
+--------------------+  end of file (no trailing bytes allowed)
```

### 3.2 Header (28 bytes)

| Offset | Size | Field | Values |
|---|---|---|---|
| 0 | 4 | `magic` | `b"GU01"` |
| 4 | 1 | `version` | `2` (writers); readers accept `1` and `2` |
| 5 | 4 | `width` | Original width in pixels, before padding (≥ 1) |
| 9 | 4 | `height` | Original height in pixels, before padding (≥ 1) |
| 13 | 1 | `color_mode` | `0` GRAY, `1` YCbCr 4:2:0, `2` YCbCr 4:4:4 |
| 14 | 1 | `quant_mode` | `0` FIXED, `1` ACTIVITY_ONLY, `2` ADAPTIVE |
| 15 | 1 | `quality` | 1–100 |
| 16 | 1 | `n_scales` | Size of the scale table, 2–255 |
| 17 | 4 | `scale_min` | f32, > 0 |
| 21 | 4 | `scale_max` | f32, ≥ `scale_min` |
| 25 | 1 | `edge_cutoff` | Zig-zag index, 0–64, where EdgeText scaling stops |
| 26 | 1 | `flags` | v2 only. bit0 `FLAG_CONTEXT_SIDE_INFO`, bit1 `FLAG_DIRECTIONAL`, bit2 `FLAG_BILEVEL`; other bits must be 0 |
| 27 | 1 | `direction_band` | v2 only. 0–7: DCT rows/columns kept unscaled by directional EdgeText blocks |

A version-1 file (26-byte header) is still decoded, with `flags = 0` and `direction_band = 1`.

The decoder takes **every** codec parameter from this header, never from its own configuration.
Use values that f32 represents exactly, such as `0.5` and `4.0`, so the encoder and decoder build the same scale table.

### 3.3 Planes

`lib.format.plane_sizes(header)` gives each plane's unpadded size, in payload order:

| `color_mode` | Planes |
|---|---|
| GRAY | Y `(H, W)` |
| YCbCr 4:2:0 | Y `(H, W)`, Cb and Cr `(⌈H/2⌉, ⌈W/2⌉)` |
| YCbCr 4:4:4 | Y, Cb, Cr all `(H, W)` |

Each plane is padded to a multiple of 8 by repeating its edge pixels, and coded as a grid of
`lib.format.block_grid(h, w) = (⌈h/8⌉, ⌈w/8⌉)` blocks in raster order. Chroma subsampling keeps every second pixel
(`plane[::2, ::2]` after the low-pass filter), and the decoder's upsampling assumes this.

### 3.4 Side info

Defined in [lib/sideinfo.py](lib/sideinfo.py). There is one entry per **luma** block, in raster order, packed MSB-first:

| Bits | Field |
|---|---|
| 2 | Class: `0` Flat, `1` EdgeText, `2` Texture (`3` is invalid) |
| ⌈log₂ `n_scales`⌉ | Scale index into the table |

With the defaults (`n_scales = 16`), that is 6 bits per block. The last byte is padded with 1-bits.
In ACTIVITY_ONLY mode the class field is still written, with every block marked Texture, so the layout stays the same.

**Scale table:** `n_scales` values spaced logarithmically from `scale_min` to `scale_max`. A block's scale is
`table[scale_idx]`.

**Directions (`FLAG_DIRECTIONAL`, raw coding):** after the class/scale bytes, a second byte-aligned run holds
2 bits per **EdgeText** block in raster order: `0` MIXED, `1` HORIZONTAL edges, `2` VERTICAL edges (`3` invalid),
padded with 1-bits. The decoder reads the classes first, so it knows how many directions follow.

**Context coding (`FLAG_CONTEXT_SIDE_INFO`):** all fields are coded with the integer adaptive arithmetic coder in
[lib/arith.py](lib/arith.py) (Witten–Neal–Cleary, 32-bit, counts start at 1, +24 per symbol, halved above 2¹⁶).
Per block, in raster order:

| Field | Model context |
|---|---|
| class | (left class, top class): 9 contexts; a missing neighbour counts as Flat |
| scale index | coded as `(idx − MED(left, top, top-left)) mod n_scales` (JPEG-LS median predictor); context = this block's class |
| direction (EdgeText only, if directional) | the previous EdgeText block's direction |

No tables are transmitted. The decoder checks that the section is exactly `⌈(shifts + 2)/8⌉` bytes, which detects
truncation and trailing bytes. Arithmetic coding is used instead of Huffman because the class alphabet has only
3 symbols, and Huffman cannot spend less than 1 bit per symbol. With `--side-info auto` the encoder keeps whichever
coding is smaller, so it is never worse than raw.

### 3.5 Entropy-coded plane payload

Implemented in [encoder/entropy.py](encoder/entropy.py). It follows JPEG baseline coding of quantized
coefficients:

- **DC:** the difference from the previous block's DC, in raster order (the predictor starts at 0 for each plane).
  This is coded as a Huffman code for the size category (0–11), followed by that many amplitude bits.
- **AC:** coefficients 1–63 in zig-zag order, as `(run, size)` symbols plus amplitude bits.
  `ZRL` (`0xF0`) stands for 16 zeros; `EOB` (`0x00`) ends the block early. EOB is omitted when the last coefficient is non-zero.
- **Amplitude bits:** negative values are written in one's complement, as in JPEG.
- **Huffman tables:** the standard JPEG Annex K tables. Luma DC/AC tables code Y; chroma DC/AC tables code Cb and Cr. The tables are not stored in the file.
- **Range:** DC differences up to ±2047 and AC values up to ±1023. Larger values raise `ValueError` when encoding.
- **Padding:** the final byte is padded with 1-bits. There is no `0xFF00` byte stuffing, because section lengths are explicit.

### 3.5a Bi-level section (`FLAG_BILEVEL`)

Implemented in [lib/bilevel.py](lib/bilevel.py) and written after the planes. It is a single arithmetic-coded stream
(same coder as the side info), visiting luma blocks in raster order:

- **mode** (every block): 1 binary symbol. Its context is the number of bi-level neighbours (left, top): 0, 1 or 2.
- **if mode = 1:**
  - `lo` and `hi`, two 8-bit levels, each with its own adaptive 256-symbol model.
  - The **mask**: 64 binary symbols in raster order. Each is coded with a JBIG-style context made of 10 causal neighbours
    (two pixels to the left, five in the row above, three in the row two above). Pixels not yet coded, outside the image,
    or in non-bi-level blocks count as 0.

The decoder reconstructs the block as `hi` where the mask is 1 and `lo` elsewhere, replacing the luma decoded from DCT.
In the luma payload, a bi-level block keeps only its DC coefficient (so DC prediction is unchanged) and an EOB.

### 3.6 Validation

`decoder.bitstream.parse_gu` and `decoder.reconstruction.reconstruct_image` raise `GuFormatError`, a subclass of
`ValueError`, for any of these:

- bad magic, an unsupported version, or invalid header fields or enum values
- any truncated section
- the wrong number of planes for the colour mode
- side info present in a FIXED file, or missing in an adaptive one
- trailing bytes after the last plane
- invalid Huffman codes, runs that go past the end of a block, extra trailing bits, or padding that is not all ones
- unknown header flags, a side-info section of the wrong length for its coding, or invalid direction codes

---

## 4. Pipeline

### 4.1 Encoder ([encoder/pipeline.py](encoder/pipeline.py))

```
load_image ─► rgb_to_ycbcr ─► lowpass_chroma + subsample_420 (Cb, Cr)
          ─► pad_to_multiple ─► split_blocks
luma only: gradient_magnitude / edge_map ─► block_activity / block_edge_density
          ─► classify_blocks ─► activity_scale ─► apply_class_constraints ─► scale_to_index
every plane: − LEVEL_SHIFT (128) ─► dct2_blocks ─► quantize(build_qmatrices | chroma_qmatrix)
          ─► encode_plane ─► write_gu (header + side info + planes)
```

### 4.2 Decoder ([decoder/pipeline.py](decoder/pipeline.py))

```
parse_gu ─► unpack_side_info ─► build_qmatrices (luma) / chroma_qmatrix
        ─► decode_plane ─► dequantize ─► idct2_blocks ─► + LEVEL_SHIFT ─► merge_blocks ─► crop
        ─► upsample_chroma ─► ycbcr_to_rgb
        ─► [deblock] ─► [bilateral_texture]  (Texture blocks only, ADAPTIVE only)
        ─► clip to 0..255, round ─► uint8 RGB
```

### 4.3 Block analysis (encoder, luma only)

| Quantity | Definition |
|---|---|
| Gradient activity `A(B)` | Mean Sobel gradient magnitude `√(Gx² + Gy²)` over the block's 64 pixels |
| Edge density `E(B)` | Fraction of the block's pixels marked as edges (`canny` or `sobel_otsu`) |
| `A_avg` | Mean of `A(B)` over the image, at least `activity_eps` |
| Class | `A ≤ flat_activity_max` → Flat; else `E ≥ edge_text_edge_density_min` → EdgeText; else Texture |
| Scale (`inverse`, the default) | `(A + A_avg) / (2·A_avg)`: 0.5 at A = 0, 1 at A = A_avg |
| Scale (`literal`) | `2·A_avg / (A + A_avg)`: the proposal's printed formula, kept as an ablation |
| Scale (`tm5`) | `(2A + A_avg) / (A + 2·A_avg)`: MPEG-2 Test Model 5 normalized activity, range (0.5, 2); the prior-work baseline |
| Orientation | Per-block structure tensor `J = Σ[Gx², GxGy; GxGy, Gy²]`; coherence `√((Jxx−Jyy)² + 4Jxy²)/(Jxx+Jyy)`; gradient angle `θ = ½·atan2(2Jxy, Jxx−Jyy)` |
| Direction (EdgeText only) | coherence `< coherence_min` → MIXED; `|θ| ≥ 90° − direction_angle_max` → HORIZONTAL edges; `|θ| ≤ direction_angle_max` → VERTICAL edges; else (diagonal) MIXED |
| Constraints | Flat blocks: scale ≤ `flat_scale_cap`. Then every scale is clipped to `[scale_min, scale_max]` and mapped to the nearest table index (in log domain). |

### 4.4 Quantization ([encoder/quantization.py](encoder/quantization.py))

**Base matrices.** The standard JPEG luma and chroma tables, scaled by the IJG quality rule:
`s = 5000/q` if `q < 50`, else `200 − 2q`. Each entry becomes `⌊(base · s + 50) / 100⌋`, clipped to 1–255.
At quality 50 the base matrices are unchanged.

**Per-block luma matrix:**

| File mode | Flat | EdgeText | Texture |
|---|---|---|---|
| FIXED | `Q` | `Q` | `Q` |
| ACTIVITY_ONLY | `Q·s` | `Q·s` | `Q·s` |
| ADAPTIVE | `Q·s` | `Q·s` on zig-zag positions `< edge_cutoff`; `Q` on the rest | `Q·s` |

Here `Q` is the quality-scaled base matrix and `s` is the block's scale. Every entry is rounded to an integer ≥ 1.
With `edge_cutoff = 28`, the scaled region is exactly the anti-diagonals with `u + v ≤ 6`.

**Directional EdgeText (`FLAG_DIRECTIONAL`).** Low/mid frequencies are scaled as above. Of the high frequencies,
only those matching the block's direction keep `Q`; all others get `Q·s`:

| Direction | High-frequency coefficients `(u, v)` that keep `Q` |
|---|---|
| HORIZONTAL edges (intensity varies along y) | `v ≤ direction_band` (DCT columns 0..band: vertical frequencies) |
| VERTICAL edges (intensity varies along x) | `u ≤ direction_band` (DCT rows 0..band) |
| MIXED | all (identical to the non-directional rule) |

`results/figures/dct_directional_masks.png` shows the three masks over the DCT basis images.
Chroma always uses the quality-scaled chroma matrix, with no adaptation.

Quantization is `round(coeff / q)` and dequantization is `level × q`.

### 4.4a Bi-level text blocks ([encoder/bilevel.py](encoder/bilevel.py))

Optional (`bilevel = true`). Works with every quantization mode.

1. **Fit:** a 2-level Lloyd-Max quantizer of each block's luma values, which is the same as 2-means clustering.
   The threshold is set halfway between `lo` and `hi`; `lo` and `hi` are then set to the means of the two groups.
   This runs for 4 iterations.
2. **Rate estimate:** the bi-level section is "dry-run" coded, with every candidate block bi-level, using the same
   context models. It measures ideal code lengths and writes nothing. 6 bits are added for the DC and EOB that
   remain in the payload.
3. **Decision:** a block becomes bi-level if `SSE_bl + λ·R_bl < SSE_dct + λ·R_dct`. Here SSE_dct and R_dct are the
   block's squared error and Huffman bits under normal coding, and `λ = bilevel_lambda_mult · (ln 2 / 6) · median(Q)²`.
   This comes from the high-rate slope of a uniform quantizer (`D = Q²/12`, `dD/dR = −2 ln2 · D`).
4. **Gate:** only **EdgeText** blocks may switch (`bilevel_classes = "edge"`). Setting `"all"` is the ablation.

The deblocking filter is not told about bi-level blocks. The bi-level configurations are evaluated without post-filters.

### 4.5 Post-processing ([decoder/filters.py](decoder/filters.py))

**Deblocking.** Each 8×8 boundary has pixels `p1 p0 | q0 q1` on either side. A boundary is filtered only when all
three of these hold:

- `|p0 − q0| < deblock_alpha`: a small step, likely a quantization artifact rather than a real edge
- `|p1 − p0| < deblock_beta`
- `|q1 − q0| < deblock_beta`

The last two mean both sides are locally smooth. When a boundary is filtered:

```
delta = (4(q0 − p0) + (p1 − q1)) / 8
p0 += delta     q0 −= delta     p1 += delta/2     q1 −= delta/2
```

This turns a step into a smooth monotone ramp. Vertical boundaries are filtered first, then horizontal ones.
No side information is needed.

**Bilateral filter.** Each output pixel is a weighted average of its `bilateral_window × bilateral_window`
neighbours. Each neighbour's weight is `exp(−d²/2σs²) · exp(−‖ΔI‖²/2σr²)`, where `d` is the distance to the
neighbour, `ΔI` is the colour difference across all channels, and `σs`, `σr` are `bilateral_sigma_spatial` and
`bilateral_sigma_range`. Only pixels in Texture blocks are replaced; Flat and EdgeText pixels are left exactly as
they were.

---

## 5. Configuration reference

All parameters live in `CodecConfig` in [lib/config.py](lib/config.py). **[header]** marks fields that are written into
the `.gu` file, so the decoder reads them from the file, not from its own config. Call `cfg.validate()` after changing
any field.

| Field | Default | Used by | Meaning |
|---|---|---|---|
| `quant_mode` | `ADAPTIVE_NO_FILTERS` | both | One of the 4 experiment configs. Written as `quant_mode.file_mode` **[header]** |
| `quality` | `50` | both | IJG quality, 1–100 **[header]** |
| `chroma_subsample` | `True` | encoder | `True` → 4:2:0, `False` → 4:4:4 **[header]** |
| `chroma_kernel` | `"gaussian"` | encoder | Chroma low-pass kernel: `"gaussian"` or `"box"` (3×3) |
| `chroma_sigma` | `1.0` | encoder | Gaussian sigma of that kernel |
| `edge_detector` | `"canny"` | encoder | `"canny"` or `"sobel_otsu"` |
| `canny_sigma` | `1.0` | encoder | Canny smoothing sigma |
| `canny_low`, `canny_high` | `None` | encoder | Canny thresholds (`None` uses the scikit-image defaults) |
| `flat_activity_max` | `8.0` | encoder | Activity at or below this means Flat. Calibrated value used in all reported results: **38.868** (`configs/experiment.toml`) |
| `edge_text_edge_density_min` | `0.10` | encoder | Edge density at or above this means EdgeText. Calibrated: **0.2186** |
| `scale_formula` | `"inverse"` | encoder | `"inverse"`, `"literal"` or `"tm5"` (see 4.3) |
| `side_info_coding` | `"raw"` | encoder | `"raw"`, `"context"` or `"auto"`; the choice is recorded in the header flags |
| `edge_directional` | `False` | encoder | Direction-aware EdgeText mask (ADAPTIVE only; sets `FLAG_DIRECTIONAL`) |
| `bilevel` | `False` | encoder | Bi-level mode for text blocks (sets `FLAG_BILEVEL`, see 4.4a) |
| `bilevel_lambda_mult` | `0.25` | encoder | Multiplier of the Lagrangian λ. Calibrated: see `configs/experiment.toml` |
| `bilevel_classes` | `"edge"` | encoder | `"edge"`: only EdgeText blocks may switch; `"all"`: ablation |
| `coherence_min` | `0.5` | encoder | Coherence below this → MIXED direction. Calibrated: **0.5346** |
| `direction_angle_max` | `22.5` | encoder | Degrees from an axis still counted as that axis |
| `direction_band` | `1` | both | DCT rows/columns kept unscaled by directional EdgeText blocks **[header]** |
| `activity_eps` | `1e-6` | encoder | Lower bound for `A_avg` |
| `flat_scale_cap` | `1.0` | encoder | Maximum scale for Flat blocks |
| `n_scales` | `16` | both | Scale table size, 2–255 **[header]** |
| `scale_min`, `scale_max` | `0.5`, `4.0` | both | Scale table endpoints **[header]** |
| `edge_cutoff` | `28` | both | EdgeText low/mid cut-off, as a zig-zag index **[header]** |
| `chroma_upsample` | `"bilinear"` | decoder | `"nearest"`, `"bilinear"` or `"bicubic"` |
| `deblocking` | `False` | decoder | Deblocking on/off |
| `bilateral_texture` | `False` | decoder | Texture-only bilateral filter on/off |
| `deblock_alpha`, `deblock_beta` | `20.0`, `6.0` | decoder | Deblocking thresholds (see 4.5). Calibrated: **40, 6** |
| `bilateral_sigma_spatial` | `1.5` | decoder | Spatial sigma, in pixels |
| `bilateral_sigma_range` | `20.0` | decoder | Range sigma, in intensity levels. Calibrated: **30** |
| `bilateral_window` | `5` | decoder | Window size (odd, ≥ 3) |

**Experiment presets.** `CodecConfig.for_experiment(mode, quality, **overrides)` sets both filter switches from
`mode.post_filters`; they are on only for `FULL_PIPELINE`.

| `QuantMode` | `file_mode` | `post_filters` |
|---|---|---|
| `FIXED` | FIXED | no |
| `ACTIVITY_ONLY` | ACTIVITY_ONLY | no |
| `ADAPTIVE_NO_FILTERS` | ADAPTIVE | no |
| `FULL_PIPELINE` | ADAPTIVE | yes |

---

## 6. Python API

```python
import numpy as np
from lib.config import CodecConfig, QuantMode
from encoder.io import load_image
from encoder.pipeline import encode_image
from decoder.pipeline import decode_gu
from evaluation.metrics import psnr, ssim, bpp, blocking_metric, side_info_fraction

img = load_image("photo.png")                                  # uint8 (H, W, 3)
cfg = CodecConfig.for_experiment(QuantMode.FULL_PIPELINE, quality=50)

data, info = encode_image(img, cfg)                            # .gu bytes + byte counts, class map
rgb, dinfo = decode_gu(data, cfg)                              # uint8 (H, W, 3)

h, w = img.shape[:2]
print(bpp(len(data), h, w), psnr(img, rgb), ssim(img, rgb), blocking_metric(rgb),
      side_info_fraction(info["side_info_bytes"], info["total_bytes"]))
```

| Function | Returns |
|---|---|
| `encode_image(rgb, cfg)` | `(bytes, info)`. `info` holds `class_map`, `scale_idx`, `direction_map`, `activity`, `edge_density`, `coherence`, `luma_block_bits`, `flags`, `header_bytes`, `side_info_bytes`, `payload_bytes`, `luma_payload_bytes`, `total_bytes`. |
| `encode_to_target(rgb, cfg, target_bpp, cache=None)` | `RateResult(data, info, quality, bpp, n_encodes)`: highest quality with total bpp ≤ target. |
| `decode_gu(data, cfg)` / `decode_file(path, cfg)` | `(rgb_uint8, info)`. `info` holds `header`, `class_map`, `deblocking`, `bilateral` (whether each filter actually ran), `decode_s`. |
| `parse_gu(data)` | `ParsedGu(header, side_info, plane_payloads)` |

### Metrics ([evaluation/metrics.py](evaluation/metrics.py))

| Function | Meaning |
|---|---|
| `psnr(a, b)` | PSNR in dB with peak 255 (`inf` if the images are identical) |
| `ssim(a, b)` | SSIM via scikit-image (multichannel for RGB); `None` if scikit-image is missing |
| `bpp(total_bytes, h, w)` | Bits per pixel. Always pass the **whole file size.** |
| `blocking_metric(img)` | Mean absolute pixel difference across the 8×8 grid lines. Lower is better. |
| `side_info_fraction(side, total)` | Fraction of the file taken by side info |
| `y_psnr(a, b)` | PSNR of BT.601 luma: the primary PSNR in the report |
| `ms_ssim(a, b)` | 5-scale MS-SSIM on luma (Wang et al. 2003 weights) |
| `gmsd(a, b)` | Gradient magnitude similarity deviation (Xue et al. 2014); lower is better |
| `blocking_ratio(img)` | Mean step across 8×8 grid lines ÷ mean step elsewhere; ≈1 means no visible grid, and blur cannot lower it |
| `ringing(a, b)` | Mean luma error 1–3 px from Canny edges of the original (edge pixels excluded) |
| `region_psnr / region_ssim(a, b, class_map, cls)` | Luma PSNR / mean SSIM-map value inside the blocks of one class of a reference class map |

Statistics are in [evaluation/bdrate.py](evaluation/bdrate.py): `bd_rate` / `bd_quality` (Bjøntegaard with PCHIP
interpolation, or `method="cubic"`), `bootstrap_ci`, and `summarize` (median, bootstrap 95% CI, wins, Wilcoxon p).
Report tables are built by [evaluation/analysis.py](evaluation/analysis.py), threshold sensitivity and class
stability by [evaluation/sensitivity.py](evaluation/sensitivity.py).

OCR character and word error rates are in `evaluation/ocr.py` (`character_error_rate`, `word_error_rate`,
`ocr_text(rgb, upscale=3)`). They need the optional `ocr` extra (`uv sync --extra ocr`) plus the `tesseract` binary,
and are reported as a separate, task-level metric.

---

## 7. Testing

```bash
uv run pytest                  # all tests
uv run pytest tests/test_entropy.py -v
```

- Each test file belongs to the same person as the module it tests.
- **`fake_ujjwal` fixture** ([tests/conftest.py](tests/conftest.py)): replaces the not-yet-written encoder-side functions
  that the decoder calls with the reference versions in [tests/fakes.py](tests/fakes.py), so the whole decode path can be
  tested now. `fakes.reference_encode(img, cfg, class_map=None, scale_idx=None)` builds valid `.gu` files with any class
  and scale map you choose.
- **`*_real_encoder` tests** in [tests/test_end_to_end.py](tests/test_end_to_end.py) use the real `encoder.pipeline`.
- **Extensions:** [tests/test_format_v2.py](tests/test_format_v2.py) (header v2 and v1 compatibility, arithmetic coder,
  side-info round trips for every coding, truncation, orientation, directional masks),
  [tests/test_ratecontrol.py](tests/test_ratecontrol.py), and
  [tests/test_evaluation_extended.py](tests/test_evaluation_extended.py) (metrics on known inputs, BD-rate hand example,
  statistics, analysis tables, sensitivity, dataset scripts, demo).
- **What the tests cover:** bit I/O, header round trips and corrupted headers, DCT orthonormality, zig-zag order,
  quantization rules for every mode, class and scale, completeness of the Annex K tables, entropy coding round trips
  (including ZRL, full blocks, extreme values, and truncation at every byte), stream validation, chroma upsampling,
  filter behaviour (step reduction, real edges kept, Texture-only masking), and end-to-end PSNR across all four modes.

---

## 8. Data and reproducibility

```bash
uv sync --all-extras                                    # + pytesseract, gradio, rawpy
uv run python -m scripts.make_dataset                   # Kodak (SHA-256 checked) + synthetic text
uv run python -m scripts.calibrate --manifest data/manifest.csv --filters --bilevel --out results/calibration.json
# copy the calibrated values into [codec] of configs/experiment.toml (already done for the reported run)
uv run python -m scripts.run_experiments configs/experiment.toml --out results/
uv run python -m scripts.demo                           # interactive demo (needs the demo extra)
```

- The demo (`scripts/demo.py`) compares two codecs at the same file size: fixed quantization and
  fixed + bi-level (the best result). It shows a score card (size, ratio, Y-PSNR, SSIM), a 4× zoom
  that you move by clicking, error maps, the bi-level block map, the image's quality-vs-size curve,
  and the two `.gu` files for download.

- `data/manifest.csv` (versioned) lists every image with its category and split:

  | Category | Calibration | Test | Source |
  |---|---|---|---|
  | `photo` | kodim01, 05, 08, 13, 19, 23 | the other 18 Kodak images | Kodak Lossless True Colour suite |
  | `text_synthetic` | 8 and 12 px, white and textured | 6–16 px, white and textured (16 images) | `scripts/make_synthetic_text.py`, different sentences per split |

  Real `document` and `mixed` categories are not evaluated yet; adding rows to the manifest is enough to include them.
- **Calibration uses only the calibration split**; `scripts/calibrate.py` refuses any path inside a `test` folder.
- `results/` is git-ignored; one command regenerates it. `results/manifest.json` records the config, image hashes,
  package and Tesseract versions, and a timestamp.
- Everything is deterministic: there is no randomness in the codec, the synthetic text uses a fixed seed,
  and the bootstrap uses seed 0.

---

## 9. Limitations

- `.gu` is a custom format; no standard JPEG viewer or library can open it.
- JPEG markers are a different size from the `.gu` header, so total sizes are not byte-for-byte comparable with `.jpg` files.
  Compare configurations against each other within `.gu`, where the entropy coder is identical for all four.
- Huffman tables are fixed (Annex K), not optimized per image (the side info is arithmetic-coded when context coding is on).
- Only luma is adapted; chroma uses the fixed quality-scaled matrix.
- Bicubic chroma upsampling is cubic B-spline interpolation (`scipy.ndimage.map_coordinates` with `order=3`).
- The bilateral filter is a direct implementation of the filter equation (no fast approximation), costing O(H·W·window²).
