# Adaptive DCT-Based Image Compression

Ujjwal Gupta and Gopal Kataria: Digital Image Processing course project.

A from-scratch, block-based image codec built to answer one question: does adapting JPEG-style quantization to each
8×8 block's **gradient activity** and **structural class** (Flat / EdgeText / Texture) beat a fixed quantization
matrix?

**Short answer: no.** What does help is changing how text blocks are *represented*:

| Finding (Y-PSNR BD-rate vs fixed; negative = fewer bits) | Result |
|---|---|
| Proposal's adaptive quantization | worse: +4.7% on synthetic text, +30% on photos |
| **Bi-level text blocks** (our extension) | **−12.1% on synthetic text**, 16/16 images; photos unchanged (−0.2%) |
| Bi-level on held-out real scans, mixed pages and screenshots | wins on 107/110 images: −1.2% to −2.7% as configured, −5.3% to −12.5% without the text-class gate |

**Documents:** the course report is kept outside this repository ·
[DOCS.md](DOCS.md) (CLI, file format, configuration, API) · [plan.md](plan.md) (work plan and deviations) ·
[TODO.md](TODO.md) (original work split) ·
[submission release](https://github.com/bropal404/dip-project/releases/tag/v1.0-submission) (archive with data and results)

> `.gu` is a **custom container**. Its coefficients are coded with JPEG's scheme (zig-zag, run-length,
> Annex K Huffman tables), but a `.gu` file is **not** a JPEG file.

## Setup

Needs [uv](https://docs.astral.sh/uv/).

```bash
uv sync --all-extras         # core + OCR (pytesseract), demo (gradio), RAW (rawpy), realdata (pyarrow)
uv run pytest                # 353 passed, 1 skipped (as of 2026-12-01)
uv run ruff check .
```

OCR also needs the `tesseract` binary (`tesseract --version`).

## Quick start

```bash
uv run python -m scripts.make_dataset            # downloads Kodak, generates the text images

IMG=data/synthetic/test/text_white_10px.png
# same budget (1 bit per pixel), without and with the bi-level text mode
uv run python -m scripts.cli encode $IMG fixed.gu   --mode fixed --target-bpp 1.0
uv run python -m scripts.cli encode $IMG bilevel.gu --mode fixed --target-bpp 1.0 --bilevel
uv run python -m scripts.cli decode fixed.gu   -o fixed.bmp
uv run python -m scripts.cli decode bilevel.gu -o bilevel.bmp
uv run python -m scripts.cli compare $IMG fixed.bmp   -o diff_fixed.png     # red = error
uv run python -m scripts.cli compare $IMG bilevel.bmp -o diff_bilevel.png
```

Both files are about 24 KB (0.97 and 0.99 bpp). Fixed reaches **18.3 dB** PSNR and bi-level **24.5 dB**, and the
largest pixel error falls from 600 to 318 (out of 765). In the `.bmp` files, the fixed one has ringing halos around
the letters and the bi-level one has clean strokes.

## How it works

1. **Colour and blocks:** RGB → YCbCr (BT.601), 4:2:0 chroma with a Gaussian anti-alias filter, 8×8 blocks.
2. **Analysis:** Sobel activity and Canny edge density label each luma block Flat, EdgeText or Texture.
3. **Transform coding:** DCT-II, quantization (fixed, or scaled per block by activity and class), zig-zag,
   run-length and Huffman coding.
4. **Bi-level text blocks (optional):** an EdgeText block may instead be stored as two grey levels (2-level
   Lloyd-Max) plus a binary mask coded with a JBIG-style context model. A rate-distortion test picks the cheaper
   representation per block.
5. **Rate control:** `--target-bpp` searches the quality setting that fits a bit budget.
6. **Decoding:** reconstruction, with optional deblocking and a Texture-only bilateral filter.

The best configuration is **fixed quantization + bi-level text blocks**. The adaptive modes are kept for the
comparison.

## Results

BD-rate is the change in bits needed for the same quality as the reference. Values are medians over images. All of
them come from test images; parameters were calibrated on a separate split.

### Kodak photos (18) and synthetic text (16)

| Comparison (Y-PSNR BD-rate) | Text | Photos |
|---|---|---|
| Proposal's adaptive quantization vs fixed | +4.7% (worse) | +30% (worse, 18/18 images) |
| Context-coded side info vs plain adaptive | −2.3% | −5.8% |
| **Bi-level text blocks vs fixed** | **−12.1%** [95% CI −14.5, −10.8], 16/16 | −0.2% (no change) |
| Bi-level on top of adaptive + context side info | −11.4% vs `adaptive_ctx` | −1.0% |
| Bi-level without the EdgeText gate (ablation) | −17.6% | −1.4%, but GMSD +8.7% and 2× encode time |

On text, bi-level also improves SSIM (**−24.4%**), MS-SSIM (−19.7%) and GMSD (−19.8%). On photos it costs a little
on gradient metrics (GMSD +4%).

Text at a matched bitrate (means over the 16 test images):

| Bitrate | Config | Y-PSNR | OCR CER | Ringing | Smallest legible font |
|---|---|---|---|---|---|
| 1.0 bpp | fixed | 20.2 dB | 0.35 | 17.4 | 12 px |
| 1.0 bpp | fixed + bi-level | **23.6 dB** | **0.18** | **11.5** | **10 px** |
| 1.5 bpp | fixed | 22.9 dB | 0.21 | 13.1 | 10 px |
| 1.5 bpp | fixed + bi-level | **25.4 dB** | **0.14** | **9.6** | **9 px** |

At 0.5 bpp the fixed codec makes no font size legible, while bi-level still reads 14 px text. About 40% of text
blocks choose the bi-level mode at 1 bpp, against 2% of photo blocks. Encoding is slower (0.7 s → 1.6 s per Kodak
photo) because the mask coder is pure Python.

**Why the adaptive method fails:** high-activity edge blocks get *coarser* low and mid frequencies, and the freed
bits go to flat blocks, where they buy little. The directional mask is a small net loss. The Texture-only bilateral
filter is the one class-dependent component with a real gain (text SSIM −7% BD), but it hurts photos above 1 bpp.

### Held-out real images

50 real scanned forms (FUNSD), 30 mixed text+picture pages (DocLayNet) and 30 GUI screenshots (ScreenSpot-v2).
Parameters are frozen at the calibration above, and none of these images informed any choice.

| Comparison (Y-PSNR BD-rate vs fixed, wins) | Scans (50) | Mixed pages (30) | Screenshots (30) |
|---|---|---|---|
| Bi-level, EdgeText-gated (headline) | −1.6%, 50/50 | −1.2%, 29/30 | −2.7%, 28/30 |
| Bi-level, no gate (ablation) | **−6.3%**, 50/50 | **−5.3%**, 30/30 | **−12.5%**, 28/30 |
| Proposal's adaptive + context side info | +3.2% (worse) | +8.5% (worse) | +14.6% (worse) |
| libjpeg (external reference) | +3.3% | +2.4% | +4.1% |

- On the annotated mixed pages, the ungated mode improves text regions (−4.8%) *and* picture regions (−6.1%).
- The gate is too conservative on real text: gated, only 5–9% of blocks on scans and mixed pages switch at
  0.25–0.5 bpp, against about 40% on synthetic text.
- OCR legibility is measured on synthetic text only.

Details, confidence intervals and limitations are in the course report (kept outside this repository).

## Usage

```bash
uv run python -m scripts.cli encode photo.png photo.gu --quality 50 --mode adaptive
uv run python -m scripts.cli encode photo.png photo.gu --target-bpp 0.5 --side-info auto --directional
uv run python -m scripts.cli encode page.png page.gu --target-bpp 1.0 --bilevel
uv run python -m scripts.cli decode photo.gu -o out.bmp --deblock --bilateral
uv run python -m scripts.cli decode photo.gu --show
uv run python -m scripts.cli compare photo.png out.bmp -o diff.png
uv run python -m scripts.demo            # web demo at http://localhost:7860
```

**Demo.** The web page compares the baseline (fixed quantization) with fixed + bi-level text blocks, both squeezed
to the **same file size**. Pick an example (text or photo), set the budget in bits per pixel and press
*compress both*. You get:
- a score card: file size, compression ratio, Y-PSNR, SSIM and the share of bi-level blocks;
- a 4× zoom (original | baseline | ours), which moves to wherever you click on any image;
- under *Why*: error maps on a shared scale and the blocks that were coded bi-level;
- a quality-vs-file-size curve for that image (about 20 s);
- both `.gu` files for download.

On `text_white_10px` at 1 bpp, ours is +3.8 dB at the same size. On a Kodak photo the two are the same (±0.01 dB).

## Reproducing the results

```bash
# main experiments: 24 Kodak photos (SHA-256 checked) + 20 synthetic text images
uv run python -m scripts.make_dataset
uv run python -m scripts.calibrate --manifest data/manifest.csv --filters --bilevel --out results/calibration.json
uv run python -m scripts.run_experiments configs/experiment.toml --out results/

# held-out real images (~360 MB download cache in data/real/raw/)
uv run python -m scripts.real_datasets
uv run python -m scripts.run_experiments configs/experiment_real.toml --out results/real/ --skip-sensitivity
```

- Calibration reads only the calibration split, and each sweep evaluates only the test split.
- The calibrated values are already in the experiment configs.
- The main run takes about 35 minutes on 16 cores, and the real-image run takes about as long.
- Each output folder holds `results.csv`, `tables/`, `figures/`, `qualitative/` and `manifest.json` (versions and
  image hashes). The tables behind the numbers above are `bd_bilevel_vs_fixed.md`, `bd_bilevel_gate.md`,
  `bilevel_usage.md`, `bd_regions_vs_fixed.md` and `matched_regions.md`.
- `data/` images and `results/` are git-ignored. The course report and its figures are kept outside this repository.

**Submission archive.** `uv run python -m scripts.package_release --with-data --with-results` writes
`dist/dct-codec-release.zip` (about 68 MB with both flags). It is built from an allow-list: code, tests, configs,
report, docs, the proposal, `data/` and `results/`. Scratch files and download caches are left out. Without
`--with-data`, the datasets are rebuilt by `scripts.make_dataset` and `scripts.real_datasets`.

## Code layout

| Component | Where |
|---|---|
| BT.601 colour, 4:2:0 with Gaussian anti-alias filter, 8×8 blocks, DCT-II | `encoder/color.py`, `blocks.py`, `transform.py` |
| Activity, edge density, structure-tensor orientation, classification | `encoder/activity.py`, `classify.py` |
| Fixed / activity-only / class-aware / directional quantization; TM5 and literal formulas | `encoder/quantization.py`, `scale.py` |
| JPEG-style entropy coding; `.gu` format v2; raw or arithmetic-coded side info | `encoder/entropy.py`, `lib/format.py`, `lib/sideinfo.py`, `lib/arith.py` |
| Rate control (`--target-bpp`) | `encoder/ratecontrol.py` |
| Bi-level text blocks (Lloyd-Max levels, context-coded mask, RD decision) | `encoder/bilevel.py`, `lib/bilevel.py` |
| Decoder, deblocking, Texture-only bilateral | `decoder/` |
| Metrics (Y-PSNR, SSIM, MS-SSIM, GMSD, blocking ratio, ringing, region-wise, OCR CER/WER), BD-rate + statistics | `evaluation/metrics.py`, `bdrate.py`, `ocr.py` |
| Sweeps, analysis tables, figures, sensitivity, class stability | `evaluation/experiments.py`, `analysis.py`, `plots.py`, `sensitivity.py` |
| Datasets, calibration, experiments, CLI, demo, packaging | `scripts/` |
| Shared configuration (`CodecConfig`) and format definitions | `lib/` |

## Design decisions and deviations from the proposal

Every codec parameter below is a field of `CodecConfig` in `lib/config.py`.

| Topic | Decision | Effect on comparisons |
|---|---|---|
| Activity-scale formula | **Deviation.** The proposal prints `scale = 2·A_avg/(A + A_avg)`, which gives scale > 1 (coarser) for low-activity blocks. Its text says low-activity blocks should get scale < 1. We use the reciprocal, `(A + A_avg)/(2·A_avg)`, which matches the text (`scale_formula = "inverse"`). The printed formula is kept as `"literal"` and reported as an ablation. | All adaptive results use the inverse formula unless stated otherwise. |
| `A_avg` | Mean block activity of the current image, floored at `activity_eps`. Only the encoder uses it; the scales themselves are transmitted. | Scales are relative to each image, not to a fixed reference. |
| Scale side info | 16 log-spaced scales in [0.5, 4.0] (a 4-bit index) plus a 2-bit class, giving 6 bits per luma block. Stored in the file and counted in the bitrate. | Every reported bpp includes this side information. |
| EdgeText rule | Only zig-zag positions 0–27 (u+v ≤ 6) are scaled. Higher frequencies keep the unscaled quality matrix (`edge_cutoff = 28`). | High frequencies in text blocks are never quantized more coarsely than the fixed baseline. |
| Flat rule | Scale is capped at `flat_scale_cap = 1.0`. | — |
| Chroma | 4:2:0 with a 3×3 Gaussian anti-alias filter. The fixed JPEG chroma matrix is scaled by quality and never adapted. | Adaptivity applies to luma only. |
| Post-processing | Deblocking and the Texture-only bilateral filter are switched on or off at decode time and are not stored in the file. | The same `.gu` file is decoded with and without the filters. |
| Entropy coding | JPEG's scheme (DC prediction from the previous block, AC run/size symbols, Annex K tables) inside a custom container. The header and side info are a little larger than JPEG markers. | All `.gu` configurations use the same coefficient coder, so differences between them come from quantization, side info, the bi-level mode and post-processing. libjpeg is plotted only as an external reference. |
| Format v2 (extension) | Header gains `flags` and `direction_band` (28 bytes). Version-1 files still decode. | Proposal configurations write `flags = 0`, so their streams are exactly as before apart from the 2 header bytes. |
| Side-info coding (extension) | Optional adaptive **arithmetic** coding with neighbour contexts (`side_info_coding = "auto"` keeps the smaller of raw and context). The plan said Huffman; arithmetic coding was used instead because a 3-symbol class alphabet cannot go below 1 bit/symbol with Huffman. The default stays `"raw"` so the proposal configurations are unchanged; the extension configs opt in. | Separate ablation rows (`adaptive_ctx`, ...). |
| Directional EdgeText (extension) | Optional. A per-block structure tensor labels EdgeText blocks horizontal / vertical / mixed; only the matching DCT rows or columns of the high band keep the unscaled matrix (2 extra side-info bits per EdgeText block). | Separate ablation rows (`adaptive_ctx_dir`, ...). |
| Bi-level text blocks (extension) | Optional (`bilevel = true`, header `FLAG_BILEVEL`, an extra BILEVEL section after the planes). By default only EdgeText blocks may switch, and only when the rate-distortion cost is lower. λ multiplier 0.1, calibrated on the calibration split. Not in the proposal. | Separate rows (`fixed_bilevel`, `adaptive_ctx_bilevel`, ablation `fixed_bilevel_all`). The mode's bits are counted in the total and in `bpp_bilevel`. |
| Thresholds | Calibrated on the calibration split only: `flat_activity_max = 38.87`, `edge_text_edge_density_min = 0.219`, `coherence_min = 0.535`, deblocking α = 40, β = 6, bilateral σ_r = 30, bi-level λ multiplier = 0.1. | Shared by every configuration. |
| Data | Kodak (24 photos) and a generated synthetic-text set for calibration and the main tests. Real scans (FUNSD), mixed pages (DocLayNet) and screenshots (ScreenSpot-v2) are a held-out set with frozen parameters. | Real images are evaluated for rate–distortion, including region-wise; OCR legibility comes from synthetic text only. |
| OCR | Tesseract 5 on a 3× bicubic upscale (the same for every method), page segmentation mode 6. "Legible" means CER ≤ 10% for that font size and every larger one; the plan said 5%, but the uncompressed 8 px text already has 7–9% CER. | Legibility is relative to what OCR can read on the originals, which is reported alongside. |
