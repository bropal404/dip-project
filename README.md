# Adaptive DCT-Based Image Compression

Ujjwal Gupta and Gopal Kataria: Digital Image Processing course project.

This is a from-scratch, block-based image codec. Each 8×8 block's quantization adapts to its **gradient activity**
and its **structural class** (Flat / EdgeText / Texture, from Sobel activity and Canny edge density). Optional
reconstruction filters can be switched on at decode time: deblocking, and a bilateral filter on Texture blocks only.
The project asks whether this class-conditioned adaptation beats fixed JPEG-style quantization and activity-only
scaling.

> `.gu` is a **custom container**. Its coefficients are coded with JPEG's scheme (zig-zag, run-length,
> Annex K Huffman tables), but a `.gu` file is **not** a JPEG file.

**Documents:** [report/report.md](report/report.md) (final report, results) ·
[DOCS.md](DOCS.md) (CLI, file format, configuration, API) · [plan.md](plan.md) (work plan and deviations) ·
[TODO.md](TODO.md) (original work split).

## Results in one paragraph

On 18 Kodak test photos and 16 synthetic text images, the proposal's adaptive quantization does **not** beat fixed
quantization at equal total bitrate. The per-image BD-rate in Y-PSNR is +30% on photos (worse on 18/18 images,
p < 10⁻⁵) and +4.7% on text, and SSIM, MS-SSIM, GMSD and OCR legibility agree. Region-wise measurements show
why: high-activity edge blocks get *coarser* low/mid frequencies, and the freed bits go to flat blocks, where they
buy little. Of the extensions, context-coded side info helps on every image (−5.8% photos, −2.3% text vs plain
adaptive). The direction-aware mask is a small net loss. The Texture-only bilateral filter is the one
class-dependent component with a real gain (text SSIM −7% BD), but it hurts photos above 1 bpp. Details, CIs and
caveats (no real scanned documents were available) are in the [report](report/report.md).

**The positive result: bi-level text blocks.** The diagnosis says the DCT is the wrong representation for sharp
strokes. So an EdgeText block may instead be coded as two grey levels and a binary mask:
- the levels come from a 2-level Lloyd-Max quantizer;
- the mask is coded with a JBIG-style context model;
- a rate-distortion test decides per block which representation to use.

On the 16 text test images this needs **12% fewer bits for the same Y-PSNR** (24% for SSIM), and is better on every
image. At 1 bpp the OCR character error rate halves (0.35 → 0.18) and 10 px text becomes legible (12 px with
fixed). Photos are unchanged on PSNR. See [report §6.8](report/report.md).

## What is implemented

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
| Dataset, calibration, experiments, CLI, demo | `scripts/` |

## Setup

```bash
uv sync --all-extras         # core + optional OCR (pytesseract), demo (gradio), RAW (rawpy)
uv run pytest                # 340+ tests
uv run ruff check .
```

OCR also needs the `tesseract` binary (`tesseract --version`).

## Usage

```bash
uv run python -m scripts.cli encode photo.png photo.gu --quality 50 --mode adaptive
uv run python -m scripts.cli encode photo.png photo.gu --target-bpp 0.5 --side-info auto --directional
uv run python -m scripts.cli encode page.png page.gu --target-bpp 1.0 --bilevel
uv run python -m scripts.cli decode photo.gu -o out.bmp --deblock --bilateral
uv run python -m scripts.cli decode photo.gu --show
uv run python -m scripts.cli compare photo.png out.bmp -o diff.png
uv run python -m scripts.demo            # interactive fixed-vs-adaptive comparison at a matched bitrate
```

## Reproducing the results

```bash
uv run python -m scripts.make_dataset    # 24 Kodak photos (SHA-256 checked) + 20 synthetic text images
uv run python -m scripts.calibrate --manifest data/manifest.csv --filters --bilevel --out results/calibration.json
uv run python -m scripts.run_experiments configs/experiment.toml --out results/
```

- Calibration reads only the calibration split, and the sweep evaluates only the test split.
- The calibrated values are already in `configs/experiment.toml`.
- The full run takes about 35 minutes on 16 cores and writes `results/`: `results.csv`, `tables/`, `figures/`,
  `qualitative/` and `manifest.json`, which records versions and image hashes.
- `data/` images and `results/` are git-ignored. The report's figures are copied into `report/figures/`.

## Design decisions and deviations from the proposal

Every parameter below is a field of `CodecConfig` in `lib/config.py`.

| Topic | Decision | Effect on comparisons |
|---|---|---|
| Activity-scale formula | **Deviation.** The proposal prints `scale = 2·A_avg/(A + A_avg)`, which gives scale > 1 (coarser) for low-activity blocks. Its text says low-activity blocks should get scale < 1. We use the reciprocal, `(A + A_avg)/(2·A_avg)`, which matches the text (`scale_formula = "inverse"`). The printed formula is kept as `"literal"` and will be reported as an ablation. | All adaptive results use the inverse formula unless stated otherwise. |
| `A_avg` | Mean block activity of the current image, floored at `activity_eps`. Only the encoder uses it; the scales themselves are transmitted. | Scales are relative to each image, not to a fixed reference. |
| Scale side info | 16 log-spaced scales in [0.5, 4.0] (a 4-bit index) plus a 2-bit class, giving 6 bits per luma block. Stored in the file and counted in the bitrate. | Every reported bpp includes this side information. |
| EdgeText rule | Only zig-zag positions 0–27 (u+v ≤ 6) are scaled. Higher frequencies keep the unscaled quality matrix (`edge_cutoff = 28`). | High frequencies in text blocks are never quantized more coarsely than the fixed baseline. |
| Flat rule | Scale is capped at `flat_scale_cap = 1.0`. | — |
| Chroma | 4:2:0 with a 3×3 Gaussian anti-alias filter. The fixed JPEG chroma matrix is scaled by quality and never adapted. | Adaptivity applies to luma only. |
| Post-processing | Deblocking and the Texture-only bilateral filter are switched on or off at decode time and are not stored in the file. | The same `.gu` file is decoded with and without the filters. |
| Entropy coding | JPEG's scheme (DC prediction from the previous block, AC run/size symbols, Annex K tables) inside a custom container. The header and side info are a little larger than JPEG markers. | All `.gu` configurations use the same coefficient coder, so differences between them come from quantization, side info and post-processing. libjpeg is plotted only as an external reference. |
| Format v2 (extension) | Header gains `flags` and `direction_band` (28 bytes). Version-1 files still decode. | Proposal configurations write `flags = 0`, so their streams are exactly as before apart from the 2 header bytes. |
| Side-info coding (extension) | Optional adaptive **arithmetic** coding with neighbour contexts (`side_info_coding = "auto"` keeps the smaller of raw and context). The plan said Huffman; arithmetic coding was used instead because a 3-symbol class alphabet cannot go below 1 bit/symbol with Huffman. The default stays `"raw"` so the proposal configurations are unchanged; the extension configs opt in. | Separate ablation rows (`adaptive_ctx`, ...). |
| Directional EdgeText (extension) | Optional. A per-block structure tensor labels EdgeText blocks horizontal / vertical / mixed; only the matching DCT rows or columns of the high band keep the unscaled matrix (2 extra side-info bits per EdgeText block). | Separate ablation rows (`adaptive_ctx_dir`, ...). |
| Bi-level text blocks (extension) | Optional (`bilevel = true`, header `FLAG_BILEVEL`, an extra BILEVEL section after the planes). Only EdgeText blocks may switch, and only when the rate-distortion cost is lower. λ multiplier 0.1, calibrated on the calibration split. Not in the proposal. | Separate rows (`fixed_bilevel`, `adaptive_ctx_bilevel`, ablation `fixed_bilevel_all`). The mode's bits are counted in the total and in `bpp_bilevel`. |
| Thresholds | Calibrated on the calibration split only: `flat_activity_max = 38.87`, `edge_text_edge_density_min = 0.219`, `coherence_min = 0.535`, deblocking α = 40, β = 6, bilateral σ_r = 30, bi-level λ multiplier = 0.1. | Shared by every configuration. |
| Data | Kodak (24 photos) plus a generated synthetic-text set. Real documents and screenshots were not available. | Claims about real documents and mixed content are **untested**; text results come from synthetic images only. |
| OCR | Tesseract 5 on a 3× bicubic upscale (the same for every method), page segmentation mode 6. "Legible" means CER ≤ 10% for that font size and every larger one; the plan said 5%, but the uncompressed 8 px text already has 7–9% CER. | Legibility is relative to what OCR can read on the originals, which is reported alongside. |
