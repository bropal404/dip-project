# Adaptive DCT-Based Image Compression

Ujjwal Gupta and Gopal Kataria. This is a block-based image codec. Each 8×8 block's quantization adapts to
how much is going on in the block (gradient activity) and what kind of block it is (Flat / EdgeText / Texture).

> The `.gu` format is a custom container. Its coefficients are coded with JPEG's scheme
> (zig-zag, run-length, Annex K Huffman tables), but a `.gu` file is **not** a JPEG file.

Status (2026-11-15): the encoder, decoder, evaluation and CLI are all implemented. `uv run pytest` gives
222 passed, and `ruff` is clean. Still to do: datasets, threshold calibration, the experiment sweep and the report.
See `TODO.md` for who does what and [DOCS.md](DOCS.md) for the full reference.

## Setup

```bash
uv sync
uv run pytest
uv run ruff check .
```

OCR (character error rate on text images) is optional. It needs the `ocr` extra and the tesseract program:

```bash
sudo apt install tesseract-ocr   # system package
uv sync --extra ocr              # plain `uv sync` removes pytesseract again
```

Without them, the `cer` column is left empty and everything else still runs.

## CLI

```bash
uv run python -m scripts.cli tobmp  photo.png photo.bmp
uv run python -m scripts.cli encode photo.png photo.gu --quality 50 --mode adaptive
uv run python -m scripts.cli decode photo.gu --show
uv run python -m scripts.cli decode photo.gu -o out.bmp --deblock --bilateral
```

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
| Entropy coding | JPEG's scheme (DC prediction from the previous block, AC run/size symbols, Annex K tables) inside a custom container. The header and side info are a little larger than JPEG markers. | All four configurations use the same coder, so differences between them come from quantization and post-processing. |

### Decided 2026-11-15, not implemented yet

These change the table above once they land. Each one will be measured against the current behaviour and kept only if it helps.

| Topic | Decision | Effect on comparisons |
|---|---|---|
| Side info coding | Entropy-code the class and scale side info instead of storing 6 raw bits per block (`.gu` `VERSION` goes to 2). The raw layout stays as an ablation. | Lowers the overhead of the adaptive modes. Both raw and coded overhead will be reported. |
| DC prediction | Predict each block's DC from the previous block's **dequantized** DC, so blocks with different scales don't inflate the DC differences. Reverted if it doesn't help. | Removes a coding penalty that only the adaptive modes pay. |
| Headline metrics | BD-rate on RGB-PSNR and SSIM, plus Y-PSNR. PSNR is biased against activity masking, and the report will say so. | Methods are compared at matched bitrate, never at matched quality setting. |
| Blocking metric | To be decided by Gopal. The current metric counts real edges on block boundaries and can't be used on text. | — |
| OCR | Synthetic documents rendered from known text (ground truth for free), plus tesseract on the uncompressed image as the reference for real scans. CER is interpolated to matched bitrate. | OCR is a separate, task-level metric. |
| Extra arms | `fixed` + deblocking (a fair post-filter baseline), 4:4:4 chroma, and the `literal` scale formula. | Separates the gain from the filters, and tests whether 4:2:0 interacts with text protection. |
| Filter parameters | Grid search over the deblocking and bilateral parameters on `data/calibration/`, or keep the H.264-style defaults and disclose it if that takes too long. | — |