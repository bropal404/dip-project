# Adaptive DCT-Based Image Compression

Ujjwal Gupta and Gopal Kataria. This is a block-based image codec. Each 8×8 block's quantization adapts to
how much is going on in the block (gradient activity) and what kind of block it is (Flat / EdgeText / Texture).

> The `.gu` format is a custom container. Its coefficients are coded with JPEG's scheme
> (zig-zag, run-length, Annex K Huffman tables), but a `.gu` file is **not** a JPEG file.

Status: scaffolding only. See `TODO.md` for who does what and the order of work.

## Setup

```bash
uv sync
uv run pytest
uv run ruff check .
```

## Planned CLI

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
