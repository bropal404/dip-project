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