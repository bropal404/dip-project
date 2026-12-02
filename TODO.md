# TODO: work split

Every source and test file starts with `# OWNER: <name>`. One file, one owner.
Edit someone else's file only after talking to them.

- **Ujjwal: encoder and spatial analysis.** Turns pixels into class maps and quantization scales, writes the `.gu` file, runs calibration and experiments.
- **Gopal: frequency domain and decoder.** DCT, quantization matrices, entropy coding, parsing, reconstruction, filters, metrics, CLI.

Fair point! Here is a genuinely plain-English version—no markdown tables, no file-path soup, just clear, natural language about who is doing what and how it all fits together.

*(Note: As of November 25, all of this is built and passing every test, with the extra extensions and full report living on the `extensions-gopal` branch. The breakdown below is our original October plan.)*

---

## How We Work Together

1. **Before splitting off:** We agreed on the shared file formats, configuration settings, and function signatures up front so our two halves plug together cleanly. Test images and generated results stay out of git.
2. **Branching & PRs:** Work on separate branches, keep pull requests small, review each other's code, and make sure the linter (`ruff`) and test suite (`pytest`) pass before merging.
3. **Datasets:** Gopal gathers photographic test images; Ujjwal gathers document and screenshot images. Keep the calibration images completely separate from the final test images so we don't accidentally overfit our thresholds.

---

## The Shared Design Rules (Agreed & Frozen)

To make sure the encoder and decoder speak the exact same language, we locked in these decisions:

* **Fixing the proposal's scale formula:** The proposal's text says flat areas should get a smaller quantization scale (finer detail), but its printed formula accidentally did the opposite. We flipped it so flat blocks get a scale down to `0.5` and busy blocks scale up to `4.0`, and documented this fix in the README.
* **What goes into the `.gu` file:** For every 8×8 luma block, the encoder saves **6 bits of side information**: 2 bits for the block type (`Flat`, `EdgeText`, or `Texture`) and 4 bits for its scale factor.
* **How block types are treated:**
* **Flat blocks** (low gradient activity) have their scale capped at `1.0` so smooth gradients don't get blocky.
* **Edge/Text blocks** (high activity + high edge density) only scale the low and mid frequencies, leaving sharp high-frequency text edges untouched.
* **Texture blocks** (high activity + low edge density) scale the entire frequency block.


* **Color & Modes:** Color channels are subsampled (4:2:0) and compressed with a standard, non-adaptive JPEG color table. Our codec supports three compression modes: *Fixed* (standard baseline, no side info), *Activity-only* (ignores block classes), and *Full Adaptive*.
* **Decoding & Cleanup:** The decoder gets everything it needs straight from the `.gu` file header. Optional cleanup filters—deblocking across 8×8 borders and bilateral smoothing on texture blocks only—can be toggled on or off when decoding.

---

## Who Builds What

### Ujjwal's Side (Spatial Analysis, Encoding & Experiments)

* **Image prep & block analysis:** Loading images, converting RGB to YCbCr, padding/splitting into 8×8 blocks, calculating Sobel gradients and edge density, classifying blocks, and packing the 6-bit side info.
* **Encoding pipeline:** Writing the `.gu` file format and wiring the full encode pipeline together (making sure to shift pixel values by -128 before the DCT and pad planes after color subsampling so they match the decoder).
* **Calibration & evaluation:** Finding good classification thresholds using *only* the calibration images, running OCR error checks on text images, running full quality-sweep experiments, and plotting rate-distortion curves and class maps.

### Gopal's Side (Frequency Math, Decoding & Metrics) — *Completed Oct 19*

* **Shared plumbing & math:** Bit-level file reading/writing, header packing, 2D DCT/IDCT transforms, zig-zag scanning, quantization matrix builders, and JPEG-style RLE + Huffman coding.
* **Decoding & cleanup:** Validating and parsing `.gu` files, reconstructing and upsampling color planes, applying H.264-style deblocking and texture-only bilateral filters, and building the `tobmp`, `encode`, and `decode` CLI commands.
* **Metrics & test doubles:** PSNR, SSIM, bits-per-pixel, blocking artifact scores, plus mock versions of Ujjwal's functions so the decoder could be tested end-to-end right away.

---

## Four-Week Roadmap & Ground Rules

* **Week 1:** Build the core math, color/block utilities, and file headers so basic fixed-mode compression works end-to-end.
* **Week 2:** Finish block classification, scaling, the bitstream parser, color reconstruction, and the CLI.
* **Week 3:** Connect both halves for full adaptive compression, tune thresholds on the calibration set, and add post-processing filters and OCR metrics.
* **Week 4:** Run full quality sweeps across all baselines, generate plots, and write the final report.

**A few non-negotiables:** Never claim `.gu` files are standard JPEGs, never tune thresholds on the test set, always count header and side-info bits in the final bitrate, and always compare methods across a full range of quality settings rather than a single cherry-picked number.

| Area | Ujjwal (Spatial & Encoder) | Gopal (Frequency & Decoder) |
| --- | --- | --- |
| **Core Focus** | Spatial image analysis, block classification, `.gu` file creation, and running benchmarks | Frequency transforms, quantization, entropy coding, `.gu` decoding, cleanup filters, and CLI |
| **Shared Plumbing** | Side-info packing/unpacking (`lib/sideinfo.py`) | Bit-level I/O (`lib/bitio.py`), `.gu` file header (`lib/format.py`), and shared config (`lib/config.py`) |
| **Image & Block Prep** | Image loading/BMP saving (`io.py`), RGB↔YCbCr & 4:2:0 subsampling (`color.py`), padding & 8×8 splitting/merging (`blocks.py`) | Plane reconstruction and chroma upsampling (`reconstruction.py`) |
| **Core Codec Logic** | Sobel gradients & edge density (`activity.py`), block classification (`classify.py`), and activity-to-scale mapping (`scale.py`) | 2D DCT/IDCT & zig-zag scan (`transform.py`), class-aware Q-matrices (`quantization.py`), and RLE + Huffman coding (`entropy.py`) |
| **File & Pipeline** | Writing `.gu` streams (`writer.py`) and wiring the full encoder pipeline (`pipeline.py`) | Parsing/validating `.gu` streams (`bitstream.py`), decoding pipeline (`pipeline.py`), and image output (`output.py`) |
| **Post-Processing** | — | 8×8 boundary deblocking and texture-only bilateral filtering (`filters.py`) |
| **Evaluation & Tooling** | Threshold calibration (`calibrate.py`), OCR error checks (`ocr.py`), experiment sweeps (`experiments.py`), and plots (`plots.py`) | Image quality & bitrate metrics (`metrics.py`), test doubles (`fakes.py`), and the `tobmp` / `encode` / `decode` CLI (`cli.py`) |
| **Test Images** | Collecting documents and screenshots (split into calibration and test sets) | Collecting photographic images (split into calibration and test sets) |
