# AGENTS.md

> IMPORTANT : Never run any git commands; or commit anything; ask user to do it 

## Project: Adaptive DCT-Based Image Compression

Implement the project described in the proposal **“Adaptive DCT-Based Image Compression Using Classical Activity and Edge Analysis”** by Ujjwal Gupta and Gopal Kataria.

The goal is to build an end-to-end, block-based image encoder/decoder whose quantization adapts to local gradient activity and structural class. The main research question is whether class-conditioned adaptive quantization improves rate-distortion performance and text legibility over fixed-matrix JPEG and activity-only scaling, particularly on document and mixed-content images.

## 1. Working principles

- Inspect the existing repository before making changes. Preserve its language, package manager, style, and working code where reasonable.
- If the repository is empty, use Python for the reference implementation unless the user specifies otherwise.
- Use **uv** for Python project/dependency management. Respect an existing `pyproject.toml` and `uv.lock`; do not switch package managers without a concrete reason. Prefer `uv run ...` for project commands.
- Implement incrementally. Keep each stage runnable and test it before moving on.
- Prefer readable, deterministic classical image-processing code. Do not introduce neural networks or learned classifiers.
- Do not claim that the output is a standards-compliant JPEG bitstream unless it actually follows the JPEG format and interoperability tests pass.
- Keep algorithm parameters configurable and record them in experiment outputs.
- Separate the codec core, adaptive logic, evaluation, visualizations, and command-line interface.
- Add tests for mathematical operations and edge cases. Avoid silently swallowing exceptions.
- Do not tune thresholds on the test set. Use calibration images separately from evaluation images.
- Document any deviation from the proposal and explain its effect on comparisons.

## 2. Proposed pipeline

### Encoder

1. Read an RGB image and retain its original dimensions.
2. Convert RGB to YCbCr using the ITU-R BT.601 transform.
3. Low-pass filter Cb and Cr with a 3×3 Gaussian or box kernel, then subsample by 2 in each dimension (4:2:0).
4. Partition each plane into non-overlapping 8×8 blocks, padding boundary blocks as needed and cropping padding after reconstruction.
5. Apply a 2D DCT-II to each block.
6. On each original luma pixel block, before quantization, compute:
   - gradient activity;
   - edge density.
7. Classify each luma block as `Flat`, `EdgeText`, or `Texture` using configurable fixed thresholds:
   - low activity → `Flat`;
   - high activity and high edge density → `EdgeText`;
   - high activity and low edge density → `Texture`.
   Define and document the exact gradient operator, edge detector, normalization, and threshold comparison rules.
8. Start from the standard JPEG luminance quantization matrix. Derive a per-block quantization matrix using the proposal's activity scale:

   `scale(B) = 2 * A_avg / (A(B) + A_avg)`

   where `A(B)` is the block activity and `A_avg` is the mean activity over the image or explicitly documented calibration/reference set. Handle zero activity and numerical stability. The proposal's text states that below-average activity should yield a scale below 1, but the formula above yields a scale above 1 when `A(B) < A_avg`; flag this inconsistency and ask for a project decision or implement the formula literally while documenting it. Do not silently reverse the formula.
9. Apply structural-class constraints:
   - `Flat`: quantization scale must be ≤ 1.
   - `EdgeText`: apply scaling only to low/mid-frequency coefficients so high frequencies are preserved.
   - `Texture`: apply scaling across the full matrix.
   The exact frequency mask and class-specific rules must be configurable and documented.
10. Quantize DCT coefficients.
11. Zig-zag scan, run-length encode zeros, and Huffman-code the coefficients.
12. Encode enough metadata to decode each block's class and quantization scale. Account for this side information in total bitrate.

### Decoder and reconstruction

1. Parse the bitstream and metadata.
2. Huffman-decode, run-length-decode, and inverse zig-zag coefficients.
3. Dequantize and apply inverse 2D DCT to each block.
4. Reassemble planes, upsample chroma, and convert YCbCr to RGB.
5. Crop padding and restore the original image dimensions.
6. Optionally apply an 8×8-boundary deblocking filter.
7. Optionally apply bilateral filtering to `Texture` blocks only. Do not filter `Flat` or `EdgeText` blocks.
8. Make post-processing independently switchable so its contribution can be measured.

## 3. Important codec design decision

The proposal asks for a complete encoder/decoder from scratch and standard JPEG-style entropy coding, but it does not fully specify a valid JPEG bitstream format or how adaptive per-block quantization metadata would be represented.

Before implementing entropy coding, inspect the repository and write down the intended format. If no compatible JPEG format is already implemented, first build a documented **custom lossily compressed bitstream** with:
- magic/version identifier;
- image dimensions and color/subsampling configuration;
- codec parameters needed for decoding;
- block classification and quantization-scale side information;
- coefficient coding payload;
- clear separation between header, side information, and entropy-coded data.

Implement deterministic round-trip encoding/decoding for this custom format first. Reusing standard JPEG tables or coding concepts does not make a custom stream a JPEG file. If standards-compliant JPEG output is required, treat that as a separate, explicit compatibility task.

## 4. Baselines and ablations

Implement the following comparable configurations using the same image preprocessing, transform, coefficient representation, and accounting conventions wherever possible:

1. **Fixed quantization:** one standard JPEG base matrix scaled by a global quality parameter; no local adaptation.
2. **Activity-only:** adaptive scaling from activity without structural class conditioning.
3. **Adaptive, no post-processing:** activity plus structural classes; deblocking and bilateral filtering disabled.
4. **Full pipeline:** adaptive quantization plus the enabled reconstruction filters.

Keep global quality / target rate settings comparable across methods. Report actual total bits, including header and per-block side information, not just coefficient payload size. If the custom entropy coder differs from JPEG's, disclose this and avoid attributing all gains solely to quantization.

## 5. Evaluation

Support three image categories:
- photographic images;
- document/text images;
- mixed-content screenshots or technical figures.

For each configuration, record:
- total bitstream bytes and bits per pixel (bpp);
- PSNR;
- SSIM;
- blocking-artifact metric, such as mean discontinuity across 8×8 boundaries;
- OCR character error rate on text-bearing images, when OCR tooling is available;
- side-information bits and their fraction of total size;
- encode/decode time as useful supplementary measurements.

Generate rate-distortion curves (PSNR and SSIM versus bpp), tables grouped by image category, class-map visualizations, reconstructed images, and representative crops. Compare post-processing on/off for artifact and quality metrics.

Do not compare methods at only one arbitrary setting. Sweep a documented range of quality/quantization settings and compare methods at matched bitrate or show full rate-distortion curves. Keep calibration and test sets separate. Record software versions, parameters, random seeds if any, and the exact image list.

## 6. Repository structure and tooling

Use the following top-level structure unless the existing repository has a good reason to differ. Keep modules cohesive and avoid unnecessary abstraction.

```text
.
├── AGENTS.md
├── README.md
├── pyproject.toml
├── uv.lock
├── encoder/
│   ├── __init__.py
│   ├── color.py          # RGB↔YCbCr, chroma filtering/subsampling
│   ├── blocks.py         # padding and 8×8 block extraction
│   ├── transform.py      # DCT-II and coefficient ordering
│   ├── activity.py       # gradient activity and edge density
│   ├── classify.py       # Flat / EdgeText / Texture labels
│   ├── quantization.py   # fixed, activity-only, and class-aware quantization
│   └── entropy.py        # coefficient scan, RLE, Huffman coding
├── decoder/
│   ├── __init__.py
│   ├── bitstream.py      # stream parsing and metadata validation
│   ├── reconstruction.py # dequantization, IDCT, planes and color reconstruction
│   └── filters.py       # optional deblocking and bilateral filters
├── evaluation/
│   ├── __init__.py
│   ├── metrics.py       # PSNR, SSIM, bpp, blocking and optional OCR metrics
│   ├── experiments.py   # reproducible sweeps and ablations
│   └── plots.py         # rate-distortion curves and class-map plots
├── lib/
│   ├── __init__.py
│   └── config.py        # shared configuration, constants, and data structures
├── data/
│   ├── calibration/     # local calibration images; do not commit datasets
│   └── test/            # local evaluation images; do not commit datasets
├── tests/
├── scripts/
└── results/             # generated outputs; normally ignored by Git
```

- Keep shared configuration, constants, and shared data structures in `lib/`. Do not use it as a miscellaneous dumping ground.
- Keep encoding logic in `encoder/` and decoding logic in `decoder/`; define the bitstream contract clearly and keep the writer/reader responsibilities separate.
- Keep evaluation and experiment orchestration in `evaluation/`, not inside codec modules.
- Configure imports and package discovery in `pyproject.toml` so root-level packages work reliably with `uv run`. Do not add a `src/` layout unless there is a specific reason to change the agreed structure.
- Use `uv` for dependency management. Suggested initial setup for a new repository:

  ```bash
  uv init --bare
  uv python pin 3.12
  uv add numpy scipy pillow scikit-image matplotlib
  uv add --dev pytest ruff
  ```

  Inspect the installed Python version and project requirements first; adjust versions or dependencies when needed. OCR libraries should remain optional unless the project explicitly requires them.
- Run project commands through `uv run`, for example `uv run pytest` and `uv run ruff check .`.
- Add `data/` and generated `results/` to `.gitignore`, except for small synthetic fixtures or intentionally versioned reports. Do not commit large datasets or generated image collections unless requested.

## 7. Implementation milestones

### Milestone 0 — Repository reconnaissance
- Inspect files, dependencies, and existing code.
- Write a brief implementation plan in the project README or a design note.
- Identify the bitstream strategy and resolve (or explicitly document) the activity-scale formula inconsistency.

### Milestone 1 — Reference image pipeline
- Implement RGB↔YCbCr conversion, chroma filtering/subsampling, padding, 8×8 block extraction, DCT/IDCT, and inverse plane assembly.
- Add unit tests for round trips, dimensions not divisible by 8, grayscale input if supported, and constant images.

### Milestone 2 — Activity and classification
- Implement and document gradient activity and edge density.
- Implement fixed-threshold classification and visualize class maps.
- Test flat blocks, sharp edges/text-like blocks, and textured blocks.

### Milestone 3 — Quantization
- Implement fixed-matrix quantization and activity-only scaling.
- Add class-conditioned frequency rules.
- Test scale bounds, positive quantization entries, finite values, and preservation behavior for EdgeText high frequencies.

### Milestone 4 — End-to-end codec
- Implement coefficient ordering and run-length/Huffman coding or the documented entropy format.
- Implement the matching decoder and metadata.
- Add encode→decode tests and malformed/truncated-stream tests.
- Verify that all metadata needed for decoding is actually serialized.

### Milestone 5 — Reconstruction filters
- Implement optional boundary-aware deblocking and texture-only bilateral filtering.
- Make each filter switchable independently.
- Measure their effect instead of assuming they improve quality.

### Milestone 6 — Evaluation and reporting
- Implement PSNR, SSIM, bpp, blocking metrics, optional OCR evaluation, experiment sweeps, and plots.
- Add scripts that reproduce all reported results from a configuration file.
- Generate a concise results report with limitations and failure cases.

## 8. Engineering requirements

- Use type hints and docstrings for public APIs.
- Use explicit configuration objects rather than scattered magic numbers.
- Validate image dimensions, array shapes, dtypes, quantization matrices, and bitstream fields.
- Use deterministic behavior by default.
- Keep CLI commands documented and provide helpful errors.
- Add unit tests and a small synthetic test suite that runs without downloading datasets.
- Avoid relying on external image codecs for the core adaptive quantization or bitstream implementation. Standard numerical libraries and established DCT/filter primitives are acceptable, consistent with the proposal.
- Keep dependencies minimal. If using optional libraries for SSIM or OCR, make their optional status clear and provide a fallback or skip behavior.
- Do not use OCR results as a substitute for image-quality metrics; report them as a separate task-level metric.

## 9. Definition of done

The project is ready for evaluation when:
- A user can encode and decode an image using the documented CLI.
- The decoded dimensions match the original dimensions.
- Fixed, activity-only, adaptive-without-filters, and full-pipeline configurations can be run reproducibly.
- Every result includes total bitrate including side information, PSNR, and SSIM (or a documented reason a metric is unavailable).
- Class maps and representative reconstructions can be generated.
- Tests cover the main numerical stages and end-to-end bitstream round trips.
- The README explains the algorithm, usage, parameters, limitations, and reproducible evaluation procedure.
- No performance claim is made without recorded measurements and a fair baseline comparison.

## 10. First task for the coding agent

Do not implement the entire project in one pass.

1. Inspect the repository and report its current structure, Python version, `pyproject.toml` / `uv.lock` status, and constraints.
2. Preserve the agreed top-level `encoder/`, `decoder/`, `evaluation/`, `lib/`, `data/`, `tests/`, and `results/` structure unless the repository already has a justified alternative.
3. Identify the most important unresolved design decisions, especially the activity-scale formula inconsistency and custom versus standards-compliant JPEG bitstream.
4. Propose a short phased plan tailored to the repository.
5. Then implement Milestone 1 only, with tests. Use `uv` and run tests with `uv run pytest`.
6. Report exactly what passed, failed, or remains unimplemented.
