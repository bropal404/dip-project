# Plan: finishing the project, extensions, and a stronger evaluation

Branch: `extensions-gopal`.
Status on 2026-11-25: the codec, filters, metrics, sweep and plots are implemented.
`uv run pytest` gives 231 passed and 1 skipped. `data/` and `results/` are empty.

The plan has four parts:

- **A. Finish the proposal.** Data, calibration, evaluation and report.
- **B. Four extensions.** Rate control, context-coded side info, a direction-aware EdgeText mask, and a demo.
- **C. Baselines and ablations.** TM5, the literal formula, a libjpeg reference line, and class stability.
- **D. Stronger evaluation.** Region-wise metrics, bit allocation, per-image statistics, a synthetic legibility test,
  a blocking metric that blur can't game, ringing, and threshold sensitivity.

Each phase ends with `uv run pytest` and `uv run ruff check .` passing. Git is run by the user (see `AGENTS.md`).

> **Ownership note.** `TODO.md` gives every file an owner. Phases 2, 3 and 5–7 change files owned by Ujjwal:
> `lib/sideinfo.py`, `encoder/pipeline.py`, `encoder/scale.py`, `evaluation/experiments.py` and `evaluation/plots.py`.
> Agree this with Ujjwal before merging.
> Phases 3 and 4 change the frozen `.gu` contract (header version 1 → 2), which needs both of you to agree.

---

## Phase 0: Housekeeping

- Add these to `.gitignore`: `*.ARW`, root-level `*.bmp`, `*.gu`, `*.jpeg`, `dev_response.txt`.
- Make `README.md` and `TODO.md` match the real state: no more "scaffolding only" or "Planned CLI".

## Phase 1: Dataset, Kodak only for now

**Scope decision (2026-11-25): only the photo category is evaluated on real images for now.**
The document and mixed-content sets are deferred until PDFs or screenshots are available.

- `scripts/make_dataset.py` downloads the Kodak Lossless True Colour suite: `kodim01`–`kodim24`, 768×512 PNGs, free for research use.
  - Each file is checked against a SHA-256 list stored in the script, then saved to `data/{calibration,test}/`.
  - The split is fixed and recorded in `data/manifest.csv`:
    - **calibration:** 6 images (kodim01, 05, 08, 13, 19, 23);
    - **test:** the other 18.
  - The calibration six were chosen up front to cover flat sky, fine texture and strong edges. They are never chosen by looking at results.
- **Synthetic text set (no user data needed).** `scripts/make_synthetic_text.py` renders known text with Pillow's bundled font:
  - font sizes 6–16 px, on white and on a textured background;
  - exact ground-truth `.txt` for each image;
  - a fixed seed;
  - written to `data/synthetic/` as category `text_synthetic`.

  This set drives the legibility test (D3) and the text-region metrics. It is **not** a substitute for real documents, and the report says so.
- `data/manifest.csv` columns: `path,category,split,reference`.
- Deferred: categories `document` and `mixed`. The manifest and scripts already accept them, so adding them later only needs new rows.
- Tesseract is installed (`/usr/bin/tesseract`). Add `pytesseract` as an optional `ocr` extra.

**What this means for the conclusions:** without real documents, the claim that adaptive quantization helps on documents
and mixed content stays **untested on real images**. The report will say so explicitly. The synthetic set gives
controlled evidence about text legibility only.

## Phase 2: Extension 1, rate control and matched-bitrate evaluation

- `encoder/ratecontrol.py`, `encode_to_target(rgb, cfg, target_bpp)`:
  - binary-searches the integer quality 1–100 and returns the highest quality whose total bpp is at or below the target;
  - if bpp isn't monotonic in quality, falls back to a linear scan of the bracketing interval;
  - returns `(bytes, info, achieved_bpp, quality)`;
  - raises a clear error if even quality 1 is above the target.
- CLI: `encode --target-bpp X`, which cannot be combined with `--quality`.
- Experiment config: a `target_bpps = [0.25, 0.5, 0.75, 1.0, 1.5]` sweep, in addition to the quality sweep.
- Tests: the achieved bpp is at or below the target, a target that's too small raises an error, and the search is deterministic.

## Phase 3: Extension 2, context-coded side information

- `lib/sideinfo.py` gets a `"context"` codec:
  - **Class:** coded with the context (left class, top class), giving 9 contexts.
  - **Scale index:** coded as the difference from the JPEG-LS (LOCO-I) median predictor, taken mod `n_scales`.
  - Symbols are coded with **per-image canonical Huffman tables**. Their code lengths are transmitted, and the builder in `encoder/entropy.py` is reused.
  - The encoder produces both codings and **keeps the smaller one**, so it is never worse than raw.
- Format v2: add `flags u8` to the header.
  - bit0 = side-info codec (0 raw, 1 context);
  - bit1 = directional EdgeText (Phase 4).
  - The decoder still reads v1 files, with flags taken as 0.
- Config: `side_info_coding = "raw" | "context" | "auto"`; the default is `"auto"`.
- Tests: round trips on random, constant and checkerboard maps; truncated and corrupted streams; v1 files still decode; `auto` is never larger than raw.

## Phase 4: Extension 3, direction-aware EdgeText mask

- `encoder/activity.py`: a per-block structure tensor built from the existing Sobel `gx, gy`:
  - `J = Σ [gx², gx·gy; gx·gy, gy²]`;
  - coherence `c = (λ1 − λ2)/(λ1 + λ2)`;
  - dominant angle θ.
- Direction label for each EdgeText block:
  - `MIXED` if `c < coherence_min`;
  - `HORIZONTAL_EDGES` if the gradient is mostly vertical;
  - `VERTICAL_EDGES` otherwise.
- `encoder/quantization.py`, `directional_mask(direction, band)`:

  | Direction | Kept at the unscaled quality matrix |
  |---|---|
  | Horizontal edges | Coefficients with `k_col ≤ band` |
  | Vertical edges | Coefficients with `k_row ≤ band` |
  | Mixed | Current zig-zag `edge_cutoff` rule |
  | All directions | The low/mid region is scaled exactly as now |

  Every other high-frequency coefficient gets the block's scale.
- Side info: 2 extra bits for **EdgeText blocks only**. The decoder reads the class first, so it knows when to read them. These bits are context-coded under Phase 3.
- Config: `edge_directional`, `coherence_min` (calibrated), `direction_band` (default 1).
- Tests:
  - horizontal stripes → `HORIZONTAL_EDGES`;
  - vertical stripes → `VERTICAL_EDGES`;
  - noise or checkerboard → `MIXED`;
  - the protected entries really are unscaled;
  - turning the flag off gives output byte-identical to Phase 3.
- Figure: the 8×8 DCT basis images with the protected set highlighted for each direction, plus a direction-map overlay.

## Phase 5: Baselines and ablations (part C)

- **TM5:** `scale_formula = "tm5"`, i.e. `(2A + A_avg)/(A + 2·A_avg)`, from MPEG-2 Test Model 5, run as an activity-only variant and cited as prior work.
- **Literal-formula ablation:** `scale_formula = "literal"`, the proposal's formula as printed.
- **libjpeg reference:** Pillow at the same qualities, drawn as a dashed line only and labelled as a different coder and container. It is never used as the main baseline.
- **Class stability:** class proportions and feature histograms for the calibration set against the test set (a proposal deliverable).
- **Side-info overhead:** fraction of the file against bpp, raw against context coding.

## Phase 6: Stronger evaluation (part D)

New module `evaluation/analysis.py`, plus extensions to `metrics.py`. Each metric is unit-tested on synthetic inputs with known answers.

**D1. Region-wise metrics: does adaptivity help where it's meant to?**
- PSNR and SSIM computed separately inside Flat, EdgeText and Texture blocks.
- The region map comes from **one shared reference classification**: the encoder analysis of the original image. Every method is scored on the same pixels.
- SSIM per region is the mean of the SSIM map over that region's pixels.

**D2. Bit allocation per class.**
- The entropy coder reports coded bits per block. This is an instrumentation hook only, and the bitstream doesn't change.
- Results are aggregated by class and include side info.
- Figure: a stacked bar chart of bits per class for each method at matched bpp, next to the D1 per-region PSNR. Together they show the mechanism.

**D3. Synthetic legibility test (text set).**
- Tesseract CER and word error rate for each font size × target bpp × method.
- Headline curve: **the minimum font size with CER ≤ 5%, against bpp**, one line per method.

**D4. Blocking metric that blur can't game.**
- Keep the existing `blocking_metric` for continuity.
- Add a GBIM-style ratio: the mean discontinuity at 8×8 boundaries divided by the mean discontinuity at non-boundary offsets. Global blur lowers both, so it doesn't win by default.
- Always reported next to EdgeText-region PSNR, so deblocking can't win by smearing edges.

**D5. Ringing metric.**
- Mean absolute error in a 1–3 px band around Canny edges of the original, excluding the edge pixels themselves.

**D6. Extra full-image metrics.**
- **Y-PSNR** becomes the primary PSNR.
- RGB PSNR, SSIM and MS-SSIM (5 scales, standard weights).
- GMSD (gradient magnitude similarity deviation): classical, gradient-based.
- No learned metrics.

**D7. Per-image statistics.**
- BD-rate and BD-PSNR (Bjøntegaard; cubic fit against log-rate, integrated over the overlapping rate range) per image, relative to `fixed`.
- Reported per category:
  - the median;
  - a bootstrap 95% CI (10 000 resamples, fixed seed);
  - the win count;
  - a paired Wilcoxon signed-rank p-value.
- Also computed on Y-PSNR, SSIM and MS-SSIM.
- Tested against a hand-computed BD example.

**D8. Threshold sensitivity.**
- Each calibrated threshold (`flat_activity_max`, `edge_text_edge_density_min`, `coherence_min`) is varied by ×{0.5, 0.75, 1, 1.25, 1.5}, one at a time.
- The change in BD-rate is reported on the **calibration set** (so the test set is never used for tuning) and on the test set.
- Figure: a tornado chart.

**Optional D9. Small subjective test.**
- Forced choice between two crops at matched bpp ("which is sharper or more readable?"), about 10 viewers.
- It uses the demo from Phase 8.
- Results are reported as preference percentages with a binomial CI.

## Phase 7: Calibration, then the full run

1. `scripts/calibrate.py` uses `data/calibration/` only (6 Kodak images plus the synthetic calibration split). It writes `results/calibration.json`, and the values are copied into `configs/experiment.toml`.
2. Configurations, all built with `CodecConfig.for_experiment`:

   | Name | Mode / formula | Extensions |
   |---|---|---|
   | `fixed` | fixed | — |
   | `tm5` | activity-only, TM5 | — |
   | `activity_only` | activity-only, inverse | — |
   | `literal` | adaptive, literal formula | — |
   | `adaptive_no_filters` | adaptive | — |
   | `full_pipeline` | adaptive + filters | — |
   | `+ctx` | adaptive | context-coded side info |
   | `+ctx+dir` | adaptive | context side info and directional mask |
   | `+ctx+dir+filters` | adaptive + filters | everything |

3. Sweeps: qualities 10–90 and target bpps of 0.25–1.5.
4. One command reproduces everything:
   `uv run python -m scripts.run_experiments configs/experiment.toml --out results/`.
5. Outputs:
   - `results.csv` and `run_manifest.json` (versions, parameters, image hashes, seeds);
   - RD curves;
   - BD tables with CIs and p-values;
   - region-wise PSNR and bit-allocation figures;
   - legibility curves;
   - blocking, GBIM and ringing with filters on and off;
   - overhead plots;
   - the sensitivity tornado;
   - class and direction maps;
   - crop panels at matched bpp.

## Phase 8: Extension 4, interactive demo

- `scripts/demo.py`, Gradio, added as an optional `demo` extra.
- Controls: choose or upload an image, a target-bpp slider, and a toggle for each extension.
- Panels: original, fixed, full adaptive, and the class/direction overlay.
- Live readouts: bpp, Y-PSNR, SSIM, and side-info percentage.
- A zoom box.
- If Gradio isn't installed, it exits with an install hint.

## Phase 9: Report

`report/report.md`, exported to PDF, with these sections:

1. Introduction and research question.
2. Related work: TM5, JPEG Part 3 variable quantization, Mixed Raster Content, DjVu. It states that activity adaptation is not new, and that the contribution is a controlled study plus three extensions.
3. Method, with the formula deviation stated.
4. The `.gu` format.
5. Extensions.
6. Evaluation methodology: the metrics, why region-wise, and the statistics.
7. Calibration and class stability.
8. Results: RD curves, BD tables, region-wise results and bit allocation, legibility, blocking, ringing, overhead.
9. Ablations and sensitivity.
10. Failure cases and negative results.
11. **Limitations:**
    - photo-only real data, with documents and mixed content deferred;
    - synthetic text is not real documents;
    - custom container;
    - luma-only adaptation;
    - per-image `A_avg`.
12. Reproducibility appendix.

**No claim goes in without a number from `results/`.**

---

## Order and effort

| Phase | Effort | Depends on |
|---|---|---|
| 0 Housekeeping | 0.5 h | — |
| 1 Kodak + synthetic text | 0.5 d | — |
| 2 Rate control | 0.5 d | — |
| 3 Context side info + format v2 | 1 d | — |
| 4 Directional mask | 1–1.5 d | 3 |
| 5 Baselines and ablations | 0.5 d | 2 |
| 6 Stronger evaluation | 1.5–2 d | 2 (D3 needs 1) |
| 7 Calibration and full run | 0.5 d plus run time | 1–6 |
| 8 Demo | 0.5 d | 2–4 |
| 9 Report | 1–2 d | 7 |

## Decisions still open

1. Is it OK to move the format to v2? This changes the frozen contract and needs Ujjwal's agreement.
2. Is it OK to edit Ujjwal-owned files, or should those changes go to them?
3. Is Gradio acceptable as an optional dependency for the demo?
4. Later: add real `document` and `mixed` images when they're available. No code changes are needed.

---

## Implementation status (2026-11-25)

All phases are implemented on `extensions-gopal`. Deviations from the plan above, and why:

| Plan item | What was done instead | Reason |
|---|---|---|
| Phase 3: per-image canonical Huffman for side info | Adaptive integer arithmetic coding (`lib/arith.py`), no tables transmitted | Huffman cannot go below 1 bit/symbol; the class alphabet has 3 symbols and is highly skewed. |
| Phase 3: default `side_info_coding = "auto"` | Default `"raw"`; extension configs set `"auto"` | Keeps the four proposal configurations exactly as specified, so the ablation isolates the extension. |
| Phase 1: Kodak split chosen "up front" | kodim01, 05, 08, 13, 19, 23 (fixed in `scripts/make_dataset.py`) | As planned. |
| D3: legibility threshold CER ≤ 5% | CER ≤ 10%, OCR on a 3× bicubic upscale | Tesseract already has 7–9% CER on the uncompressed 8 px text; 5% would measure OCR, not compression. |
| Phase 2/7: targets 0.25–1.5 bpp | 0.25–3.0 bpp | Text images need > 1.5 bpp before they become readable; unreachable targets are skipped per image. |
| Phase 7: calibrate filter parameters | Grid search on calibration images, maximizing mean Y-PSNR (`scripts/calibrate.py --filters`) | The first grid put both optima on its edge, so the grid was widened (still calibration-only). |
| Plots | Colours fixed per configuration and validated for colour-vision deficiency (adjacent pairs) | So the same config looks the same in every figure. |
