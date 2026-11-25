# Plan: finishing the project and adding the extensions

Status on 2026-11-25: the codec, filters, metrics, sweep and plots are implemented.
`uv run pytest` gives 231 passed and 1 skipped. `data/` and `results/` are empty.

This plan covers three things:

- **A. Finish the proposal.** Data, calibration, evaluation and report.
- **B. Four extensions.** Rate control, side-info compression, a direction-aware EdgeText mask, and a demo.
- **C. Extra analysis.** BD-rate, a TM5 baseline, the literal-formula ablation, overhead against image size, and negative results.

Each phase ends with `uv run pytest` and `uv run ruff check .` passing.

> **Ownership note.** `TODO.md` gives every file an owner. Phases 2, 3, 5 and 6 change files owned by
> Ujjwal: `lib/sideinfo.py`, `encoder/pipeline.py`, `encoder/scale.py`, `evaluation/experiments.py`
> and `evaluation/plots.py`. Agree this with Ujjwal before merging.
> Phases 2 and 3 also change the frozen `.gu` contract (header version 1 → 2), which needs both of you to agree.

---

## Phase 0: Branch and housekeeping

- Create the branch `extensions` from the current `gopal` state. The user runs git; see `AGENTS.md`.
- Add these to `.gitignore`: `*.ARW`, root-level `*.bmp`, `*.gu`, `*.jpeg`, `dev_response.txt`.
  The three RAW files total 69 MB and shouldn't be in git.
- Make `README.md` and `TODO.md` match the real state: no more "scaffolding only" or "Planned CLI".

## Phase 1: Dataset (proposal section 5, a blocker for every result)

Three categories, each split into calibration and test sets that never overlap:

| Category | Source | Calibration | Test |
|---|---|---|---|
| `photo` | Kodak Lossless True Colour suite (24 PNGs, free for research use), plus your own ARW files converted with `tobmp` | 4 | 10 |
| `document` | Text PDFs (lecture notes, papers, forms) rendered with `pdftoppm -r 150`. **The OCR reference text comes from `pdftotext`, so CER has ground truth without manual typing.** | 4 | 10 |
| `mixed` | Screenshots (IDE, web pages, slides with figures) and technical figures; for OCR, reference `.txt` files typed by hand for 5 of the test images | 4 | 10 |

- New script `scripts/make_dataset.py`:
  - renders the PDFs to PNG, crops each page to at most 1024 px and writes the matching `.txt`;
  - writes `data/manifest.csv` with the columns `path,category,split,reference`;
  - assigns splits deterministically (sorted file list with a fixed seed), and records the seed.
- Tesseract is installed (`/usr/bin/tesseract`). Add `pytesseract` as an optional `ocr` extra.
- Images stay out of git. The manifest and the script are committed, so anyone can rebuild the set.

## Phase 2: Extension 1, rate control and matched-bitrate evaluation

**Goal:** `--target-bpp 0.5` produces a file at or just under 0.5 bpp. This makes the proposal's "OCR at matched bitrate" claim exact.

- `encoder/ratecontrol.py`, `encode_to_target(rgb, cfg, target_bpp)`:
  - binary-searches the integer quality 1–100 and returns the highest quality whose total bpp is at or below the target;
  - if bpp isn't monotonic in quality, falls back to a linear scan of the bracketing interval;
  - returns `(bytes, info, achieved_bpp, quality)`;
  - raises a clear error if even quality 1 is above the target.
- CLI: `encode --target-bpp X`, which cannot be combined with `--quality`.
- `evaluation/experiments.py`: a new sweep axis `target_bpps = [0.25, 0.5, 0.75, 1.0, 1.5]`, in addition to the quality sweep.
- Tests: the achieved bpp is at or below the target, a target that's too small raises an error, and the search is deterministic.

## Phase 3: Extension 2, context-coded side information

**Goal:** fewer bits for class and scale, measured against the flat 6 bits per block.

Neighbouring blocks have strongly correlated classes and scale indices.

- `lib/sideinfo.py` gets a second codec, `"context"`:
  - **Class:** coded with the context (left class, top class), giving 9 contexts.
  - **Scale index:** coded as the difference from the prediction `median(left, top, left+top−topleft)`, the LOCO-I/JPEG-LS predictor, taken mod `n_scales`.
  - Symbols are coded with **per-image canonical Huffman tables**. Their code lengths are transmitted, and the Huffman builder in `encoder/entropy.py` is reused.
  - The **encoder writes both codings and keeps the smaller one**, so it is never worse than raw.
- Format v2: add `flags u8` to the header.
  - bit0 = side-info codec (0 raw, 1 context);
  - bit1 = directional EdgeText (Phase 4).
  - The decoder still reads v1 files, with flags taken as 0.
- Config: `side_info_coding = "raw" | "context" | "auto"`; the default is `"auto"`.
- Tests: round trips on random, constant and checkerboard maps; truncated and corrupted streams; v1 files still decode; `auto` is never larger than raw.
- Reported result: side-info bits per block and fraction of the file, raw against context, per category and per quality.

## Phase 4: Extension 3, direction-aware EdgeText mask

**Goal:** protect only the DCT coefficients that match each text block's edge direction, and quantize the rest more coarsely.

- `encoder/activity.py`: a per-block structure tensor built from the existing Sobel `gx, gy`:
  - `J = Σ [gx², gx·gy; gx·gy, gy²]`;
  - coherence `c = (λ1 − λ2)/(λ1 + λ2)`;
  - dominant gradient angle θ.
- Direction label for each EdgeText block:
  - `MIXED` if `c < coherence_min`;
  - `HORIZONTAL_EDGES` if the gradient is mostly vertical;
  - `VERTICAL_EDGES` otherwise.
- `encoder/quantization.py`, `directional_mask(direction, band)`:

  | Direction | Kept at the unscaled quality matrix |
  |---|---|
  | Horizontal edges | Coefficients `(k_row, k_col)` with `k_col ≤ band`, i.e. vertical frequencies |
  | Vertical edges | Coefficients with `k_row ≤ band` |
  | Mixed | Current zig-zag `edge_cutoff` rule (unchanged) |
  | All directions | The low/mid region is scaled exactly as now |

  Every other high-frequency coefficient gets the block's scale, which is coarser. That's where the saving comes from.
- Side info: 2 extra bits for **EdgeText blocks only**. The decoder knows the class first, so it knows when to read them. These bits are context-coded under Phase 3.
- Config: `edge_directional: bool`, `coherence_min` (calibrated), `direction_band` (default 1).
- Tests:
  - synthetic horizontal stripes → `HORIZONTAL_EDGES`;
  - vertical stripes → `VERTICAL_EDGES`;
  - checkerboard or noise → `MIXED`;
  - the protected coefficients really keep the unscaled entries;
  - turning the flag off reproduces Phase 3 output byte for byte.
- Report figure: the 8×8 DCT basis images with the protected set highlighted for each direction, plus a direction-map overlay on a document.

## Phase 5: Extra analysis and baselines

- **TM5 baseline:** `scale_formula = "tm5"`, i.e. `(2A + A_avg)/(A + 2·A_avg)`, from MPEG-2 Test Model 5. It's cited as prior work and run as an activity-only variant.
- **Literal-formula ablation:** `scale_formula = "literal"`, the proposal's formula as printed.
- **BD-rate and BD-PSNR** in `evaluation/bdrate.py` (Bjøntegaard; cubic fit of PSNR against log-rate, integrated over the overlapping range):
  - one number per method and category, relative to `fixed`;
  - also BD-rate on SSIM;
  - tested against a hand-computed example.
- **Overhead against image size and rate:** the side-info fraction plotted against bpp and image area, showing where adaptivity stops paying for its side info.
- **External sanity reference:** Pillow/libjpeg at the same qualities, plotted as a dashed reference line only and clearly labelled as a different entropy coder and container.
- **Classification stability:** class proportions and histograms of the features, calibration set against test set (a proposal deliverable).

## Phase 6: Calibration, then the full evaluation

1. Run `scripts/calibrate.py` on `data/calibration/` only. It chooses:
   - `flat_activity_max`;
   - `edge_text_edge_density_min`;
   - `coherence_min`;
   - the deblocking and bilateral parameters.

   The results go to `results/calibration.json`, and the values are copied into `configs/experiment.toml`.
2. Final configurations, all built with `CodecConfig.for_experiment`:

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

3. Both sweeps: qualities 10–90 and target bpps of 0.25–1.5.
4. One command reproduces everything:
   `uv run python -m scripts.run_experiments configs/experiment.toml --out results/`.
5. Outputs:
   - `results.csv` and `run_manifest.json` (versions, parameters, image hashes);
   - RD curves for PSNR and SSIM per category;
   - BD-rate tables;
   - OCR error rate against bpp, and a matched-bpp table;
   - blocking metric with filters on and off;
   - side-info overhead plots;
   - class and direction maps;
   - crop panels for flat, text and texture regions at matched bpp.

## Phase 7: Extension 4, interactive demo

- `scripts/demo.py`: a Gradio app, added as an optional `demo` extra so the core dependencies don't change.
- Controls:
  - choose or upload an image;
  - a target-bpp slider;
  - a toggle for each extension.
- Panels: original, fixed, adaptive with all extensions, and the class/direction overlay.
- Live readouts: bpp, PSNR, SSIM, and side-info percentage.
- A zoom box for small text.
- If Gradio isn't installed, it exits with a clear install hint.

## Phase 8: Report

`report/report.md`, exported to PDF, with these sections:

1. Introduction and research question.
2. Related work: TM5, JPEG Part 3 variable quantization, Mixed Raster Content, DjVu. It says plainly that activity adaptation is not new, and that the contribution is a controlled study plus three extensions.
3. Method, with the formula deviation stated.
4. Format.
5. Extensions.
6. Calibration and classification stability.
7. Results: RD curves, BD-rate tables, OCR at matched bpp, blocking, overhead.
8. Ablation table: the contribution of each component.
9. Failure cases and negative results.
10. Limitations: custom container, luma-only adaptation, per-image `A_avg`, the size of the test set.
11. Reproducibility appendix.

**No claim goes in without a number from `results/`.**

---

## Order and rough effort

| Phase | Effort | Depends on |
|---|---|---|
| 0 Housekeeping | 0.5 h | — |
| 1 Dataset | 0.5 d (you supply PDFs and screenshots) | — |
| 2 Rate control | 0.5 d | — |
| 3 Context side info + format v2 | 1 d | — |
| 4 Directional mask | 1–1.5 d | 3 (format flags) |
| 5 Analysis and baselines | 0.5–1 d | 2 |
| 6 Calibration and evaluation | 0.5 d plus run time | 1–5 |
| 7 Demo | 0.5 d | 2–4 |
| 8 Report | 1–2 d | 6 |

Phases 2 and 3 can run in parallel with Phase 1. Results and the report need the data.

## Decisions to confirm before starting

1. Is it OK to move the format to v2? This changes the frozen contract and needs Ujjwal's agreement.
2. Is it OK to edit Ujjwal-owned files, or should those changes go to them?
3. Is the dataset plan OK: Kodak, PDFs you choose, and your screenshots?
4. Is Gradio acceptable as an optional dependency for the demo?
