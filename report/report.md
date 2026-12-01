# Adaptive DCT-Based Image Compression Using Classical Activity and Edge Analysis

**Final report.** Ujjwal Gupta, Gopal Kataria. Date: 2026-11-25.

> All numbers come from `results/` (regenerate it with
> `uv run python -m scripts.run_experiments configs/experiment.toml --out results/`). The tables are under
> `results/tables/` and the figures are copied into `report/figures/`.
> No claim in this report is made without a recorded measurement.

## 1. Research question

Does **class-conditioned adaptive quantization** improve rate–distortion performance and text legibility over
fixed-matrix JPEG-style quantization and over activity-only scaling?

Each 8×8 block is labelled Flat, EdgeText or Texture from its gradient activity and edge density, and its
quantization matrix is scaled according to that class.

**Short answer, on our data: no.**

- At equal total bitrate, side info included, every adaptive variant of the proposal is **worse** than fixed quantization on photos.
  - The worst case is BD-rate +38%; the best is +5%. Every one of 18 images agrees.
  - The same holds for every metric: Y-PSNR, SSIM, MS-SSIM, GMSD and EdgeText-region PSNR.
- On synthetic text the adaptive variants are at best **equal** to fixed, and no variant improves OCR legibility.
- The region-wise and bit-allocation measurements show *why* (§6.2).
- Three extensions are implemented and measured:
  - **context-coded side info**: a clear, significant gain over plain adaptive;
  - **direction-aware EdgeText mask**: a small loss;
  - **rate control**: used for every matched-bitrate result.
- **The diagnosis motivated a fourth extension that does work: bi-level text blocks (§6.8).**
  - Mechanism: a text block may be coded as two grey levels and a context-coded binary mask instead of DCT
    coefficients, whenever that has lower rate-distortion cost.
  - On text, against fixed quantization:
    - BD-rate **−12.1%** on Y-PSNR and **−24.4%** on SSIM, better on 16 of 16 images (p = 3·10⁻⁵);
    - at 1 bpp, the OCR character error rate halves (0.35 → 0.18) and the smallest legible font drops from 12 px to 10 px.
  - On photos, Y-PSNR is unchanged (−0.2%), with a small cost on GMSD (+4%).
- **Held-out real images (§6.9)**: 50 real scans, 30 mixed text+picture pages and 30 GUI screenshots, with
  parameters frozen.
  - Bi-level blocks win on 107 of 110 images, but the pre-registered EdgeText-gated version gains only
    −1.2% to −2.7% BD-rate on Y-PSNR.
  - The ungated variant gains −5% to −12% on Y-PSNR and −19% to −25% on SSIM.
  - Region-wise, on human-annotated regions, picture regions improve as well; they are not sacrificed.
  - The proposal's adaptive quantization is worse than fixed on all three real sets.

## 2. Related work and novelty

Activity-adaptive quantization is not new:

- MPEG-2 Test Model 5 (TM5) scales each macroblock's quantizer by the normalized activity `(2A + Ā)/(A + 2Ā)`.
- JPEG Part 3 added per-block variable quantization.
- Compound-document coders separate text from pictures: Mixed Raster Content (ITU-T T.44) and DjVu.

Our contribution is therefore **not** a new coder. It has three parts:

1. A controlled, from-scratch ablation study. Every configuration shares the same transform, entropy coder and
   container, and is evaluated with per-image BD statistics, region-wise metrics and OCR.
2. Four extensions, each measured as its own ablation. The fourth, **bi-level text blocks** (§4.4, §6.8), is the
   new idea. Our classical analysis now selects *how* a block is represented, not just how finely it is quantized.
   - It reuses known ingredients:
     - block truncation coding (Delp & Mitchell 1979), with Lloyd-Max levels (Lloyd 1957);
     - JBIG-style context modelling of the mask (ITU-T T.82);
     - a Lagrangian mode decision (Shoham & Gersho 1988).
   - Its closest relatives are MRC/DjVu, which separate text from pictures as whole *layers*, and the palette mode
     of HEVC screen-content coding.
   - What we add, to our knowledge, is the combination inside a JPEG-style 8×8 codec: a per-block bi-level
     alternative, chosen by rate-distortion cost, with its mask context-coded across neighbouring blocks.
3. A diagnosis of *why* the adaptive rule fails here, using bit-allocation and "free side-info" oracle measurements.

TM5 is included as the prior-work baseline.

## 3. Method

The codec is written from scratch in Python with numpy and scipy, as specified in the proposal. Full reference:
[DOCS.md](../DOCS.md).

**Pipeline:**

1. RGB → YCbCr (BT.601).
2. 3×3 Gaussian low-pass, then 4:2:0 subsampling.
3. Edge-replication padding to 8×8 blocks.
4. Level shift and orthonormal DCT-II.
5. Quantization.
6. JPEG-style zig-zag, DC DPCM, AC run/size symbols and Annex K Huffman tables, inside a **custom `.gu`
   container**. It is not a JPEG file. The decoder inverts every step.

**Block analysis** is done on the original luma:

- **Activity A:** mean Sobel gradient magnitude.
- **Edge density E:** the fraction of Canny edge pixels.
- **Class rule:**
  - A ≤ `flat_activity_max` → Flat;
  - else E ≥ `edge_text_edge_density_min` → EdgeText;
  - else Texture.

**Scale.**

- **Formula deviation.** The proposal's text says low-activity blocks get scale < 1. Its printed formula
  `2Ā/(A+Ā)` does the opposite. We use the reciprocal, `(A+Ā)/(2Ā)` ("inverse"), as the main method, and run the
  printed formula ("literal") as an ablation.
- Flat blocks are capped at scale ≤ 1.
- **EdgeText blocks** scale only zig-zag positions < 28 (u+v ≤ 6), so their high frequencies keep the unscaled matrix.
- Scales are quantized to 16 log-spaced values in [0.5, 4]. The side info (2-bit class + 4-bit index per block)
  is stored in the file and **counted in every bpp**.

**Post-filters** are applied at decode time:

- H.264-style deblocking with thresholds α and β;
- a bilateral filter applied **only to Texture blocks**.

**Calibration.** The thresholds and filter parameters were chosen on the calibration split only
(`scripts/calibrate.py`, [calibration.json](calibration.json)):

| Parameter | Value | Method |
|---|---|---|
| `flat_activity_max` | 38.87 | Otsu on log(1+A), all blocks |
| `edge_text_edge_density_min` | 0.219 | Otsu on E, non-flat blocks |
| `coherence_min` (extension 3) | 0.535 | Otsu on coherence, EdgeText blocks |
| deblocking α, β | 40, 6 | grid search, max mean Y-PSNR |
| bilateral σ_r | 30 | grid search, max mean Y-PSNR |

The first filter grid put both optima on its edge, so it was widened, still using calibration images only.
The calibration gains from the filters were small: +0.04 dB for deblocking and +0.28 dB for bilateral.

## 4. Extensions

1. **Rate control** (`--target-bpp`, [encoder/ratecontrol.py](../encoder/ratecontrol.py)). A binary search over
   quality finds the highest setting with total bpp ≤ target. All "matched bitrate" results use it.
2. **Context-coded side info** (format v2, [lib/sideinfo.py](../lib/sideinfo.py), [lib/arith.py](../lib/arith.py)).
   - An adaptive integer arithmetic coder codes:
     - the class with a (left, top) context;
     - the scale index as its residual against the JPEG-LS median predictor;
     - the direction against the previous one.
   - `auto` keeps the smaller of raw and context coding, so it is never worse.
   - Arithmetic coding replaced the planned Huffman coding, because Huffman cannot go below 1 bit per class symbol.
3. **Direction-aware EdgeText mask.** A per-block structure tensor labels EdgeText blocks as horizontal, vertical
   or mixed. Only the matching DCT columns or rows (0..1) of the high band keep the unscaled matrix, and the rest
   are quantized more coarsely. This costs 2 extra side-info bits per EdgeText block.
   See ![DCT masks](figures/dct_directional_masks.png)

4. **Bi-level text blocks** (`bilevel = true`; [encoder/bilevel.py](../encoder/bilevel.py),
   [lib/bilevel.py](../lib/bilevel.py); `FLAG_BILEVEL`). It addresses the failure found in §6.2: the DCT is a poor
   basis for step edges. A stroke spreads over all 64 coefficients and rings (Gibbs) when they are quantized.
   - **Fit.** A 2-level Lloyd-Max quantizer of the block's pixels, i.e. 2-means clustering. The threshold is set
     halfway between the two levels, and each level is set to the mean of its side; 4 iterations.
   - **Code.** The mask is coded with the existing arithmetic coder. Each pixel's probability depends on a
     10-pixel causal template, as in JBIG. Regular strokes cost well under 1 bit per pixel. The two levels use
     adaptive 8-bit models.
   - **Decide.** A block switches if `SSE_bl + λ·R_bl < SSE_dct + λ·R_dct`. The rate R_bl comes from a dry run of
     the same coder. λ = m·(ln 2/6)·median(Q)², the high-rate slope of a uniform quantizer. m = 0.1 was
     calibrated on the 10 calibration images; it is an interior optimum of {0.05, …, 2}.
   - **Gate.** Only EdgeText blocks may switch. The `_all` configuration removes the gate as an ablation.
   - **Decoder.** It paints `hi`/`lo` over the decoded luma. A bi-level block keeps only its DC in the DCT
     payload, so DC prediction is unchanged.
   - The mode is independent of the quantization mode: `fixed_bilevel` and `adaptive_ctx_bilevel`.

An interactive Gradio demo (`uv run python -m scripts.demo`) compares fixed and adaptive at a matched bitrate.

## 5. Evaluation protocol

**Data.** The split is fixed in `scripts/make_dataset.py` and listed in `data/manifest.csv`.

| Category | Calibration | Test |
|---|---|---|
| photo (Kodak, SHA-256 checked) | kodim01, 05, 08, 13, 19, 23 | 18 others |
| text_synthetic (generated, exact ground truth) | 8 and 12 px, white and textured background, sentences A | 6–16 px, white and textured, sentences B (16 images) |

**Held-out real images (added 2026-11-26, §6.9).** Three public sets, in a separate manifest
(`data/manifest_real.csv`, built by `scripts/real_datasets.py`; every source image is pinned by SHA-256).
The selection rules were fixed before any codec ran on them, and **no parameter was re-tuned**: the codec
block is copied verbatim from the Kodak + synthetic calibration, so these results measure generalisation.

| Category | Source | Test | Ground-truth regions |
|---|---|---|---|
| scan | FUNSD: real scanned business forms, 8-bit grey, ~760×1000 | 50 (official test split) | word boxes → text |
| mixed_page | DocLayNet: rendered PDF pages with ≥ 1 picture and text (patents, papers, reports, laws, manuals), 1024×1024 | 30 | layout boxes → text / picture |
| screenshot | ScreenSpot-v2: real mobile, web and desktop GUI screenshots, centre-cropped to ≤ 1024×1024 | 30 (10 per platform) | none |

Each set also has a 6-image calibration split, which is not used by any result here. ScreenSpot files that
are JPEGs renamed to `.png` (already lossy) were excluded by rule. The synthetic set remains the
controlled evidence about legibility; OCR was not run on the real sets (FUNSD reading order makes full-page
CER unreliable).

**Configurations.** All are built from the same codec and listed in `configs/experiment.toml`.

| Config | Description |
|---|---|
| `fixed` | Baseline: no adaptation |
| `activity_only` | Activity scaling, no classes |
| `tm5` | Activity-only with the TM5 formula (prior work) |
| `literal` | Adaptive with the proposal's printed formula |
| `adaptive_no_filters` | The proposed method |
| `full_pipeline` | The proposed method with post-filters |
| `adaptive_ctx` | + extension 2 (context-coded side info) |
| `adaptive_ctx_dir` | + extension 3 (directional mask) |
| `adaptive_ctx_dir_filters` | Both extensions with post-filters |
| `fixed_deblock` | Fairness check: deblocking on fixed streams |
| `literal_ctx` | Printed formula with cheap side info |
| `libjpeg` | Pillow at the same quality; **external reference only** (different container and coder) |

**Sweeps.**

- Quality 10–90 in steps of 10, for RD curves and BD statistics.
- Rate-controlled targets of 0.25–3 bpp, for matched-bitrate tables and OCR.

**Metrics.**

- Full-image: Y-PSNR (primary), RGB PSNR, SSIM, MS-SSIM, GMSD.
- Artifacts: a GBIM-style blocking ratio (boundary steps ÷ other steps, so blur cannot game it), and ringing
  (error 1–3 px from Canny edges of the original).
- **Region-wise** Y-PSNR and SSIM inside the Flat, EdgeText and Texture blocks of one **shared reference class
  map** per image.
- **Coded bits per class.**
- OCR CER and WER: Tesseract 5 on a 3× bicubic upscale. "Legible" means CER ≤ 10% at that font size and every
  larger one.

**Statistics.**

- BD-rate uses PCHIP interpolation, computed **per image**.
- We report the median, a bootstrap 95% CI (10⁴ resamples, seed 0), the win count, and the Wilcoxon signed-rank p.
- BD-rate < 0 means fewer bits at equal quality.

## 6. Results

### 6.1 Rate–distortion

Per-image BD-rate vs `fixed`, Y-PSNR (`results/tables/bd_vs_fixed.md`). A config "wins" on an image when its
BD-rate there is below 0.

| Config | Photo median [95% CI] | Photo wins | Text median [95% CI] | Text wins |
|---|---|---|---|---|
| activity_only | +38.5% [34.4, 49.4] | 0/18 | +9.0% [7.8, 10.4] | 0/16 |
| tm5 (prior work) | +25.3% [22.5, 30.0] | 0/18 | +7.4% [6.7, 8.3] | 0/16 |
| literal | +12.2% [10.5, 13.0] | 0/18 | +6.8% [5.8, 8.4] | 0/16 |
| **adaptive_no_filters** | **+29.7%** [24.5, 38.6] | 0/18 | **+4.7%** [4.2, 5.2] | 0/16 |
| full_pipeline | +36.8% [29.0, 42.6] | 0/18 | +0.4% [−0.5, 0.9] (p = 0.63) | 6/16 |
| adaptive_ctx | +23.3% [19.0, 31.8] | 0/18 | +2.2% [1.9, 3.0] | 1/16 |
| adaptive_ctx_dir | +24.9% [22.7, 34.5] | 0/18 | +4.1% [3.1, 4.6] | 0/16 |
| adaptive_ctx_dir_filters | +31.7% [25.7, 36.1] | 0/18 | −0.7% [−1.3, 0.4] (p = 0.23) | 9/16 |
| literal_ctx | +5.1% [4.2, 5.7] | 0/18 | +4.6% [3.3, 6.4] | 0/16 |

- On photos every difference is significant (p = 7.6·10⁻⁶).
- SSIM, MS-SSIM, GMSD and EdgeText-region PSNR give the same ranking. With filters, text SSIM is the exception:
  `full_pipeline` reaches −7.0% and everything-on reaches −9.4%, winning on 16/16 images.

![RD proposal](figures/rd_y_psnr_proposal.png)
![RD extensions](figures/rd_y_psnr_extensions.png)

At matched bitrate (0.5 bpp, photos):

| | Y-PSNR | SSIM |
|---|---|---|
| fixed | 31.69 dB | 0.844 |
| adaptive | 29.68 dB | 0.817 |
| adaptive_ctx | 30.16 dB | 0.831 |
| libjpeg | sits on the fixed curve, which confirms the baseline is a fair JPEG-like coder | |

### 6.2 Why: where the bits go

![bit allocation](figures/bit_allocation_0p5.png)
![region quality](figures/region_quality_0p5.png)

**Photos at 0.5 bpp** (`results/tables/bit_allocation.md`):

| | EdgeText bits | EdgeText PSNR | Flat bits | Flat PSNR | Side info |
|---|---|---|---|---|---|
| fixed | 0.200 bpp | 28.1 dB | 0.101 bpp | 37.7 dB | 0 |
| adaptive | 0.134 bpp | 25.6 dB | 0.110 bpp | 38.0 dB | 0.094 bpp (19% of the budget) |

The reasons:

1. **Edges are high-activity blocks.** The inverse rule gives them scale > 1, so their low and mid frequencies
   are quantized more coarsely. Keeping their *high* band unscaled does not compensate.
2. **The freed bits go to Flat blocks**, where they buy almost nothing. On text, Flat-region PSNR rises by
   2.5 dB, but those blocks are blank paper, while the strokes lose 0.9 dB.
3. **Side info is expensive at low rates.** Raw coding costs 0.094 bpp, which is 28% of the file at quality 10
   ([overhead](figures/side_info_overhead.png)).

**Oracle diagnostic** (`bd_vs_fixed_no_side_info.md`): what if side info were free?

- **Inverse adaptive** is still +15.1% on photos. Its allocation itself is worse than uniform quantization.
- **The proposal's printed (literal) formula**, which gives busy blocks *finer* steps, reaches +0.1% [−0.8, 0.6].
  That is break-even: its allocation matches uniform quantization, and the side-info cost (+5% with context
  coding) is what makes it lose.

This matches classical high-rate theory: for MSE-type metrics, a uniform step across blocks is near-optimal.
Activity masking (TM5, inverse) trades objective quality for a perceptual effect that none of PSNR, SSIM,
MS-SSIM or GMSD credits.

### 6.3 Extensions

Per-image BD-rate (Y-PSNR) vs `adaptive_no_filters` (`bd_extensions_vs_adaptive.md`):

| Extension | Photo | Text | Notes |
|---|---|---|---|
| Context side info | **−5.8%** [−6.2, −4.6] | **−2.3%** [−2.6, −2.2] | wins on every image (p < 10⁻⁴). Side info falls from 0.094 to 0.051 bpp (photos) and 0.044 bpp (text). |
| Context + directional | −3.9% | −1.1% | the directional mask *gives back* about 2 points of the context-coding gain |

On EdgeText-region PSNR, the directional variant is no better than plain adaptive on text (8/16 wins, p = 0.27).
Its saving on high frequencies does not pay for the 2 extra side-info bits plus the lost detail.

**Rate control** hits the target in every case: achieved bpp ≤ target, with the mean 1–5% below the
target, because quality steps are discrete (`matched_bitrate.md`).

### 6.4 Post-filters

![filters](figures/filter_effect.png)

**Photos** (`filters_full_pipeline.md`):

- **Deblocking clearly removes grid artifacts.** The blocking ratio falls from 11.9 to 4.1 at 0.25 bpp and from
  1.99 to 1.43 at 0.5 bpp. Y-PSNR improves by up to 0.35 dB at ≤ 0.5 bpp.
- **Above 1 bpp the filters hurt.** The bilateral filter smooths real texture: Texture-region PSNR drops from
  37.3 to 34.3 dB at 2 bpp. A fixed σ_r calibrated at qualities 20–60 is wrong at high rates; it should scale
  with the quantizer step.

**Synthetic text.** The filters help at every rate (ringing falls from 14.1 to 13.0 at 1.5 bpp). That is why
`full_pipeline` closes the gap to fixed (BD +0.4%, n.s.).

**Fairness check:**

- Deblocking alone on *fixed* streams (`fixed_deblock`) changes Y-PSNR by only −0.1% to +0.2%, but improves
  SSIM by 1.6% on photos.
- So the text gain is mostly the **Texture-only bilateral filter**, which needs the class map. This is the one
  place where class information measurably helps.

### 6.5 Text legibility (OCR)

![legibility](figures/legibility_proposal.png)

- Uncompressed, OCR reads ≥ 8 px text (CER ≤ 10%).
- At matched bitrate, `fixed` is as legible as, or more legible than, every adaptive variant (`legibility.md`):

  | Bitrate | Smallest legible font, fixed | Smallest legible font, adaptive |
  |---|---|---|
  | 1.5 bpp | 10 px | 12 px (plain and with filters) |
  | 3 bpp | 8 px | 8–9 px |

- Mean CER at 1.5 bpp: fixed 0.207, adaptive 0.231, everything-on 0.220.
- **The EdgeText rule does not protect legibility at matched rate**, for the reason in §6.2: stroke blocks lose
  low- and mid-frequency bits.

### 6.6 Robustness: sensitivity and class stability

![sensitivity](figures/sensitivity.png)

**Sensitivity.** Each threshold was scaled ×0.5 to ×1.5, one at a time (`tables/sensitivity.md`).

- **No setting brings adaptive below fixed.** The best photo value is +11.8% on calibration and +25.0% on test.
- `flat_activity_max` barely matters.
- A lower EdgeText threshold, or a higher coherence threshold (fewer directional blocks), helps slightly, which
  is consistent with §6.2–6.3.
- So the negative result is not an artefact of the calibrated thresholds.

![class stability](figures/class_stability.png)

**Class stability.** Text is stable between splits (EdgeText 38% → 44%). Photos are not:

- the calibration photos have 45% EdgeText blocks, against 26% on test;
- they have 30% Flat blocks, against 51% on test.

The six calibration images were chosen for edges and texture, so they over-represent them. Absolute BD values
also differ between splits (+12.9% calibration vs +25.8% test). With a 6-image calibration set, the
representativeness of calibration is a real limitation.

### 6.7 Qualitative

![class map](figures/classmap_photo_kodim14.png)
![photo crops](figures/crops_photo_kodim14_edge_text_0p5bpp.png)
![text crops](figures/crops_text_synthetic_text_white_10px_edge_text_1p5bpp.png)

At 0.5 bpp the adaptive reconstructions of edge regions are visibly blockier than fixed, which is consistent
with the measured 2.5 dB EdgeText-region loss. More panels are in `results/qualitative/`.

### 6.8 Bi-level text blocks

Per-image BD-rate vs `fixed` (quality sweep; `bd_bilevel_vs_fixed.md`). Median [95% CI], wins out of n, Wilcoxon p:

| Config | Category | Y-PSNR | SSIM | MS-SSIM | GMSD |
|---|---|---|---|---|---|
| `fixed_bilevel` | text (16) | **−12.1%** [−14.5, −10.8], 16/16, p=3·10⁻⁵ | **−24.4%** | **−19.7%** | **−19.8%** |
| `fixed_bilevel` | photo (18) | −0.2% [−0.4, +0.0], 12/18 | +0.2% | +1.2% | +4.0% |
| `adaptive_ctx_bilevel` vs `adaptive_ctx` | text | **−11.4%**, 16/16 | −22.8% | −18.9% | −16.4% |
| `adaptive_ctx_bilevel` vs `adaptive_ctx` | photo | −1.0%, 18/18 | +1.0% | +2.8% | +5.7% |
| `fixed_bilevel_all` (no class gate) | text | **−17.6%** | −38.7% | −37.2% | −32.4% |
| `fixed_bilevel_all` (no class gate) | photo | −1.4% | −2.5% | +0.4% | +8.7% |

At matched bitrate (text, test split, means; `matched_bitrate.md`):

| Target bpp | Config | Y-PSNR (dB) | Ringing | OCR CER | Smallest legible font, white / textured |
|---|---|---|---|---|---|
| 1.0 | fixed | 20.2 | 17.4 | 0.35 | 12 / 12 px |
| 1.0 | fixed + bi-level | **23.6** | **11.5** | **0.18** | **10 / 10 px** |
| 1.5 | fixed | 22.9 | 13.1 | 0.21 | 10 / 10 px |
| 1.5 | fixed + bi-level | **25.4** | **9.6** | **0.14** | **9 / 9 px** |
| 0.5 | fixed | – | – | – | illegible / illegible |
| 0.5 | fixed + bi-level | – | – | – | 14 / 14 px |

How the mode is used, mean share of luma blocks coded bi-level (`bilevel_usage.md`):

| Category | 0.5 bpp | 1 bpp | 2 bpp |
|---|---|---|---|
| Text | 42% | 40% | 14% |
| Photos | 3.5% | 1.7% | 0.2% |

The mode disappears on its own at high rates, where the DCT error becomes smaller than the two-level error.

![RD curves, bi-level](figures/rd_y_psnr_bilevel.png)
![Legibility, bi-level](figures/legibility_bilevel.png)
![Crops at 1.5 bpp](figures/crops_bilevel_text_synthetic_text_white_10px_1p5bpp.png)
![Blocks coded bi-level](figures/bilevel_map_text_synthetic_text_white_10px.png)

Findings:

- **The gain is the representation, not the quantizer.** At the same bitrate, the bi-level blocks
  - remove ringing around strokes (−34% at 1 bpp),
  - and the DCT bits they free go to the remaining blocks: in the crop example (text_white_10px, 1.5 bpp) the rate controller picks quality 38 instead of 22
    at 1.5 bpp.
- **Photos lose nothing on PSNR but a little on gradient metrics.** A two-level block posterizes a soft
  edge, which GMSD (+4%) and MS-SSIM (+1.2%) notice.
- **The class gate is too conservative (honest negative result).** Removing the gate and letting the RD test
  decide for every block is *better* on every text metric and on photo PSNR and SSIM. Its costs:
  - photo GMSD gets worse (+8.7% vs +4.0%);
  - encoding takes twice as long (3.2 s vs 1.6 s per photo).

  The EdgeText classifier was calibrated for quantization, not for this mode, and it misses many text blocks.
  We report the pre-registered EdgeText-gated configuration as the headline and did not switch to the better
  one after seeing the test results. Tuning the gate is future work and must be done on the calibration split.
- Encoding takes about 2.2× longer (Python per-pixel context model); decoding cost is negligible.

### 6.9 Held-out real images: scans, mixed-content pages, screenshots

Generated by `uv run python -m scripts.run_experiments configs/experiment_real.toml --out results/real/
--skip-sensitivity` (tables in `results/real/tables/`). Per-image BD-rate vs `fixed`, median, wins out of n.
All Wilcoxon p < 10⁻⁵ unless shown.

| Config | Metric | scan (50) | mixed_page (30) | screenshot (30) |
|---|---|---|---|---|
| `fixed_bilevel` (headline, EdgeText-gated) | Y-PSNR | **−1.6%**, 50/50 | **−1.2%**, 29/30 | **−2.7%**, 28/30 |
| | SSIM | **−6.4%**, 50/50 | **−4.6%**, 30/30 | **−4.8%**, 28/30 |
| | GMSD | −2.4%, 47/50 | +0.3%, 13/30 (p = 0.79) | −3.0%, 23/29 |
| `fixed_bilevel_all` (no class gate) | Y-PSNR | **−6.3%**, 50/50 | **−5.3%**, 30/30 | **−12.5%**, 28/30 |
| | SSIM | **−22.1%**, 50/50 | **−18.7%**, 30/30 | **−25.0%**, 28/30 |
| | GMSD | −8.8%, 49/50 | −3.9%, 26/30 | −13.7%, 27/29 |
| `adaptive_ctx` (proposal + context coding) | Y-PSNR | +3.2%, 0/50 | +8.5%, 1/30 | +14.6%, 0/30 |
| `libjpeg` (external reference) | Y-PSNR | +3.3%, 0/50 | +2.4%, 0/30 | – |

**Region-wise** (`bd_regions_vs_fixed.md`). Rate is the whole-file bpp, and quality is the Y-PSNR inside the
human-annotated region. The masks come from the datasets' word and layout annotations, not from our classifier:

| Config | Region | scan | mixed_page |
|---|---|---|---|
| `fixed_bilevel` | text | −1.6%, 50/50 | −1.2%, 29/30 |
| | picture | – | **−1.7%, 29/30** |
| | background | −1.8%, 50/50 | −2.1%, 29/30 |
| `fixed_bilevel_all` | text | −5.3%, 50/50 | −4.8%, 29/30 |
| | picture | – | **−6.1%, 29/30** (SSIM −22.0%) |
| | background | −9.2%, 50/50 | −11.2%, 30/30 |
| `adaptive_ctx` | text | +3.5%, 0/50 | +9.2%, 1/30 |
| | picture | – | +7.2%, 3/30 |

At 0.5 bpp, mixed pages, means (`matched_regions.md`): text-region PSNR is 26.10 dB for fixed, 26.36 dB with
gated bi-level and 26.95 dB ungated. Picture-region PSNR is 31.86 dB, 32.29 dB and 33.05 dB.

![Text-region PSNR vs bpp, real data](figures/real_rd_psnr_gt_text.png)
![Picture-region PSNR vs bpp, real data](figures/real_rd_psnr_gt_picture.png)

Findings:

- **The bi-level gain transfers to real data, but the gated version is much smaller than on synthetic
  text.** It is −1.2% to −2.7% Y-PSNR here, against −12.1% on synthetic text, although it wins on 107 of 110
  images. The gate explains the gap: on real pages only 5–9% of blocks are coded bi-level at 0.25–0.5 bpp
  (`bilevel_usage.md`), against 40% on synthetic text. The EdgeText classifier, calibrated on Kodak and clean
  rendered text, misses most text blocks in grey scans and small UI fonts.
- **The ungated ablation is confirmed on independent data.** §6.8 found the class gate too conservative on
  the test split, and we did not switch the headline config after seeing that. These 110 images were never
  used for any decision, and they show the same thing at a larger scale: −5% to −12% Y-PSNR and −19% to −25%
  SSIM, winning on 108 of 110 images. On real documents and screenshots, letting the RD test decide for every
  block is the better design. The cost is about 2× slower encoding.
- **Mixed content: the mode does not damage pictures.** Bi-level blocks never hurt the annotated picture
  regions; picture-region PSNR *improves* (−1.7% gated, −6.1% ungated). The RD decision keeps photo-like
  blocks in DCT mode, and the bits saved on text are spent everywhere. Caveat: DocLayNet "Picture" boxes are
  often charts, diagrams and logos rather than photographs, and the Kodak photo results (§6.8) remain the
  evidence for natural images.
- **The proposal's class-conditioned quantization fails on real data too.** `adaptive_ctx` is worse than
  fixed in every category and every region (+3% to +15%), which matches §6.1. Its largest loss is on
  screenshots, whose large flat areas get the coarsest scale.
- Our fixed baseline is 2–3% better than libjpeg (4:2:0, standard tables, `optimize=False`), so the
  comparison baseline is not a weak strawman. The difference comes from the container and the coder, not
  from quantization.
- Screenshots do not reach the 2 and 3 bpp targets: the rate controller lands at 1.3–1.7 bpp, the most these
  mostly flat images need.

## 7. When does adaptivity help?

| Change | Effect, on our data |
|---|---|
| Activity/class scaling (proposal, inverse) | **Never better** than fixed on any objective metric or on OCR |
| Printed (literal) formula | About break-even, *if* side info were free |
| Context coding | Always helps, by roughly halving the overhead |
| **Bi-level text blocks** (RD-selected) | **−12% BD-rate on text (16/16), CER halved at 1 bpp; photos neutral on PSNR** |
| Texture-only bilateral filter | Real gain on textured text images, roughly SSIM −7% BD at ≤ 3 bpp; hurts photos above 1 bpp |

## 8. Failure cases and negative results

- The core hypothesis is rejected on these data and metrics (§6.1–6.2).
- The directional mask is a net loss (§6.3).
- The EdgeText gate of the bi-level mode is too conservative: the ungated ablation is better on text (§6.8),
  and on the held-out real images the gated gain shrinks to −1% to −3% (§6.9).
- The bi-level mode costs a little GMSD and MS-SSIM on photos (§6.8).
- The post-filters degrade photos above 1 bpp (§6.4).
- The calibration photos are not representative of the test photos (§6.6).
- OCR can only measure legibility above the OCR engine's own floor (8 px).

## 9. Limitations

- **Real data is evaluated for rate–distortion only (§6.9).** OCR legibility comes from synthetic images only.
  The DocLayNet pages are rendered from PDFs, not scanned. Screenshots are centre crops, and they have no
  region annotations. No real-data calibration was run, by design, so a gate tuned on the real calibration
  splits is untested.
- Only luma is adapted; `Ā` is per image; there are 6 calibration photos.
- `.gu` is a custom container. Its sizes are comparable across our configs (same coder) but not byte-for-byte
  with `.jpg` files; libjpeg is a reference line only.
- Huffman tables are fixed (Annex K). Per-image optimized tables would benefit all configs equally.
- All quality metrics are objective. Perceptual benefits of activity masking, if any, are not measured.
  A small subjective test (plan D9) was not run.

## 10. Reproducibility

```bash
uv sync --all-extras
uv run python -m scripts.make_dataset
uv run python -m scripts.calibrate --manifest data/manifest.csv --filters --bilevel --out results/calibration.json
uv run python -m scripts.run_experiments configs/experiment.toml --out results/
# held-out real images (§6.9): FUNSD + DocLayNet-small + 30 ScreenSpot-v2 files (~360 MB download cache)
uv sync --extra realdata
uv run python -m scripts.real_datasets
uv run python -m scripts.run_experiments configs/experiment_real.toml --out results/real/ --skip-sensitivity
```

- `results/manifest.json` records the package and Tesseract versions, the image SHA-256 hashes and the full
  config.
- The codec is deterministic, the synthetic text uses seed 20261125, and the bootstrap uses seed 0.
- The tests (`uv run pytest`) cover every numerical stage and the bitstream round trips, including truncation
  and corruption.
