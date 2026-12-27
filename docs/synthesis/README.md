# The Invisible Defect: Beyond Reconstruction

### Full report · 72 pages

[Revised PDF](revised/The-Invisible-Defect-Revised.pdf) · [Analysis script](revised/study_analysis.py) · [Paired intervals](revised/paired-intervals.csv)

If the publisher links in the bibliography are unavailable, these copies cover the [MVTec AD dataset (Bergmann et al., 2019)](https://www.mvtec.com/fileadmin/Redaktion/mvtec.com/05_research_teaching/datasets/mvtec_ad.pdf), [PatchCore (Roth et al., 2022)](https://arxiv.org/abs/2106.08265) and [structural similarity (Wang et al., 2004)](https://www.cns.nyu.edu/pub/lcv/wang03-reprint.pdf).

Section 5.2 (PDF page 21) compares image AUROC on the same test images. Table 7 reports the mean difference across the 15 categories. For PatchCore minus VAE Adjusted the difference is +8.23 percentage points with a 95% percentile interval of 5.49 to 11.07. This interval describes image sampling within the observed classes and categories. It excludes variation across training runs. Appendix D (PDF page 58) shows training histories. Appendix F (pages 62–64) lists detections for each of the 73 product and defect combinations.

From the repository root, with the packages in `requirements.txt`, run

```bash
python docs/synthesis/revised/study_analysis.py
```

The script reads the fixed `outputs/comparison/all15/` tables. It checks all 75 image AUROCs, regenerates 64 comparisons and checks them against the companion CSV. Each row subtracts the second model from the first. The four macro rows average the 15 paired differences within each replicate before computing percentiles. To reproduce the draws, use NumPy 2.3.3 with seed 42, sorted categories and sample IDs, then 5,000 multinomial resamples of defective images followed by healthy images in each category. The same image weights apply to all five scores.

The script creates a new folder under `outputs/_local/` containing `paired-intervals.csv` and redraws of Figures 4 and 7 (`defect-area.pdf` and `paired-auroc.pdf`). Use `--out` to choose a new directory. The script and CSV were independently reconstructed from the archived scores and the published method. The editable LaTeX below belongs to the shorter synthesis.

### Scientific synthesis · 36 pages

[Report PDF](synthesis.pdf) · [LaTeX source](synthesis.tex)

The 36-page report starts with the joint comparison. Sections 8–12 cover the CAE pilots, the VAE, normal-score distributions, PatchCore border effects and the paired Bottle study. Appendix A lists detection and false-alarm counts for all 75 operating points. Appendices B and C give the evidence behind individual experiments. Appendix D compares training histories. Appendix E credits the original studies and links to the full reports.

### Technical appendices

- **B · CAE experiments and decision criteria** (PDF pages 28–31). [Omar’s study](../cae-paper/cae-paper.pdf) provides the [frozen SSIM comparison](../../models/cae/SSIM_EXPERIMENT.md), pilot criteria, [paired latent intervals](../../models/cae/LATENT_SCORING.md), [coarse maps](../../models/cae/results/coarse_rgb/comparison.json) and [dual-output checks](../../models/cae/results/combined/parity.json). Table 23 uses [60 RTX 4050 jobs](../../models/cae/results/combined/benchmarks.json). It summarizes median and P95 across category summaries separately.
- **C · ConvVAE errors and evaluation protocols** (PDF pages 32–34). For Table 24, pair the two Bottle scores in [per_image.csv](../../outputs/comparison/all15/per_image.csv) by full sample ID and count both, raw only, adjusted only and neither within each defect type. Table 25 averages the categories in each group from [Rime’s export](../../outputs/vae/run-all15/run.json) and [native pixel metrics](../../outputs/comparison/all15/pixel_metrics.csv). Table 26 separates the [individual notebook](../../models/vae/vae_mvtec_all15_pipeline.ipynb) from the [shared T4 benchmark](../../outputs/benchmarks/t4-002/overall.csv).

- **D · Training convergence and validation loss** (PDF page 35, printed page 33). Figure 21 plots all 3,492 epochs. The [30 selected checkpoints](selected_losses.csv) and [epoch histories](loss_history.csv) retain the original numeric precision. Read training and validation loss at the same epoch. The separate CPU fit on Bottle belongs to Section 12.

**Youssef Bouzine, Omar Jebbari, Rime Khazraoui and Houssam El Mezgueldi**

ENSA Tétouan  /  Deep Learning  /  MVTec AD  /  December 2026

> Custom PatchCore ranked defects best and gave the strongest average localization. At the validation cutoffs, it still missed 626 of 1,258 defective images. The reference CAE was fastest at a median of 2.14 ms per image.

### What could an inspector rely on?

We asked whether a system fitted to normal products could flag a defective image, show where the defect lies and return an answer quickly. We compared three methods on all 15 MVTec AD categories. Two scoring rules for each autoencoder gave five image scores. The VAE rules share one localization map, leaving four distinct map families.

### Table 1. Detection and localization across 15 categories

| Configuration | Image AUROC | Image AP | Recall | F1 | Pixel AUROC | Pixel AP |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| CAE Reference | 63.12 | 81.94 | 19.99 | 26.10 | 74.58 | 13.97 |
| CAE Adjusted | 73.16 | 88.11 | 30.91 | 38.72 | 67.33 | 15.73 |
| VAE Raw | 74.16 | 87.91 | 37.40 | 47.72 | 85.29 | 26.45 |
| VAE Adjusted | 78.62 | 89.86 | 38.04 | 47.75 | 85.29 | 26.45 |
| Custom PatchCore | 86.85 | 93.53 | 54.43 | 62.65 | 94.65 | 43.32 |

*All entries are percentages. Each category has equal weight. AP denotes average precision. Recall and F1 use the original category-specific cutoffs. Image and pixel AUROC measure ranking across thresholds.*

### The trade-off

Relative to the adjusted VAE, custom PatchCore gained 8.23 percentage points in image AUROC and 16.88 points in pixel AP. Its median latency was slightly lower on the same Tesla T4, while its largest GPU allocation was 278.47 MiB versus 74.50 MiB. The choice changes when memory is scarce or when a missed defect is especially costly.

### Study population

The 5,354 images included 2,903 normal training images, 726 normal validation images and 1,725 official test images. Of the test images, 467 were normal and 1,258 defective. The five scores produced 8,625 decisions on these same images. The five-way comparison uses the full 15-category runs, including for Bottle.

## Which method led on each product?

![Image AUROC and pixel average precision by category](figures/01_category_results.png)

*Figure 1. Outlines mark the largest value in each row within each panel. All cells use the same 0 to 100% scale. The macro row gives each category one vote. The VAE column represents the shared raw map.*

### Detection

Custom PatchCore led image AUROC on 10 categories. The adjusted VAE led on Cable, Grid, Toothbrush and Transistor. The adjusted CAE led on Screw. Some differences were small. On Cable the adjusted VAE scored 78.35% against 77.89% for PatchCore. This ordering is descriptive and could change on a new sample.

### Localization

Custom PatchCore led pixel AP on 13 categories. The VAE led on Grid and Hazelnut. Pixel AUROC also favored PatchCore in 13 categories, with different exceptions, Pill and Transistor. Pixel AP depends on how much of the image is defective, so comparisons within one category are particularly useful.

On Carpet, the adjusted CAE missed all 89 defects. PatchCore detected 70 and produced three false alarms among 28 normal images. Its pixel AP reached 51.2%, compared with 1.5% for the adjusted CAE. This category accounts for one of the clearest differences between patch matching and reconstruction in our study.

> On Grid, PatchCore reached 89.2% pixel AUROC but only 5.0% pixel AP. A high rank against the many normal pixels can coexist with poor precision among the highest responses.

## What changed after score adjustment?

![Paired change in image AUROC after adjusting each reconstruction score](figures/02_scoring_changes.png)

*Figure 2. Each point is adjusted minus reference or raw image AUROC in percentage points (pp). Both variants in each pair use the same category checkpoint. Positive values favor adjustment.*

### CAE  /  Omar Jebbari

The convolutional autoencoder (CAE) reconstructs RGB images and averages the largest 1% of pixel errors. Adjusting the map using normal training residuals improved image AUROC in 10 categories. Mean image AUROC rose by 10.04 points. The ten object categories gained 16.00 points on average, while the five textures lost 1.89. Pixel AUROC fell by 7.25 points, even as pixel AP rose by 1.75 points. The two localization metrics emphasize different parts of the ranking.

The largest CAE gain occurred on Toothbrush (+49.72 points), where the test set holds just 12 normal and 30 defective images. The same adjustment reduced image AUROC on all five textures. These results describe the observed categories, with no independent replication of the group difference.

### VAE  /  Rime Khazraoui

The variational autoencoder (VAE) decodes the latent mean and combines intensity, structural and edge errors. The raw score uses the 99.5th percentile. The adjusted score averages the top 1% after location-specific normalization. It improved image AUROC in 12 categories, with a mean gain of 4.46 points. On Hazelnut it fell from 94.82% to 63.75%, and detections fell from 42 to 5 of 70 defective images.

> Adjustment changed both the VAE normalization and the way pixels were combined. This comparison cannot separate their contributions. Both configurations retain the same exported localization map.

## When does a good ranking miss a defect?

![Validation and test score distributions on Grid, Screw and Leather](figures/03_fixed_cutoffs.png)

*Figure 3. Each dot is an image. The vertical axis is the model score in its own units. The dashed line is the frozen cutoff. Counts below each group show scores strictly above the cutoff. Horizontal jitter separates overlapping points.*

### Two ways an alarm rule can fail

On Grid, the adjusted VAE ranked defective images above normal images with 97.83% AUROC, yet only 20 of 57 defects crossed the cutoff. The adjusted CAE showed a similar pattern on Screw, with 95.22% AUROC and 16 detections in 119 defective images. Neither case produced a false alarm.

On Leather, every normal test image exceeded the adjusted VAE cutoff. The scores for these 32 images were higher than those typically seen on normal validation images. The data establish a shift in observed scores. They do not identify its physical cause.

### Table 2. Test decisions at the frozen cutoffs

| Configuration | Detected | Missed | False alarms | Correct normal |
| --- | ---: | ---: | ---: | ---: |
| CAE Reference | 247 | 1,011 | 43 | 424 |
| CAE Adjusted | 334 | 924 | 47 | 420 |
| VAE Raw | 418 | 840 | 64 | 403 |
| VAE Adjusted | 414 | 844 | 53 | 414 |
| Custom PatchCore | 632 | 626 | 29 | 438 |

*These are counts across individual images. PatchCore recall is 632/1,258 = 50.24% when images receive equal weight. The 54.43% in Table 1 gives each category equal weight. Both use the same decisions.*

The adjusted VAE produced 11 fewer false alarms than the raw VAE, but also detected four fewer defects overall. Its higher macro recall reflects the equal weight assigned to small and large categories.

### Table 3. Which defects did only one rule detect?

| Pair (A vs B) | Both | A only | B only | Neither |
| --- | ---: | ---: | ---: | ---: |
| PatchCore vs VAE Adjusted | 329 | 303 | 85 | 541 |
| VAE Adjusted vs VAE Raw | 319 | 95 | 99 | 745 |
| CAE Adjusted vs CAE Reference | 227 | 107 | 20 | 904 |

Each row covers the same 1,258 defective images matched by full path. Section 4.1 also compares false alarms on the 467 normal images. All five rules missed 481 defects, including 93 on Pill, 80 on Screw and 77 on Capsule. The two CAE scores share a reconstruction and the two VAE scores share a map, so five matching decisions do not constitute independent confirmation.

## Small defects and the location of the peak

![Detection and peak-hit rates within each native mask area band](figures/04_defect_size.png)

*Figure 4. Each marker uses all defective images in that band as its denominator. A peak hit means at least one pixel tied for the global maximum lies in the native mask. An alert and a peak hit can occur on different images. The connecting line shows their rate difference.*

### Table 4. How often did both conditions hold?

| Configuration | Under 0.1% | 0.1% to under 1% | 1% or more | All defects |
| --- | ---: | ---: | ---: | ---: |
| CAE Reference | 1 / 17 | 48 / 482 | 132 / 759 | 181 / 1,258 |
| CAE Adjusted | 1 / 17 | 52 / 482 | 193 / 759 | 246 / 1,258 |
| VAE Raw | 2 / 17 | 72 / 482 | 235 / 759 | 309 / 1,258 |
| VAE Adjusted | 2 / 17 | 75 / 482 | 219 / 759 | 296 / 1,258 |
| Custom PatchCore | 4 / 17 | 161 / 482 | 364 / 759 | 529 / 1,258 |

*This descriptive count requires both an alert and a peak hit on the same defective image. A single peak does not measure how well the map covers the defect.*

Of the 632 defective images flagged by PatchCore, 529 had a peak inside the annotation and 103 had all peaks outside. On a further 264 defective images a peak was inside the mask but the score fell at or below the cutoff.

### Why the smallest band needs care

PatchCore flagged 10 of 17 images below 0.1% mask area. It placed a maximum inside the mask in six and met both criteria in four. The VAE map had ten peak hits, yet each VAE score flagged only two images. Seven cases came from Capsule, seven from Pill, two from Leather and one from Screw. The mix of categories and the small denominator limit conclusions about size.

### Defect type also matters

PatchCore detected all 42 broken bottles and 18 of 21 contaminated bottles. In Pill, it detected 15 of 25 color defects and none of 26 cracks. Grouping these cases by size alone would hide those differences.

## Reading the maps beside the decisions

![Four real test images with native contours and exported anomaly maps](figures/05_case_maps.png)

*Figure 5. Cyan outlines trace the native annotation. Each map uses its own minimum and maximum to show spatial detail. Brightness is relative within one map. VAE captions list raw then adjusted decisions. Each example is file 000 from the indicated test folder, selected to illustrate contrasting outcomes.*

**Bottle and Carpet.** On the small break, both adjusted scores miss an image that both raw scores flag. All four maps put a peak inside the mask. Only PatchCore flags the Carpet color defect. The VAE still reaches 76.4% pixel AP on this individual image.

**Grid and Leather.** All five scores miss the broken grid. The CAE and VAE peaks fall inside the mask while the PatchCore peak is outside. The normal Leather image triggers all four reconstruction scores. PatchCore correctly leaves it unflagged.

**How to read a bright region.** The grid image illustrates why a visible peak can coexist with a miss. Its location depends on the pattern within that image. The decision depends on the score relative to a cutoff learned from other images. The original scores determine every caption.

## What does inference cost?

![Median and 95th-percentile latency with peak GPU allocations](figures/06_inference_cost.png)

*Figure 6. Tesla T4, FP32, batch one. Each latency summary pools three passes over 1,725 test images. GPU memory is the highest peak allocation tracked by PyTorch across 15 categories.*

### Table 5. Timing and memory under the shared protocol

| Configuration | Median ms | P95 ms | Images/s | GPU MiB | RAM MiB |
| --- | ---: | ---: | ---: | ---: | ---: |
| CAE Reference | 2.142 | 2.865 | 440.86 | 10.93 | 1,351.45 |
| CAE Adjusted | 2.873 | 7.163 | 292.06 | 10.93 | 1,351.78 |
| VAE Raw | 7.871 | 12.039 | 113.94 | 74.50 | 1,542.15 |
| VAE Adjusted | 7.871 | 11.531 | 115.77 | 74.50 | 1,543.81 |
| Custom PatchCore | 7.463 | 10.296 | 127.56 | 278.47 | 1,451.97 |

*Serial throughput uses mean latency. RAM is the largest worker peak RSS including setup, libraries and prepared inputs. The GPU column excludes CUDA allocations outside PyTorch's counters.*

### What the timer includes

Each category and configuration ran in a fresh process. Ten normal validation images warmed up each worker. The synchronized timer started with the prepared image in CPU memory and stopped when the score and map were back on the CPU. Loading, decoding, resizing and export were excluded. Larger categories contribute more observations to the pooled latency.

### Choosing under constraints

The reference CAE had the lowest median in all 15 categories. PatchCore took 3.48 times as long at the pooled median. Its peak GPU allocation ranged from 61.31 MiB to 278.47 MiB, with the largest peak on Hazelnut. The two VAE medians agree to three decimals. A single T4 session gives limited evidence about small speed differences or full production throughput.

The GPU figures also depend on the category. The sampled bank stores 3,763 descriptors for Toothbrush and 24,539 for Hazelnut. A deployment budget also needs memory for the CUDA runtime and image processing outside the measured worker.

## What the evidence supports

> Custom PatchCore is the strongest starting point for joint detection and localization in this study. The reference CAE sets the speed baseline. Before using either for inspection, the team would need an acceptable miss rate and false-alarm budget for each product.

### How we kept the comparison consistent

For each category we split normal training IDs about 80/20 with seed 42. All methods used the full frame at 224 x 224. For n validation scores the one-based cutoff rank was min(n, ceil(0.95 x (n + 1))). Only scores strictly above the cutoff triggered an alert. Calibration scores also determined the cutoff, so their exceedance rate cannot independently estimate test false alarms.

Youssef aligned the exported predictions by image ID. The common evaluator resized each continuous heatmap bilinearly to the original mask resolution and pooled all test pixels within category, including normal images. The VAE-only export instead evaluates resized masks. The main comparison uses native masks. Appendix C compares both protocols. VAE pixel AUROC is 85.29% on native masks and 85.25% in the individual study.

### Scope of the three methods

Omar's two CAE scores reuse identical weights. His separate coarse-map experiment reported 20.01% macro pixel AP, versus 13.97% for the reference. It remains exploratory and outside the five timed configurations. The Carpet architecture pilot retained 3,136 latent values while changing geometry and other settings. The [Bottle width study](../../notebooks/cae_bottleneck_bottle.ipynb) separately retrained two CAEs on the same split. It changed the latent count from 3,136 to 1,568 at a fixed 14 × 14 spatial resolution.

In that [paired comparison](../../outputs/bottle-width-demo/summary.csv), both models flagged 38 of 83 images. CAE-8 detected 34 of 63 defects with four false alarms. CAE-16 detected 32 with six false alarms. Both missed 15 of 21 contamination cases. This single-seed result is specific to Bottle and is excluded from the five main configurations and T4 timings.

Rime's VAE and Omar's CAE learned from normal product images. Houssam's custom PatchCore used an ImageNet-pretrained ResNet-18, features from layers 2 and 3 and a random 10% sample of normal patch descriptors. It scores the maximum interpolated nearest-neighbor distance. This differs from the proposed Anomalib implementation. External pretraining also limits attribution of the performance gap to the scoring method alone.

### Validation replay

A validation replay reproduced 3,592 of 3,630 decisions. All 38 changes occurred at exact ties in the saved scores. All 3,555 decisions away from a tie agreed. The team retained the original strict rule and the original test results.

### Limits and next experiment

The team explored some scoring variants after inspecting test results. These comparisons are exploratory. One split and one fitted run per recipe cannot quantify training variability. Repeated timings reuse the same images. Upsampling cannot recover detail lost at 224 x 224.

On Grid, a PatchCore maximum touched the border in 54 of 57 defective images. In 53 of those images no maximum hit the mask. This association suggests a follow-up experiment. Predefine an edge-aware scoring rule, calibrate on separate normal data and evaluate once on new images, including defects at the edge. Keep the current thresholds and results fixed.

---

### Evidence and reproduction

The common evaluation and timing records come from [project snapshot abf55a8](https://github.com/youssefbouzine20/the-invisible-defect/tree/abf55a8b86fddd45db4c7f7bcbc74b061c179eda). The timing study used t4-002 exclusively. The earlier Bottle pilot and the incomplete timing run are excluded.

| Material | Evidence |
| --- | --- |
| Table 1 and Figures 1-2 | [Macro results](../../outputs/comparison/all15/macro.csv), [image scores by category](../../outputs/comparison/all15/image_metrics.csv), [pixel metrics](../../outputs/comparison/all15/pixel_metrics.csv) |
| Figure 3 and Tables 2–3 | [All decisions](../../outputs/comparison/all15/per_image.csv), [VAE validation scores](../../outputs/vae/run-all15/predictions.csv), [CAE validation scores](../../outputs/cae/adjusted-cae16/predictions.csv) |
| Figure 4 and Table 4 | [Size bands](../../outputs/comparison/all15/by_size.csv), [defect types](../../outputs/comparison/all15/by_defect.csv), [per-image records](../../outputs/comparison/all15/per_image.csv). Count each defective row where both alert and peak_hit are true for a given configuration. |
| Figure 5 | [Export folders and mask protocol](../../docs/experiment_protocol.md), [visual examples](figures/05_case_maps.pdf) and [border diagnostics](../../outputs/comparison/cae_vs_patchcore/boundary.csv). Test folders are bottle/broken_small, carpet/color, grid/broken and leather/good. |
| Figure 6 and Table 5 | [Overall timing](../../outputs/benchmarks/t4-002/overall.csv), [category timings](../../outputs/benchmarks/t4-002/by_category.csv), [runtime settings](../../outputs/benchmarks/t4-002/protocol.json) |
| Team evidence | [Omar's CAE study, pp. 5 and 7-8](../cae-paper/cae-paper.pdf), [Rime's VAE study, pp. 1-4](../../models/vae/REPORT_VAE.pdf), [VAE mask processing](../../models/vae/dataset.py), [Houssam's PatchCore design](../../models/patchcore/README.md) |

To rebuild the report, run `tectonic synthesis.tex` from `docs/synthesis/` or compile twice with XeLaTeX. Keep `category_rows.tex`, the PDF and PNG exhibits in `figures/`, and the [ENSA Tétouan logo](https://ensate.uae.ac.ma/wp-content/uploads/2025/10/logo.png) beside the TeX file. The instructor and academic year follow the [Deep Learning course page](https://anassbelcaid.github.io/deeplearning-course/index.html).

From the project root, run `python docs/synthesis/figures.py` in the existing environment to regenerate the [PNG and PDF figures](figures/). The script only reads saved study results and images. It replaces the six matching figure pairs.

Run `python docs/synthesis/diagnostics.py` from the repository root with ReportLab installed to regenerate Figures 13 and 19 and the rows for Table 3 and Appendix A in `category_rows.tex`. It checks the 8,625 saved decisions against the 75 fixed cutoffs and prints the category omission analysis from Section 14.1. No training or recalibration is involved.

Figures 7 and 14 are archived [Bottle width exhibits](../../outputs/bottle-width-demo/). Figures 8–10 reproduce [Omar’s inpainting, latent and fusion plots](../cae-paper/figures/). Figures 11–12 reproduce [Rime’s Bottle training curve and contamination example](../../models/vae/figures/). Figures 15–16 reproduce Omar’s SSIM and coarse RGB comparisons. Figures 17, 18 and 20 reproduce Rime’s Bottle scores, small break and per-category timing. Figure 19 redraws her image and pixel AUROCs by category using the original resized-mask values. The [CAE and PatchCore notebook](../../notebooks/cae_vs_patchcore.ipynb) documents the leave-one-out and border diagnostics.

Run `python docs/synthesis/convergence.py` from the project root with ReportLab to rebuild [Figure 21](figures/convergence.pdf) and the checkpoint summary from the history CSV. [The script](convergence.py) selects the first minimum validation loss per network and category. To recover the history CSV from scratch, use `python docs/synthesis/convergence.py --extract` first. This optional step requires PyTorch, both CAE checkpoint folders and the local VAE weights and histories in `checkpoints/vae/run-all15/<category>/`. The CSV is sufficient for a public rebuild.

Figure 5 uses images from Bergmann et al., [MVTec AD](https://www.mvtec.com/research-teaching/datasets/mvtec-ad), 2019. The composites add mask outlines, maps and decision labels. The dataset and adapted image panels are distributed under [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/).
