# Coarse RGB scoring across MVTec AD

## Protocol fixed before evaluation

The Carpet and Tile denoising pilot motivated a transfer check on the original 15 frozen CAEs. Use their archived RGB reconstruction residuals and one scoring rule for every category. Average over an eight-pixel footprint with separable weights `[0.5, 1, 1, 1, 1, 1, 1, 1, 0.5] / 8`. Sample on the same grid as the pilot at pixels 0, 8, …, 216. Replicate the input at the filter boundary and bilinearly interpolate between grid centers, extending the last value through pixel 223. Pool the largest 502 values of the resulting 224 × 224 map for the image score.

The primary comparison is coarse RGB versus the corresponding raw RGB output from the same checkpoint and image. Include the published location-adjusted CAE as the team reference. Primary localization metric is native-resolution pixel AP. Main detection metric is image AUROC. Include image AP, pixel AUROC, and paired stratified 95% image AUROC intervals from 5,000 image resamples per category. Report category-level results and unweighted category means for all categories, objects, textures, Carpet and Tile, and the other 13. Compare the shared evaluator's median per-image AP in the bands below 0.1%, 0.1% to below 1%, and at least 1% defect area. Only Bottle uses the shared validation threshold.

Benchmark raw, GPU-native location-adjusted, and GPU-native coarse scoring with identical checkpoint and reconstruction precision on the RTX 4050. Use ten healthy validation warm-ups and three ordered test passes at batch size one. Time from the prepared CPU tensor to the CPU-ready score and heatmap. Measure peak process RAM and peak PyTorch-allocated GPU memory in a fresh process per category and scorer. Rotate scorer order across categories. Treat the comparison as exploratory because development has already used the official test splits.

## Transfer results

Cells list raw / location-adjusted / coarse RGB. Each mean gives equal weight to the categories it includes.

| Subset | Image AUROC | Image AP | Pixel AUROC | Pixel AP |
| --- | ---: | ---: | ---: | ---: |
| All 15 | 0.6312 / 0.7316 / 0.6320 | 0.8194 / 0.8811 / 0.8226 | 0.7458 / 0.6733 / 0.7898 | 0.1397 / 0.1573 / 0.2001 |
| 10 objects | 0.6046 / 0.7646 / 0.5800 | 0.7952 / 0.8937 / 0.7894 | 0.7972 / 0.6922 / 0.8395 | 0.1567 / 0.1829 / 0.2026 |
| 5 textures | 0.6843 / 0.6654 / 0.7358 | 0.8677 / 0.8558 / 0.8888 | 0.6430 / 0.6354 / 0.6902 | 0.1058 / 0.1060 / 0.1950 |
| Carpet and Tile | 0.4502 / 0.4261 / 0.4874 | 0.7563 / 0.7463 / 0.7744 | 0.4768 / 0.4579 / 0.4190 | 0.0433 / 0.0424 / 0.0524 |
| Other 13 | 0.6590 / 0.7786 / 0.6542 | 0.8291 / 0.9019 / 0.8300 | 0.7872 / 0.7064 / 0.8468 | 0.1546 / 0.1749 / 0.2228 |
| Grid, Leather, and Wood | 0.8405 / 0.8250 / 0.9015 | 0.9420 / 0.9289 / 0.9651 | 0.7539 / 0.7538 / 0.8710 | 0.1475 / 0.1484 / 0.2900 |

Pixel AP increased over raw on all 15 categories and exceeded location-adjusted on 13. Leather had the largest gain over raw, from 0.282 to 0.534. Pixel AUROC increased over raw on 13 categories, with decreases on Carpet and Tile. Their pixel AP gains on the original checkpoints were smaller than the gains on the denoising checkpoints. On the original Tile CAE, for example, pixel AP rose from 0.071 to 0.083 and image AUROC rose from 0.577 to 0.586. The full tables and paired intervals are in the notebook and result snapshot.

Image AUROC rose against raw on nine categories, tied on Toothbrush, and declined on five. The exploratory paired 95% intervals for the change exclude zero on Leather (+0.143, 0.087 to 0.204), Metal Nut (+0.115, 0.054 to 0.185), Screw (−0.142, −0.209 to −0.085), and Zipper (−0.103, −0.178 to −0.031). These intervals are per category and unadjusted for multiple comparisons. The location-adjusted scorer retained its lead in object image AUROC. At the agreed Bottle threshold, coarse flagged 27 of 63 defects with zero false alarms on 20 good images. The raw and adjusted scorers flagged 33 and 56 defects with five and three false alarms, respectively.

### Defect size

| Native mask area | Defective images | Categories with examples | Categories with higher median pixel AP | Median category change |
| --- | ---: | ---: | ---: | ---: |
| Below 0.1% | 17 | 4 | 2 | +0.0070 |
| 0.1% to below 1% | 482 | 15 | 11 | +0.0158 |
| At least 1% | 759 | 15 | 14 | +0.0614 |

Each category change subtracts the raw median per-image pixel AP from the coarse median for the same defect images in the band. Gains were larger and more consistent for defects covering at least 1% of an image. The smallest band has 17 images, so it offers limited evidence about tiny defects. Coarse RGB is a candidate for localizing defects, while the published location-adjusted image score remains the stronger detection reference. A fixed fine/coarse combination would test whether the maps complement each other on smaller defects.

![Per-category median pixel AP changes by native defect area](results/coarse_rgb/defect_size.png)

## RTX 4050 benchmarks

Latency columns show the median across the 15 category-level values. Memory columns show the highest observed peak. All three methods used float32 with cuDNN TF32 disabled. The location-adjusted calculation used the existing GPU implementation.

| Score | Median latency (ms) | p95 latency (ms) | Peak process RAM (MiB) | Peak allocated GPU (MiB) |
| --- | ---: | ---: | ---: | ---: |
| Raw | 1.372 | 1.834 | 1,175.4 | 10.93 |
| Location-adjusted | 1.404 | 1.976 | 1,189.2 | 11.31 |
| Coarse RGB | 1.495 | 2.074 | 1,248.0 | 10.93 |

Each of the 45 measurements used a fresh process. The process RAM measurements include the prepared test inputs and framework overhead. See the [benchmark records](results/coarse_rgb/benchmarks.json) for per-category details.

## Reproduce and hand off

Run these commands from the repository root in the CAE environment. The repository includes the frozen input exports and split manifests. The default output is `outputs/cae/coarse-rgb-cae16`. Supply a fresh `--output` path to replay the run.

```bash
python -m models.cae.coarse_transfer
python -m models.cae.coarse_transfer --benchmark
```

The team run contains validation and test `predictions.csv` rows, unthresholded float32 `maps/`, all 15 checkpoint files, and `run.json`. The manifest records the checkout used as the base, the actual scoring source hashes, and the input export and checkpoint hashes. The command evaluates the new maps with the shared evaluator and appends paired comparisons to the archived reference metrics. The [executed notebook](cae_coarse_rgb.ipynb) uses the [published result snapshot](results/coarse_rgb) and can run the export and benchmark commands when `RERUN` is enabled.
