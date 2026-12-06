# Frozen CAE scoring with structural similarity

This exploratory experiment compares local structural similarity with raw RGB residuals and clipped location-adjusted residuals on the same frozen CAEs and MVTec AD splits. The official test results from the earlier experiments informed this comparison.

## Scoring protocol

Use an 11 × 11 Gaussian window with sigma 1.5, reflection padding, unit RGB data range, and standard SSIM constants of 0.01 and 0.03. Compute similarity separately on each RGB channel, then average the three `1 − SSIM` maps. Keep the input and output at 224 × 224 and average the 502 largest map values for each image score. The shared evaluator interpolates the maps to native mask resolution for pixel metrics.

The primary endpoint is macro-average pixel AP over Carpet, Grid, Leather, Tile, and Wood. The project decision rule requires a gain of at least 0.02 absolute over the baseline with the higher texture macro pixel AP and an improvement on at least three of five textures against that same baseline. Carpet image AUROC is the detection diagnostic. Also report image AUROC and AP, pixel AUROC and AP, and end-to-end score-and-map latency for each category. [Structural similarity for autoencoder defect segmentation](https://arxiv.org/abs/1807.02011)

## Carpet diagnosis

The figure uses the highest-scoring healthy carpet, the lowest-scoring defective carpet, and the highest-scoring defective carpet under clipped location-adjusted scoring. White outlines show the resized annotation. Cyan dots show the highest-scoring pixels selected for pooling. The displayed crop may exclude some of the 502 selected pixels. Heatmap scales are chosen separately for each image and scoring rule.

![Carpet crops at native and model resolution, reconstructions, and paired heatmaps](results/ssim/carpet-diagnosis.png)

Healthy fibers remain visible at model resolution, but the CAE blurs them and produces strong residuals on the healthy weave. The low-scoring color defect also survives resizing. Its dark region reappears in the reconstruction, and both maps place just two of 502 pooled pixels within the 2,945-pixel defect mask. That image ranks below all 28 healthy test carpets. The high-scoring thread defect ranks above 26 of 28 healthy images, and 100 pooled adjusted pixels fall inside its mask.

Across Carpet's five defect types, the median adjusted top-502 overlap ranges from zero pixels for color changes to 21 for cuts. The median cut and metal-contamination example outranks zero healthy carpets. The illustrated color failure already has weak heatmap evidence, so reducing the pooling window alone would have little signal to recover in that image. These observations support separating reconstruction blur, defect copying, and pooling when interpreting the experiment. [Image-level diagnostic data](results/ssim/carpet-diagnosis.json)

Among all 28 healthy test carpets, the median reconstruction retains 8.8% of the input's mean absolute horizontal and vertical RGB gradients at 224 × 224. The reconstruction preserves the sign of the color contrast in all 19 color-defect cases and retains a median of 73.0% of its magnitude. Contrast is mean RGB inside the resized mask minus mean RGB in its surrounding eight-step dilation ring. These diagnostics quantify blur and copied color changes on the examples that motivated the experiment.

## Results

| Outcome | Raw RGB | Clipped adjusted | SSIM |
| --- | ---: | ---: | ---: |
| Texture pixel AP (primary) | 0.1058 | 0.1060 | 0.0978 |
| Carpet image AUROC | 0.3238 | 0.3118 | 0.5169 |
| Carpet pixel AP | 0.0158 | 0.0149 | 0.0151 |
| Image AUROC, all 15 | 0.6312 | 0.7316 | 0.5877 |
| Image AP, all 15 | 0.8194 | 0.8811 | 0.8102 |
| Pixel AUROC, all 15 | 0.7458 | 0.6733 | 0.7492 |
| Pixel AP, all 15 | 0.1397 | 0.1573 | 0.1353 |

SSIM improved pixel AP on three textures versus clipped adjusted scoring, but mean texture pixel AP fell by 0.0082. The primary criterion required a gain of 0.02. Grid gained 0.0129, whereas Leather fell by 0.0424. Carpet's image ranking improved by 0.2051 versus clipped adjusted scoring, and its pixel AP stayed near 0.015. Tile's image AUROC dropped from 0.5404 to 0.3366. [Per-category metrics](results/ssim/comparison.json)

| RTX 4050 batch-one latency | Raw RGB | Clipped adjusted | SSIM |
| --- | ---: | ---: | ---: |
| Median of the 15 category medians | 1.55 ms | 1.59 ms | 2.08 ms |
| Median of the 15 category p95 values | 2.09 ms | 2.34 ms | 2.93 ms |
| Carpet median | 1.55 ms | 1.63 ms | 2.13 ms |

All 45 timings cover prepared CPU input through CPU-ready score and heatmap. [Per-category timing and memory measurements](results/ssim/timings.csv)

The results support retaining the clipped location-adjusted image detector and the raw RGB baseline for the team comparison. For an exploratory CAE follow-up focused on Carpet, masked inpainting has a direct hypothesis to test. Hiding each scored region could reduce the preservation of the defect's color contrast. The Carpet diagnosis shows that this contrast persists at model resolution and reappears in the frozen model's output. Compare localization and image ranking with the existing baselines and include healthy-image errors because the frozen model already struggles to reconstruct normal weave. [Reconstruction by inpainting on MVTec AD](https://www.sciencedirect.com/science/article/abs/pii/S0031320320305094)

## Reproduce from the branch

Use the CAE environment and the published raw and location-adjusted runs. The scoring command replays the 15 checkpoints with the published cuDNN reconstruction precision and checks each RGB residual against its archived map. SSIM's Gaussian moment convolutions use full float32 to preserve the precision of local variances. The timing command benchmarks all three methods with the same reconstruction precision, GPU-native scoring and CPU-ready outputs. It rotates the order of methods across categories and uses a fresh process for each measurement.

```bash
python -m models.cae.carpet_diagnosis --output outputs/cae/carpet-diagnosis
python -m models.cae.ssim_scoring --device cuda --output outputs/cae/ssim-cae16
python -m models.cae.benchmark_ssim --output outputs/cae/ssim-cae16/benchmarks
```

The SSIM run contains 726 validation and 1,725 test predictions, full-resolution-aligned 224 × 224 anomaly maps, copies of the frozen checkpoints, a manifest, and paired metrics. The branch carries the compact results and an executed notebook for review. [Notebook](cae_ssim.ipynb)
