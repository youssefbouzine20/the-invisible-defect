# Does clipping explain the loss in CAE localization?

Removing the zero floor preserved image AUROC and average precision in every category. Mean native-resolution pixel AUROC fell from 0.6733 to 0.6506 and mean pixel AP fell from 0.1573 to 0.1558. This exploratory experiment was motivated by the earlier test results. On this benchmark, retaining negative deviations did not recover the localization loss seen when moving from raw residuals to location-adjusted scores. [Previous experiment](SCORING_TRANSFER.md)

## Controlled comparison

For every validation and test image, use the archived reconstruction-error map and that category's archived healthy-training median and scale. The scale is `max(1.4826 × MAD, 0.01)`. Compare `max(error − median, 0) / scale` with `(error − median) / scale`. Both variants average the largest 502 values in the 224 × 224 map for the image score. The run checks paired checkpoint bytes and reproduces every frozen clipped map and score before evaluating the signed maps. All test pixel metrics use the shared evaluator, which bilinearly resizes the continuous float32 predictions to the native mask size.

Clipping suppressed strictly negative deviations in **47.11% of test pixels** and **48.50% of validation pixels** on the model grid. Pixels already exactly at the median are excluded from these counts. All 2,451 images had the same sorted top 502 values under both variants. Among the float32 image scores, 269 of 1,725 test scores and 113 of 726 validation scores differed in their last digits. NumPy's partition step can return the same values in a different order, which changes rounding in the mean. The largest absolute difference was 0.00000382. A mathematical difference would occur if fewer than 502 pixels had a nonnegative signed value. No image in either split met that condition.

## Detection and localization

Each category has equal weight within its group. Arrows show the clipped and signed results, respectively.

| Group | Image AUROC | Image AP | Pixel AUROC | Pixel AP |
| --- | ---: | ---: | ---: | ---: |
| Objects (10) | 0.7646 → 0.7646 | 0.8937 → 0.8937 | 0.6922 → 0.6544 | 0.1829 → 0.1803 |
| Textures (5) | 0.6654 → 0.6654 | 0.8558 → 0.8558 | 0.6354 → 0.6430 | 0.1060 → 0.1066 |
| Outside Bottle (14) | 0.7184 → 0.7184 | 0.8745 → 0.8745 | 0.6683 → 0.6495 | 0.1475 → 0.1463 |
| All (15) | 0.7316 → 0.7316 | 0.8811 → 0.8811 | 0.6733 → 0.6506 | 0.1573 → 0.1558 |

Pixel AUROC rose for four of five textures and for Cable among the ten objects. Tile gained 0.0197. Bottle lost 0.0759 and Zipper lost 0.0719. Resolving ties among below-median residuals can improve or worsen the relative order of defective and healthy pixels. Interpolating signed values also changes scores near boundaries between positive and negative pixels. This ablation measures their combined effect. The [executed notebook](cae_clipping.ipynb) reports each category's clipped-pixel fraction, paired metrics and differences.

## Numerical equivalence

The NumPy implementation normalizes and pools on the CPU after GPU reconstruction. The PyTorch implementation keeps the median, scale, normalization and top-502 pooling on the GPU, then transfers the finished score and heatmap to CPU memory. On the RTX 4050, all 4,902 CPU/GPU map comparisons had zero maximum absolute pixel difference. Scores passed a tolerance of `atol=1e-6, rtol=1e-6` for both variants. The largest absolute score difference across backends was 0.00000763. [Per-category numerical checks](results/clipping/benchmarks/parity.json)

Timing includes the CAE forward pass, residual calculation, normalization, pooling, and transfers from prepared CPU input to CPU-ready score and map. Each configuration uses float32 and batch size one in a fresh process, with ten validation warm-ups followed by three passes over the official test split. The benchmark reverses the order of the four configurations in alternating categories to reduce order effects. One-time reference loading, disk reads and plotting are outside the timed interval.

| Scoring rule | Pooling backend | Median of category medians | Median of category 95th percentiles |
| --- | --- | ---: | ---: |
| Clipped | NumPy on CPU | 2.00 ms | 7.62 ms |
| Clipped | PyTorch on GPU | 1.51 ms | 2.54 ms |
| Signed | NumPy on CPU | 1.82 ms | 2.61 ms |
| Signed | PyTorch on GPU | 1.57 ms | 2.27 ms |

Bottle's clipped median fell from 7.22 ms to 1.32 ms and its 95th percentile fell from 7.98 ms to 1.73 ms. These timings support using GPU-native clipped scoring for this RTX 4050 deployment. The frozen exports remain the common inputs for the team comparison. [All 60 benchmark results](results/clipping/timings.csv)

## Reproduce from the branch

Check out `Omar-CAE`, activate the CAE environment, and run the commands from the repository root. The first command reads both published frozen exports and creates a fresh signed export. The second verifies both GPU scoring variants and runs all four timing configurations per category in separate processes. Use unused output paths when repeating a run. The notebook can also be read or executed directly from the compact results committed alongside it.

```bash
python -m models.cae.clipping_ablation --output outputs/cae/signed-cae16
python -m models.cae.benchmark_adjustment --signed-dir outputs/cae/signed-cae16 --output outputs/cae/signed-cae16/benchmarks
```
