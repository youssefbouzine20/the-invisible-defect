# Location-adjusted reconstruction errors on bottle

The frozen CAE’s raw top-1% score missed 30 of 63 defective bottles, including 15 of 21 contamination cases. Healthy rims also produced large errors. The experiment tests whether those routine reconstruction errors crowd out defects of interest. The 15-category baseline is recorded in commit `7276801`.

## Method

Reuse the extended-training RTX 4050 checkpoint, selected at epoch 43. Run the frozen model on the 167 healthy training bottles and estimate the median RGB absolute reconstruction error `m` and the median absolute deviation `MAD` at every location. For a residual `r`, use the adjusted heatmap `max(r - m, 0) / max(1.4826 × MAD, 0.01)`. The floor is in the original [0, 1] residual units and limits amplification where normal variation is very small.

Compute the adjusted maps from the same saved validation and test residuals used by the raw score. Keep the mean of the largest 502 values as the image score. For each method, take the 41st-smallest score from the 42 healthy validation bottles as its threshold and flag scores strictly above it. Compute pixel metrics against native-resolution masks with the shared evaluator.

## Results

| Bottle metric | Raw score | Location-adjusted score |
| --- | ---: | ---: |
| Image AUROC | 0.665 | 0.916 |
| Image average precision | 0.891 | 0.974 |
| Pixel AUROC | 0.741 | 0.743 |
| Pixel average precision | 0.135 | 0.294 |
| Large breaks detected | 11/20 | 20/20 |
| Small breaks detected | 16/22 | 19/22 |
| Contamination detected | 6/21 | 17/21 |
| Missed defects | 30/63 | 7/63 |
| False alarms | 5/20 | 3/20 |

Among the 15 contamination cases missed by the raw score, the median share of the 502 highest-scoring pixels inside the defect increased from **1.8% to 72.1%**. The median share in areas of high normal error outside the defect fell from **75.7% to 0.4%**. These areas are defined as the top decile of the median training error map. This supports the hypothesis that routine reconstruction errors can dominate the raw score. Pixel AUROC barely changed, while pixel average precision improved, indicating a better concentration of defects among high-scoring pixels.

![A healthy bottle and two contamination cases shown with raw and adjusted heatmaps](results/bottle-normal-error.png)

The examples show an intact rim that triggered a raw false alarm, a contamination case recovered by the adjustment, and a remaining miss. The heatmap columns use separate scales. Cyan marks the annotation boundary. The figure and the top-pixel diagnosis use masks resized to the 224 × 224 model grid for display and spatial overlap. The table uses native-resolution pixel metrics.

This is an exploratory result on the bottle test set because observations from that set motivated the experiment. Independent data would be needed to confirm the gain. The location-specific reference assumes that healthy bottles are similarly positioned. The adjustment may suppress defects in regions where healthy reconstruction error is already high or variable.

## Reproduce the experiment

From the repository root, activate the environment described in the [CAE README](README.md). Use a bottle export from the extended-training checkpoint and choose a fresh output path.

```bash
python -m models.cae.normal_error --baseline-dir outputs/cae/bottle-01 --run-dir outputs/cae/bottle-normal-error
```

The run folder contains the adjusted predictions and maps, the frozen checkpoint, the fitted training reference, and a manifest. `comparison.json` records both evaluations and `diagnostics.csv` gives the per-image overlap and alert results.
