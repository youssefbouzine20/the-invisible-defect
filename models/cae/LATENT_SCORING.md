# Frozen CAE latent scoring

The denoising CAE localized some defects while struggling with image ranking on Carpet. This experiment tests whether the frozen encoder's features carry information that its RGB residuals miss. Use the two published denoising checkpoints from the Carpet and Tile pilot. [Denoising pilot](DENOISING_PILOT.md)

## Protocol declared before the test run

Fit one four-dimensional Gaussian per category using all locations of the 28 × 28 latent maps from healthy training images. Compute the mean and covariance in float64, shrink the covariance by 5% toward an isotropic covariance with the same trace, and add a diagonal floor of `max(1e-12, 1e-6 × mean variance)`. Use a Cholesky factor to compute the Mahalanobis distance.

The latent grid centers correspond to input pixel indices 0, 8, …, 216 in each dimension. Interpolate between these centers, extending the final value to index 223. Verify this with a single peak and measure border scores on healthy validation. Compare the native 224 × 224 RGB map against the latent map and a coarse RGB control. The coarse control averages RGB residuals over an eight-pixel footprint centered at each latent coordinate, using half weights at the two endpoints and replicating at the image boundary. Upsample both coarse maps using the same alignment. All three image scores average the top 502 pixels.

Use the fixed paired synthetic probes on healthy validation with the original color, texture-shift and scratch seeds. Report the share of image scores that rise and the median top-502 mask overlap. Treat validation findings as diagnostics and freeze the scoring rules before the official test pass.

Use image AUROC as the primary outcome and native-resolution pixel AP for localization. Compare latent AUROC with both RGB controls using paired 95% bootstrap intervals from 5,000 stratified image resamples. Evidence of an improvement attributable to the latent score requires both interval lower bounds above zero. On Carpet, require a point estimate above 0.5 for useful ranking evidence and report the previous 0.51685 best as context. Report image AP, pixel AUROC and defect-group diagnostics. The official Carpet and Tile splits have informed earlier experiments, so the comparison is exploratory.

## Official test results

| Category | Score | Image AUROC | Image AP | Pixel AUROC | Pixel AP |
| --- | --- | ---: | ---: | ---: | ---: |
| Carpet | Full RGB | 0.28170 | 0.68156 | 0.52641 | 0.01990 |
| Carpet | Coarse RGB | 0.36878 | 0.71221 | 0.55928 | 0.06693 |
| Carpet | Latent | 0.56661 | 0.82983 | 0.56916 | 0.04624 |
| Tile | Full RGB | 0.61724 | 0.84083 | 0.55787 | 0.09515 |
| Tile | Coarse RGB | 0.78102 | 0.92065 | 0.56024 | 0.17710 |
| Tile | Latent | 0.73250 | 0.88216 | 0.42989 | 0.08877 |

| Category | Latent AUROC comparison | Paired gain | 95% interval |
| --- | --- | ---: | ---: |
| Carpet | Against full RGB | +0.285 | +0.167 to +0.403 |
| Carpet | Against coarse RGB | +0.198 | +0.083 to +0.311 |
| Tile | Against full RGB | +0.115 | −0.010 to +0.240 |
| Tile | Against coarse RGB | −0.049 | −0.158 to +0.067 |

Carpet met the predeclared relative improvement criterion. Its 0.567 estimate also exceeded the previous 0.517 result. An additional absolute AUROC bootstrap gave an interval of 0.450 to 0.678, so ranking above chance remains uncertain. For Carpet color defects, median top-502 overlap rose from 0.2% with full RGB to 19.9% with latent scoring. Metal contamination remained difficult at 0.311 AUROC against healthy images.

Coarse RGB gave the highest pixel AP on both categories and the best point estimate for Tile image AUROC. As a follow-up diagnostic using the same paired resampling, coarse RGB improved Tile image AUROC over full RGB by 0.164 with a 95% interval of 0.081 to 0.255. The largest Tile gain by defect type was for oil, where coarse RGB reached 0.904 AUROC against healthy images versus 0.428 for full RGB. The latent result missed the relative improvement criterion on Tile.

![Original, coarse RGB and latent maps for two test examples](results/latent/examples.png)

The first defective image ID in each category is shown. White contours indicate the resized defect masks. Each heatmap has its own color scale.

## Healthy validation and runtime

The impulse test places a peak at latent location (12, 17) and recovers input pixel (96, 136). The regularized covariance condition numbers were 23.67 for Carpet and 3.65 for Tile. Median latent border-to-interior ratios on healthy images were 1.05 and 1.03. These ratios use mean values within an eight-pixel border and the remaining interior. In the synthetic color probe, latent scores rose on 47 of 56 Carpet and 32 of 46 Tile images, matching the full RGB counts. The coarse RGB scores rose on 52 and 36 images, respectively. The full family results are in the notebook.

| Category | Score | Median (ms) | p95 (ms) |
| --- | --- | ---: | ---: |
| Carpet | Full RGB | 1.09 | 6.15 |
| Carpet | Coarse RGB | 1.31 | 6.40 |
| Carpet | Latent | 0.87 | 2.95 |
| Tile | Full RGB | 1.22 | 6.56 |
| Tile | Coarse RGB | 1.18 | 6.65 |
| Tile | Latent | 1.42 | 2.93 |

Timing runs used batch size one on the RTX 4050, ten warm-ups and 351 measured images per score. The same process ran all three scores. Times include input transfer and returning both outputs to CPU.

## Reproduce

Open the [executed notebook](cae_latent.ipynb) to inspect fitted statistics, validation probes, test metrics, intervals, examples and defect-group results. Set `RERUN = True` in the first code cell or run the equivalent command with the local MVTec AD dataset and CUDA environment.

```bash
python -m models.cae.latent_scoring --device cuda --output outputs/cae/texture-latent-replay
```

The command uses the published denoising checkpoints and regenerates the RGB baseline with the shared preprocessing. To use the same archived maps as this pilot, pass `--saved-rgb outputs/cae/texture-denoising-v1`. The pilot verified the saved map and image score pairs and reproduced the published RGB test metrics for both categories. Each output subdirectory contains image scores and float32 heatmaps with paired image IDs. The [published result snapshot](results/latent) includes the fitted statistics, diagnostics, measurements and selected examples.
