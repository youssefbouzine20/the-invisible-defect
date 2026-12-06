# Denoising CAE pilot on Carpet and Tile

The spatial CAE copied 91% of the median real Carpet color-defect contrast. In a separate check, adding a dark spot raised the frozen model's score on 7 of 56 healthy validation images. We test whether a CAE trained to restore clean images from locally altered inputs improves anomaly detection. Carpet motivated the study. Tile was preselected for a texture transfer check with known historical baselines. [Spatial CAE study](SPATIAL_PILOT.md) · [Synthetic corruption in anomaly detection](https://arxiv.org/abs/2008.12977)

## Protocol

Use the existing 4 × 28 × 28 spatial CAE with the same saved splits, 224 × 224 RGB input, seed 42, shuffled batch order, Adam at 0.001, batch size 16 and 100 epochs. Reuse the saved Carpet spatial checkpoint and train a fresh clean spatial control for Tile. Train a fresh denoiser for each category. Keep about 25% of inputs clean, use a soft local RGB change on 37.5%, and blend in shifted texture from the same healthy image on 37.5%. Apply full-image RGB L1 against the original clean image in both arms. Choose every checkpoint by lowest clean validation L1. Freeze the recipe and checkpoint before scoring real test images.

Diagnose the selected models with fixed seeded corruptions on healthy validation images. Pair each clean image with one color change, one shifted patch and one narrow scratch, using identical inputs for both variants. Scratches are held out from training. Record the fraction of scores that rise, the copy fraction, the share of highest residuals inside the mask and the residual outside it. Inside the mask, take the dot product of the reconstruction change and the injected RGB change and divide it by the squared norm of the injected change. A copy fraction of one means the reconstruction reproduced the full change along that direction.

Evaluate real defects using the shared raw RGB residual and top-502 pooling, image AUROC/AP and native-resolution pixel AUROC/AP. Require gains in both image AUROC and pixel AP relative to the matched spatial controls on each category for evidence of transfer. Compare published raw and location-adjusted CAE scores for context. Report batch-one latency on the same RTX 4050.

## Training

Carpet uses 224 healthy training and 56 healthy validation images. Tile uses 184 healthy training and 46 healthy validation images. Both models in each pair share the architecture and training seed. The corruption generator has its own seed so it leaves batch shuffling independent.

| Category | Method | Selected epoch out of 100 | Mean clean validation RGB L1 |
| --- | --- | ---: | ---: |
| Carpet | Spatial control | 99 | 0.06943 |
| Carpet | Denoising | 100 | 0.07011 |
| Tile | Spatial control | 98 | 0.04693 |
| Tile | Denoising | 96 | 0.04603 |

## Synthetic validation

Each cell shows the clean control followed by the denoiser. The copy fractions are medians across the paired images. The 56 Carpet and 46 Tile source images came from the healthy validation splits.

| Category | Change | Images whose score rose | Change copied | Top-502 pixels inside the mask |
| --- | --- | ---: | ---: | ---: |
| Carpet | Color | 25/56 → 47/56 | 83.9% → 36.7% | 1.9% → 9.1% |
| Carpet | Shifted texture | 8/56 → 14/56 | 30.5% → 30.2% | 0.6% → 0.4% |
| Carpet | Held-out scratch | 45/56 → 47/56 | 55.0% → 51.3% | 0.4% → 0.4% |
| Tile | Color | 23/46 → 32/46 | 94.0% → 81.1% | 1.6% → 2.2% |
| Tile | Shifted texture | 5/46 → 9/46 | 74.7% → 77.4% | 0.3% → 0.2% |
| Tile | Held-out scratch | 33/46 → 39/46 | 73.9% → 65.9% | 0.2% → 0.4% |

The largest response was to synthetic color changes on Carpet. Median error outside those masks rose from 0.06866 to 0.06939 across the two models. Within each model, adding a color change altered that outside error by less than 0.00001 at the median. Shifted patches seldom raised the score, and very few of the highest residuals landed within the held-out scratches.

## Official test results

Each category has 117 official test images. Pixel metrics use continuous heatmaps upsampled to the native mask resolution.

| Category | Method | Image AUROC | Image AP | Pixel AUROC | Pixel AP |
| --- | --- | ---: | ---: | ---: | ---: |
| Carpet | Published raw CAE | 0.32384 | 0.69218 | 0.46486 | 0.01582 |
| Carpet | Published location-adjusted CAE | 0.31180 | 0.68687 | 0.44463 | 0.01489 |
| Carpet | Spatial control | 0.28531 | 0.66891 | 0.47681 | 0.01641 |
| Carpet | Denoising | 0.28170 | 0.68156 | 0.52641 | 0.01990 |
| Tile | Published raw CAE | 0.57648 | 0.82047 | 0.48870 | 0.07073 |
| Tile | Published location-adjusted CAE | 0.54040 | 0.80570 | 0.47119 | 0.06999 |
| Tile | Spatial control | 0.60931 | 0.83397 | 0.53892 | 0.08005 |
| Tile | Denoising | 0.61724 | 0.84083 | 0.55787 | 0.09515 |

On Carpet, pixel AP improved by 0.00349 and reached roughly the same value as masked inpainting. Image AUROC fell by 0.00361. On Tile, pixel AP improved by 0.01510 and image AUROC by 0.00794. The pilot met both priorities on Tile and missed the two-category criterion because of Carpet image AUROC.

For real Carpet color defects, the median top-502 overlap stayed near 0.2%. The count with zero overlap rose from 6 to 9 of 19. The stronger response to synthetic color changes therefore did not carry over to the highest residuals on real color defects. For Tile cracks, median overlap rose from 35.5% to 69.1% across 17 images. Tile gray strokes still had low overlap at 0.8% for the denoiser. These are descriptive diagnostics from one training seed.

![Matched reconstruction examples from the official test set](results/denoising/examples.png)

The first defect by image ID in each category is shown. The denoising residual highlights the core of this particular Carpet stain and more of the Tile crack. White lines mark the resized masks, and each pair of residual maps shares a color scale.

## RTX 4050 latency

Both models perform one forward pass with 100,679 parameters. The benchmark used ten warm-ups and three passes over 117 images per category in a fresh process per variant. Timing starts with a prepared CPU image and ends with a score and map in CPU memory.

| Category | Method | Median | p95 |
| --- | --- | ---: | ---: |
| Carpet | Spatial control | 1.15 ms | 1.51 ms |
| Carpet | Denoising | 1.18 ms | 1.46 ms |
| Tile | Spatial control | 1.14 ms | 1.41 ms |
| Tile | Denoising | 1.20 ms | 1.55 ms |

## Reproduce

The [executed notebook](cae_denoising.ipynb) includes learning curves, the validation and test comparisons, reconstruction examples and a retraining switch. Run the following from the repository root with the local MVTec AD dataset and a CUDA-enabled Python environment. Set a fresh output directory for each training run.

```bash
python -m models.cae.train_denoising --category carpet --output outputs/cae/denoising-replay/carpet-denoising.pt
python -m models.cae.train_denoising --category tile --variant control --output outputs/cae/denoising-replay/tile-control.pt
python -m models.cae.train_denoising --category tile --output outputs/cae/denoising-replay/tile-denoising.pt
python -m models.cae.evaluate_denoising --run outputs/cae/denoising-replay
```

To reproduce evaluation using the frozen models, copy the three [published checkpoints](results/denoising) to a fresh run directory and run the evaluator on it. The evaluator loads the Carpet control from the [spatial pilot](results/spatial/spatial.pt). Each model receives its own standard export with a checkpoint, run manifest, CSV and one float32 heatmap per validation or test image.
