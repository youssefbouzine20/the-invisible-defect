# Carpet CAE with L1 and SSIM training loss

The exploratory pilot tests whether a reconstruction loss that includes structural dissimilarity preserves healthy Carpet texture and improves defect detection. Previous Carpet test results motivated the experiment. [Prior reconstruction diagnosis](INPAINTING_PILOT.md) · [Bergmann et al.](https://arxiv.org/abs/1807.02011)

## Protocol

Train two copies of the existing CAE from scratch on the shared Carpet splits. Use seed 42 for initialization and batch order, 224 × 224 RGB inputs, the 16 × 14 × 14 bottleneck, Adam with learning rate 0.001, batch size 16, and exactly 100 epochs per run. Use the 224 healthy training images for optimization and select both checkpoints by lowest mean RGB L1 on the 56 healthy validation images. Break a tie with the earlier epoch.

Use mean absolute RGB error for the control objective. For the hybrid objective, add 0.5 times the mean of the local RGB structural dissimilarity map. The SSIM calculation uses the established 11 × 11 Gaussian window with sigma 1.5, reflection padding, and RGB data range 1.0. For both models, export the mean absolute RGB error map and pool its top 502 pixels to get the image score. Evaluate the official test split with the shared image and native-resolution pixel metrics.

Use the matched runs to estimate the effect of the loss. For evidence to expand the pilot, require the hybrid to beat the matched control on both image AUROC and pixel AP and exceed both published Carpet bests of 0.51685 image AUROC and 0.01987 pixel AP. Use healthy L1, healthy gradient retention, and color-defect contrast retention to interpret the result. [Published Carpet comparison](INPAINTING_PILOT.md#carpet-test-results)

## Results on the official Carpet test split

The shared evaluator scored 28 healthy and 89 defective test images per model. It upsamples the anomaly maps to native mask resolution before calculating pixel metrics.

| Method | Image AUROC | Image AP | Pixel AUROC | Pixel AP |
| --- | ---: | ---: | ---: | ---: |
| Frozen raw CAE | 0.32384 | 0.69218 | 0.46486 | 0.01582 |
| Frozen location-adjusted CAE | 0.31180 | 0.68686 | 0.44463 | 0.01489 |
| Frozen SSIM scoring | 0.51685 | 0.76531 | 0.43191 | 0.01505 |
| Masked-inpainting CAE | 0.34189 | 0.70504 | 0.51542 | 0.01987 |
| Matched L1 control | 0.30658 | 0.67968 | 0.46759 | 0.01623 |
| L1 + SSIM | 0.29535 | 0.66262 | 0.50139 | 0.01873 |

The hybrid improved pixel AP by 0.00250 and pixel AUROC by 0.03379 against the matched control. Image AUROC fell by 0.01124 and image AP fell by 0.01707. The hybrid fell short of both previously published bests and missed the criterion for expanding the pilot. This comparison uses a single seed on a category whose test results informed the hypothesis.

## What changed in the reconstructions

The L1 control reached its lowest mean validation RGB L1 of 0.08123 at epoch 100. The hybrid reached 0.07708 at epoch 92. The healthy test L1 column below reports the median of per-image errors. Gradient retention uses the same 28 healthy test images for all four models. Contrast retention compares the mean RGB contrast of the same 19 annotated defects with an eight-pixel surrounding ring on the model grid.

| Method | Healthy median test RGB L1 | Healthy gradient magnitude retained | Color-defect contrast retained | Color direction retained |
| --- | ---: | ---: | ---: | ---: |
| Frozen raw CAE | 0.08341 | 8.8% | 73.0% | 19/19 |
| Masked-inpainting CAE | 0.08724 | 1.7% | 5.3% | 14/19 |
| Matched L1 control | 0.08224 | 15.4% | 85.0% | 19/19 |
| L1 + SSIM | 0.07854 | 54.0% | 60.8% | 19/19 |

The hybrid preserved more gradient magnitude on healthy Carpet and copied less abnormal color contrast than the matched L1 model. The example crops still show horizontal bands in the reconstructions. Gradient retention measures the magnitude of local changes, so it does not establish that the reconstructed weave aligns with the input. The color defect in the middle row remains visible in the hybrid reconstruction and has a relatively dark residual inside its outline.

![Input, control and hybrid reconstructions with residual maps](results/structural/reconstructions.png)

White outlines show the resized defect masks. The paired RGB residual maps use a common color scale within each row.

## RTX 4050 latency

Each run took one prepared CPU image and returned the score and map to CPU memory. The benchmark used ten warm-up images and three passes over the 117 test images in a fresh process per method. The first four rows use archived measurements from the inpainting pilot.

| Method | Median | p95 |
| --- | ---: | ---: |
| Frozen raw CAE | 1.82 ms | 2.49 ms |
| Frozen location-adjusted CAE | 1.62 ms | 2.09 ms |
| Frozen SSIM scoring | 2.04 ms | 2.55 ms |
| Masked-inpainting CAE | 2.92 ms | 3.90 ms |
| Matched L1 control | 1.44 ms | 2.00 ms |
| L1 + SSIM | 1.49 ms | 1.94 ms |

The two matched models execute the same inference operations. The hybrid loss increased training time from 79 to 101 seconds on this run.

## Reproduce the experiment

Open the [executed notebook](cae_structural.ipynb) to view the training curves, reconstructions, metrics and latency. Set `RETRAIN = True` in the notebook to train a fresh pair. From the repository root, the equivalent commands are:

```bash
python -m models.cae.train_structural --device cuda --output outputs/cae/carpet-structural-replay
python -m models.cae.evaluate_structural --device cuda --run outputs/cae/carpet-structural-replay
```

Each run writes both checkpoints, the 173 scores and float32 maps per model, the evaluator comparison and the GPU benchmark results. The published [checkpoint pair and result files](results/structural) also support evaluating the models without retraining. To do so, copy both `.pt` files to a fresh run directory and pass that directory to `evaluate_structural`.

Checkpoint metadata records the training-time source hashes. The checked-in runner binds the method name explicitly in the progress callback, a lint fix made after the training process had loaded the source. The callback logs progress and does not affect optimization or checkpoint selection.
