# Spatial Carpet CAE pilot

This exploratory experiment tests whether a finer spatial latent grid improves Carpet defect detection. The existing control has four stride-2 encoder convolutions with widths 32, 64, 96 and 128, a 16 × 14 × 14 latent grid, and decoder widths 96, 64, 32 and 16. The proposed encoder uses widths 32, 64 and 96, a 4 × 28 × 28 latent grid, and decoder widths 64, 32 and 16. Both representations have 3,136 values, with a 48-to-1 input dimensionality ratio. Removing a stage changes parameter count, receptive field and computation as well as spatial resolution.

## Protocol declared before evaluation

Reuse the published 100-epoch L1 control from the structural-loss experiment. Train the spatial model from scratch with seed 42, the same batch shuffle seed, Adam at learning rate 0.001, batch size 16 and exactly 100 epochs. Optimize only the 224 healthy training images. Select the checkpoint with minimum mean RGB L1 on the 56 healthy validation images. Use the shared full-frame 224 × 224 preprocessing and raw channel-mean absolute RGB residuals with top-502 image pooling.

Evaluate image AUROC/AP and native-resolution pixel AUROC/AP on the official 117 Carpet test images. Compare healthy gradient magnitude, color-defect contrast retention and validation gradient alignment. Compute the cosine similarity and mean absolute error of signed adjacent RGB differences at corresponding positions, separately along horizontal and vertical axes. A cosine near one indicates aligned changes. A cosine near zero indicates weak alignment.

Evidence to consider expanding to another category requires improvement over the matched control on both image AUROC and pixel AP, and results exceeding the published bests of 0.51685393 image AUROC and 0.01987186 pixel AP. Test results from earlier Carpet experiments motivated this design. [Previous experiment](STRUCTURAL_LOSS_PILOT.md)

## Results

The spatial model selected epoch 99 of 100 with a mean healthy validation RGB L1 of 0.06943. The saved control selected epoch 100 with 0.08123. The new export reproduced the control's published image and native-resolution pixel metrics within the evaluator's numerical tolerance.

| Method | Image AUROC | Image AP | Pixel AUROC | Pixel AP |
| --- | ---: | ---: | ---: | ---: |
| Frozen raw CAE | 0.32384 | 0.69218 | 0.46486 | 0.01582 |
| Frozen location-adjusted CAE | 0.31180 | 0.68686 | 0.44463 | 0.01489 |
| Frozen SSIM scoring | 0.51685 | 0.76531 | 0.43191 | 0.01505 |
| Masked inpainting | 0.34189 | 0.70504 | 0.51542 | 0.01987 |
| Matched L1 control | 0.30658 | 0.67968 | 0.46759 | 0.01623 |
| L1 + SSIM training | 0.29535 | 0.66262 | 0.50139 | 0.01873 |
| Spatial L1 CAE | 0.28531 | 0.66891 | 0.47681 | 0.01641 |

Image AUROC fell by 0.02127 against the matched control. Pixel AP rose by 0.00018 and pixel AUROC rose by 0.00921. These results missed the expansion criterion.

## Healthy reconstruction and defect copying

| Measurement | Matched L1 control | Spatial L1 CAE |
| --- | ---: | ---: |
| Median healthy test RGB L1 | 0.08224 | 0.07081 |
| Median healthy test gradient magnitude retained | 15.4% | 40.5% |
| Median abnormal color contrast retained | 85.0% | 91.0% |
| Color contrast direction retained | 19/19 | 19/19 |
| Median horizontal validation gradient cosine | 0.08517 | 0.09188 |
| Median vertical validation gradient cosine | 0.39711 | 0.70020 |
| Median horizontal validation gradient MAE | 0.07661 | 0.07657 |
| Median vertical validation gradient MAE | 0.06308 | 0.05079 |

The finer grid improved alignment along the vertical axis, while horizontal alignment remained weak. The spatial model also reproduced more of the abnormal color contrast. In the selected thread example it visibly reproduced part of the defect. Better healthy reconstruction coincided with continued defect copying and poor image ranking.

![Paired control and spatial CAE crops](results/spatial/reconstructions.png)

The paired heatmaps share a color scale within each row. White outlines mark the resized defect annotations.

## RTX 4050 performance

Both measurements used batch size one, ten warm-ups and three passes over 117 test images in a fresh process per model. Timing starts with prepared CPU input and ends with CPU-ready score and map.

| Model | Parameters | Median | p95 |
| --- | ---: | ---: | ---: |
| Matched L1 control | 279,987 | 1.42 ms | 1.91 ms |
| Spatial L1 CAE | 100,679 | 1.19 ms | 1.76 ms |

The spatial training took 71 seconds on this run. Parameter count, receptive field and latent arrangement all changed, so the comparison measures the combined architecture choice.

## Interpretation

This single-seed Carpet pilot supports closing the planned sequence of texture experiments. Across the tested variants, improvements in healthy reconstruction, structural gradients and spatial alignment have not yielded reliable image-level detection. The spatial result provides insufficient evidence to expand the architecture or combine it with the hybrid loss. The published 15-category results remain the group comparison reference.

## Reproduce

Open the [executed notebook](cae_spatial.ipynb) for validation curves, the metric tables, alignment diagnostics, reconstruction crops and timings. Set `RETRAIN = True` to train a fresh model. Run from the repository root with the local MVTec AD dataset and CUDA-enabled environment.

```bash
python -m models.cae.train_spatial --device cuda --output outputs/cae/carpet-spatial-replay
python -m models.cae.evaluate_spatial --device cuda --run outputs/cae/carpet-spatial-replay
```

The evaluator reloads the published [L1 control](results/structural/l1.pt), exports both models, checks the scoring rule and control metrics, and benchmarks both in separate processes. The [spatial checkpoint and compact results](results/spatial) are published with the notebook. To evaluate without retraining, copy `spatial.pt` into a fresh directory and run the evaluator against it.

## Verification

Architecture tests check both latent shapes, full RGB reconstruction shape and byte-equivalent predictions after checkpoint reload for both model variants. The gradient test checks aligned and reversed edges. Existing scoring, inpainting and evaluator tests cover compatibility with prior runs. Training source and split hashes, 100 history entries, checkpoint selection, 173 exported maps per model and notebook execution were verified.
