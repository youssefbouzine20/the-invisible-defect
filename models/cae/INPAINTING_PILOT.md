# Masked-inpainting pilot on Carpet

The frozen Carpet CAE retained a median 73.0% of abnormal color contrast while retaining 8.8% of healthy RGB gradient magnitude. This exploratory pilot tests whether a CAE can reconstruct a more typical region from context while its target pixels are hidden. Prior Carpet test results motivated the design. [Carpet diagnosis](SSIM_EXPERIMENT.md)

## Protocol

Start with a fresh initialization of the existing convolutional architecture, 16 × 14 × 14 bottleneck, and 224 × 224 RGB inputs. Use the published healthy Carpet training and validation splits. The four fixed masks partition an 8 × 8 grid of 28 × 28 tiles, with each mask covering a quarter of the image. Fill hidden tiles with the healthy training split's RGB channel means. Sample one mask per training image and compute L1 on its hidden pixels. Use Adam, learning rate 0.001, batch size 16, seed 42, at most 100 epochs, and early-stopping patience 12. Choose the checkpoint by healthy validation L1 using the four-mask reconstruction.

At inference, stitch the hidden regions from four reconstructions so each pixel is estimated with that pixel hidden. The heatmap is the channel-mean absolute error and the image score is the mean of its 502 largest values. Use the shared evaluator for image AUROC/AP and native-resolution pixel AUROC/AP. Compare with the published raw, clipped adjusted, and SSIM results. The project criteria for extending this pilot are Carpet image AUROC of at least 0.567 and pixel AP above 0.01582. Track healthy raw residuals, color contrast retained in the reconstruction, and batch-one latency through CPU-ready score and heatmap on the RTX 4050.

## Carpet test results

The run used 224 healthy training images and 56 healthy validation images. Epoch 96 of 100 had the lowest validation L1 at 0.08794. The official test split has 28 healthy and 89 defective images.

| Scoring method | Image AUROC | Image AP | Pixel AUROC | Pixel AP |
| --- | ---: | ---: | ---: | ---: |
| Frozen raw CAE | 0.3238 | 0.6922 | 0.4649 | 0.01582 |
| Frozen clipped adjusted CAE | 0.3118 | 0.6869 | 0.4446 | 0.01489 |
| Frozen SSIM CAE | 0.5169 | 0.7653 | 0.4319 | 0.01505 |
| Masked-inpainting CAE | 0.3419 | 0.7050 | 0.5154 | 0.01987 |

The pilot cleared the pixel AP target and missed the image AUROC target. The localization gain is 0.00405 absolute pixel AP over the raw baseline. Its image AUROC ranks below SSIM and remains below 0.5. The result falls short of the criterion for expanding to another category.

## Reconstruction diagnosis

The median fraction of color-defect contrast retained fell from 73.0% to 5.3% across the 19 color-defect images. The contrast uses the same annotation interiors and eight-step dilation rings as the prior diagnosis. The reconstruction preserved the contrast direction in 14 of 19 images, compared with 19 of 19 for the raw CAE.

For the 28 healthy test carpets, median RGB gradient magnitude retained fell from 8.8% to 1.7%. Their median per-image RGB L1 rose from 0.08341 to 0.08724. On the 56 healthy validation images it rose from 0.08293 to 0.08738. The inpainted examples are smoother and show some visible tile boundaries. Healthy-fiber residuals remain prominent even where masking suppresses copied defect contrast.

![Carpet input, reconstruction, and paired residual crops](results/inpainting/reconstructions.png)

White outlines mark the resized defect masks. The two residual maps in each row share a color scale.

## RTX 4050 inference

The benchmark consumes one prepared image at a time and returns the score and heatmap to CPU memory. The four masked reconstructions run together in one GPU batch. Each method ran in a fresh process with ten validation warm-ups and three passes over the 117 test images.

| Method | Median | p95 |
| --- | ---: | ---: |
| Raw | 1.82 ms | 2.49 ms |
| Clipped adjusted | 1.62 ms | 2.09 ms |
| SSIM | 2.04 ms | 2.55 ms |
| Masked inpainting | 2.92 ms | 3.90 ms |

## Reproduce from the branch

The published checkpoint can be re-exported directly. To reproduce training, use the first command and substitute the resulting checkpoint path in the export and benchmark commands. Use fresh output paths for repeated runs.

```bash
python -m models.cae.train_inpainting --device cuda --checkpoint outputs/cae/checkpoints/carpet-inpainting-replay.pt
python -m models.cae.export --checkpoint models/cae/results/inpainting/checkpoint.pt --run-dir outputs/cae/carpet-inpainting-replay
python -m models.cae.evaluate_inpainting --run outputs/cae/carpet-inpainting-replay
python -m models.cae.benchmark --device cuda --reconstruction-tf32 --checkpoint models/cae/results/inpainting/checkpoint.pt --output outputs/cae/carpet-inpainting-replay/benchmark.json
```

The export contains the 173 committed-split scores and 224 × 224 maps, a copy of the checkpoint, and run metadata. The [executed notebook](cae_inpainting.ipynb) reads the compact results in the branch for review.
