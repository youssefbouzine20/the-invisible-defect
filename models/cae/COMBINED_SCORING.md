# Dual and fine–coarse CAE scoring

## Protocol fixed before evaluation

Use the original 15 CAEs and the same shared evaluation splits. The dual variant uses the frozen location-adjusted image score and the ungated coarse RGB heatmap from the same residual. The separate outputs serve image detection and localization. Keep the same rules on validation and test and export a heatmap for every image. The expected result is exact reproduction of the adjusted image metrics and coarse pixel metrics. The implementation is a candidate for Youssef's comparison pending team agreement on separate scoring branches.

The fine–coarse variant takes the equal-weight average of the raw and coarse maps in RGB residual units. Pool the top 502 values of that average for its standalone image score. Test the fixed rule across all 15 categories. The primary fusion comparison is pixel AP against coarse RGB. Report the native defect-area bands and object and texture means alongside image AUROC and AP. Give the under-0.1% band its sample count and treat the size analysis as exploratory. Use the agreed validation threshold for Bottle. Both variants are exploratory because earlier work inspected the same official test splits.

Verify the GPU scorer against the source outputs and benchmark each complete pipeline with the actual saved checkpoint. GPU reconstruction uses the cuDNN TF32 setting that reproduces the archived residuals. Coarse averaging uses the same full float32 setting as the previous coarse export. Use batch one, ten validation warm-ups, three test passes, and one process per scorer and category. Measure the score and map from prepared CPU input through CPU-ready output.

## Detection and localization results

| Score | Image AUROC | Image AP | Native pixel AUROC | Native pixel AP |
| --- | ---: | ---: | ---: | ---: |
| Raw RGB | 0.6312 | 0.8194 | 0.7458 | 0.1397 |
| Location-adjusted | 0.7316 | 0.8811 | 0.6733 | 0.1573 |
| Coarse RGB | 0.6320 | 0.8226 | 0.7898 | 0.2001 |
| Dual | 0.7316 | 0.8811 | 0.7898 | 0.2001 |
| Fine–coarse | 0.6319 | 0.8213 | 0.7759 | 0.1705 |

The dual run exactly reproduced the adjusted image metrics and coarse pixel metrics for every category under the shared evaluator. It reused 2,451 exact frozen adjusted scores and coarse maps after verifying the GPU implementation on the matching residuals. Maximum absolute differences were 0.00000763 for a GPU image score and 0.00000042 for a GPU map value. For 30 live inputs, one validation and one test image per category, the CAE reconstruction reproduced the saved residuals exactly. At the agreed Bottle threshold, the dual run detected 56 of 63 defects and raised three false alarms on 20 healthy images.

| Group | Dual image AUROC | Dual pixel AP | Fine–coarse image AUROC | Fine–coarse pixel AP |
| --- | ---: | ---: | ---: | ---: |
| Objects | 0.7646 | 0.2026 | 0.5951 | 0.1814 |
| Textures | 0.6654 | 0.1950 | 0.7053 | 0.1486 |

The adjusted detector gave the stronger object ranking. Coarse RGB alone reached 0.7358 image AUROC on textures, above the dual detector's 0.6654. The fixed dual rule delivers coarse localization across both groups and carries over the adjusted detector's strengths and weaknesses. The coarse map is returned for every image. An alarm-only display would need a separate localization evaluation.

## What the 50/50 blend changed

The blend reduced pooled pixel AP in every category compared with coarse RGB. Mean AP fell by 0.0296. Leather had the largest loss, from 0.5344 to about 0.422. The size analysis also offers little support for this blend as a way to recover tiny defects.

| Native mask area | Defective images | Categories with higher median pixel AP | Median category change vs coarse |
| --- | ---: | ---: | ---: |
| Below 0.1% | 17 | 1 of 4 | −0.0031 |
| 0.1% to below 1% | 482 | 6 of 15 | −0.0020 |
| At least 1% | 759 | 0 of 15 | −0.0236 |

Each category change compares medians of per-image native pixel AP on the same defects in that band. In the smallest band, the seven Pill examples improved from 0.064 to 0.560 median pixel AP. Capsule, Leather, and Screw declined on their combined ten examples. This subgroup is small, and Pill's pooled pixel AP across all test images fell by 0.052. The results support coarse RGB as the localization branch of the dual candidate under the tested rules.

![Change in localization by native defect area](results/combined/defect_size.png)

## RTX 4050 benchmarks

The latency columns show the median of the category-level statistics. Memory columns give the highest category peaks. The four methods used identical reconstruction settings and rotated in run order. The dual path measures one encoder–decoder forward pass, location normalization and pooling, coarse averaging, and returning both outputs to CPU.

| Score | Median latency (ms) | p95 latency (ms) | Peak process RAM (MiB) | Peak allocated GPU (MiB) |
| --- | ---: | ---: | ---: | ---: |
| Location-adjusted | 1.453 | 1.860 | 1,213.1 | 20.51 |
| Coarse RGB | 1.546 | 1.990 | 1,269.5 | 20.13 |
| Dual | 1.654 | 2.058 | 1,269.6 | 20.51 |
| Fine–coarse | 1.624 | 2.040 | 1,268.6 | 20.13 |

The dual scorer added about 0.20 ms to the median category latency relative to location-adjusted scoring alone. The [60 benchmark records](results/combined/benchmarks.json) contain the per-category values.

## Reproduce and hand off

From the repository root, activate the CAE environment with CUDA and run the [eight-pixel export](COARSE_RGB_TRANSFER.md) if it is missing. Then run the following commands. Supply a fresh `--output` when replaying the combined experiment.

```bash
python -m models.cae.combined_experiment
python -m models.cae.combined_experiment --benchmark
```

The output in `outputs/cae/combined-cae16/` contains two evaluator inputs, `dual/` and `fine-coarse/`. Each has its own `run.json`, `predictions.csv`, float32 maps, and checkpoints. The dual input also includes the fitted location references. The [executed notebook](cae_combined.ipynb) displays the [published results](results/combined) and offers a replay option. The shared evaluator can score each input directly. [Team protocol](../../docs/experiment_protocol.md)
