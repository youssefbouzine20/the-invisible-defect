# Location-adjusted CAE scoring across MVTec AD

The experiment pairs the raw and location-adjusted scores for every validation and test image across 15 categories. Each pair uses the same frozen 16-channel CAE, input preprocessing, and reconstruction residual. The checkpoints came from the fixed baseline in commit `7276801`. There was no further neural-network training.

The location-adjusted score estimates the median and median absolute deviation of healthy residuals at each pixel from that category's training split. It takes the positive excess over the median and divides by `max(1.4826 × MAD, 0.01)`. Both methods use the mean of the largest 502 map values as the image score. The Bottle experiment fixed the formula and tested it on the same test set whose errors motivated it. The other 14 categories provide a transfer check. Their raw baseline results were already available. Object and texture group summaries are descriptive findings. [MVTec AD category definitions](https://www.mvtec.com/fileadmin/Redaktion/mvtec.com/company/research/datasets/mvtec_ad.pdf#page=4)

## Results

Each category has equal weight in its group. Pixel metrics use native-resolution masks. The notebook provides the raw value, adjusted value, and difference for every category and metric.

| Category group | Image AUROC | Image AP | Pixel AUROC | Pixel AP |
| --- | ---: | ---: | ---: | ---: |
| Other 14 categories | 0.629 → 0.718 | 0.814 → 0.875 | 0.746 → 0.668 | 0.140 → 0.147 |
| All 15 categories | 0.631 → 0.732 | 0.819 → 0.881 | 0.746 → 0.673 | 0.140 → 0.157 |
| Nine objects excluding Bottle | 0.598 → 0.748 | 0.785 → 0.885 | 0.803 → 0.687 | 0.159 → 0.171 |
| Five textures | 0.684 → 0.665 | 0.868 → 0.856 | 0.643 → 0.635 | 0.106 → 0.106 |

Image AUROC and AP increased for every object category and fell for every texture category. The largest image AUROC gains outside Bottle were Toothbrush (`+0.497`), Transistor (`+0.299`), and Zipper (`+0.225`). Tile had the largest image AUROC drop (`−0.036`).

Pixel AP improved on six of the other 14 categories. Toothbrush gained `0.104`, while Zipper fell `0.038` despite its image AUROC gain. Pixel AUROC rose only for Grid outside Bottle. The adjustment clips all errors at or below the healthy median to zero, which introduces pixel-score ties. The metrics show a clearer gain for ranking defective images than for ranking pixels across whole test sets. In the notebook's two illustrative cases, top-pixel overlap rose from 0.2% to 95.0% for `toothbrush/test/defective/010.png` and fell from 49.0% to 11.2% for `zipper/test/combined/000.png`. The examples were selected for large overlap changes.

## Remaining Bottle misses

The adjusted detector flagged 56 of 63 defective bottles and raised three false alarms on 20 healthy bottles at the agreed validation threshold. The seven misses include three small breaks and four contamination cases. In contamination cases `001` and `020`, over 84% of the top 502 adjusted pixels lie inside the resized defect mask, but their image scores reach only 82% and 83% of the alert threshold. Contamination case `019` reaches just 50% of the threshold and only 18% of its highest-scoring pixels lie inside the mask. These examples distinguish weak image-level scores despite concentrated defect evidence from diffuse or weak localization. The notebook shows all seven inputs, reconstructions, paired heatmaps and annotations.

## Inference on the RTX 4050

Both pipelines used batch size one and float32. Timing starts with a prepared CPU input and ends with the score and map in CPU memory. Each category uses ten warm-up images and three passes over its test images. The adjusted timing includes CPU median/MAD normalization and pooling after GPU reconstruction. Per-category measurements are in the notebook.

| Measurement | Raw | Adjusted |
| --- | ---: | ---: |
| Median of category median latencies | 1.37 ms | 1.79 ms |
| Median of category 95th-percentile latencies | 1.96 ms | 7.89 ms |
| Bottle median latency | 1.40 ms | 6.94 ms |
| Bottle 95th-percentile latency | 1.78 ms | 9.24 ms |
| Highest peak process RAM across categories | 1,177 MiB | 1,121 MiB |
| Highest peak allocated GPU memory across categories | 10.93 MiB | 10.93 MiB |

The adjusted pipeline had a larger effect on tail latency than on typical latency across categories. A second Bottle measurement in reverse method order returned medians of 1.54 ms raw and 7.49 ms adjusted. The reported process RAM includes prepared inputs and framework overhead. GPU memory is PyTorch-allocated memory.

## Reproduce and hand off the runs

Use the CAE environment from the repository root with the team dataset and the combined baseline export. The reproduction command writes to a fresh directory. Run the [executed scoring notebook](cae_scoring.ipynb) to create the tables, inspect the cases, and reproduce batch-one benchmarking. The [training notebook](cae_bottle.ipynb) and the [CAE README](README.md) explain how to produce the baseline checkpoints.

```bash
python -m models.cae.normal_error --device cuda --baseline-dir outputs/cae/reference-cae16 --run-dir outputs/cae/adjusted-cae16-repeat
```

The raw and adjusted run directories each contain 2,451 rows and maps, including 726 healthy validation and 1,725 test images. For the team comparison, give Youssef both complete run directories. Each contains the standard `predictions.csv`, `maps/`, and `run.json`. The adjusted run also contains the fitted references, paired metrics in `comparison.json`, the Bottle alert diagnostics, and benchmark JSON files. The raw per-category metrics reproduced the archived baseline. The standalone Bottle replay reproduced all 125 archived adjusted scores and maps.

The historical paired study reported threshold decisions for Bottle. The [joint comparison](../../outputs/comparison/all15/image_metrics.csv) uses all 15 categories with a [validation-only cutoff](../../docs/experiment_protocol.md#image-and-pixel-metrics) for each score. Toothbrush uses the maximum of its 12 validation scores. Choose a new output path for each repeat. Archived CAE fingerprints accept a uniform LF or CRLF conversion and reject other changes.
