# ConvVAE on MVTec AD

Rime Khazraoui · Deep Learning · ENSA Tétouan · A. Belcaid

## Read the results

The [original full export](../../outputs/vae/run-all15/) is tracked in Git. It contains 726
normal validation rows, 1,725 official test rows and one map per row. The [Bottle pilot](../../outputs/vae/run-01/)
is separate. The training checkpoints are supplied separately.

The encoder and decoder are shared by both scores within a category. Raw uses the 99.5th
percentile of the smoothed residual map. Adjusted uses a location reference from normal
fitting images and averages the highest 1% of adjusted values. Localization uses the original
smoothed map for both scores.

| [Joint evaluation](../../outputs/comparison/all15/macro.csv) | Raw | Adjusted |
| --- | ---: | ---: |
| Image AUROC | 74.16% | 78.62% |
| Image AP | 87.91% | 89.86% |
| Pixel AUROC | 85.29% | 85.29% |
| Pixel AP | 26.45% | 26.45% |

Each category has equal weight. The [shared protocol](../../docs/experiment_protocol.md)
uses native masks. The standalone [PDF](REPORT_VAE.pdf) and [Markdown](REPORT_VAE.md)
also give the original 224 × 224 evaluation (85.25% pixel AUROC and 26.34% pixel AP).
For latency comparisons use the [joint T4 benchmark](../../outputs/benchmarks/t4-002/overall.csv).
The standalone timing repeats one input per category.

## Reproduction

The [Kaggle notebook](vae_mvtec_all15_pipeline.ipynb) retains the original outputs.
The revised source isolates future runs. Output cells document the earlier execution.
Use a fresh kernel for a repeat. To check the published comparison on CPU, use
`python -m data_tools.verify_comparison` from the repository root.

The alternative Python modules below require the [VAE dependencies](requirements.txt).
Use Git Bash from the repository root. Each new experiment needs its own identifier.
If matching weights already exist, skip training and set `weights` to their parent directory.
A new training run can give different scores.

```bash
run=vae-repeat-01
weights="checkpoints/$run"
python -m models.vae.train --categories all --checkpoint_dir "$weights" --device cuda
```

Export only from a complete set of weights. The CLI checks the shared split, official test
counts and mask paths. It refuses to reuse an existing run folder. If a repeat stops partway,
keep the incomplete folder separate and use a fresh identifier.

```bash
python -m models.vae.export_predictions --categories all --checkpoint_dir "$weights" \
    --run_id "$run" --use_location_adjust
python -m models.vae.benchmark --categories all --checkpoint_dir "$weights" \
    --output "outputs/vae/${run}-timing.json"
```

The standalone export reports AUROCs in percent. Use the [five-score evaluator](../../data_tools/compare.py)
for the shared tables. Keep the archived exports fixed.
