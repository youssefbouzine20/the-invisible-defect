# Omar’s convolutional autoencoder

The [research paper (PDF)](../../docs/cae-paper/cae-paper.pdf) covers the CAE architecture, experiments, failure analysis, and all 22 notebook figures. The [LaTeX source](../../docs/cae-paper/cae-paper.tex) and its supplement compile from the same directory.

The baseline learns to reconstruct healthy MVTec AD bottles. The mean absolute RGB error gives a pixel heatmap. The mean of the 502 largest pixel errors gives the image score. All model runs use the team’s saved splits and full-frame 224 × 224 preprocessing.

## Baseline results

The fixed 16-channel recipe produced 2,451 predictions across all 15 MVTec AD categories. The category means were 0.631 image AUROC and 0.140 pixel average precision. On the RTX 4050, bottle inference took 1.30 ms at the median and 1.63 ms at the 95th percentile.

| Bottle checkpoint | Image AUROC | Pixel AP | Missed defects | False alarms |
| --- | ---: | ---: | ---: | ---: |
| Original CPU baseline | 0.691 | 0.123 | 25/63 | 3/20 |
| RTX 4050, selected through epoch 20 | 0.669 | 0.132 | 25/63 | 6/20 |
| RTX 4050, selected over the full run | 0.665 | 0.135 | 30/63 | 5/20 |

The two GPU checkpoints came from one training run. Both detected 6 of 21 contamination cases. The additional misses after extended training were four large breaks and one small break. In the notebook, a healthy bottle also shows high reconstruction error around its intact rim. These observations motivate testing whether a location-specific reference for normal reconstruction errors improves scoring.

The bottle follow-up uses the same frozen checkpoint and adjusts its error maps with a reference fitted on the healthy training split. The exploratory results, diagnostic examples, and reproduction command are in the [bottle scoring report](BOTTLE_SCORING.md).

The cross-category experiment tests the same adjustment across all 15 categories. The [transfer report](SCORING_TRANSFER.md) summarizes the results and explains how to reproduce and share both runs. The [executed notebook](cae_scoring.ipynb) includes paired image and pixel metrics, the seven remaining Bottle misses, and batch-one measurements for both scoring methods.

Youssef can evaluate either frozen export directly from a checkout of `Omar-CAE`. The [raw run](../../outputs/cae/reference-cae16) and [location-adjusted run](../../outputs/cae/adjusted-cae16) include every checkpoint, score and heatmap. The [clipping ablation](CLIPPING_ABLATION.md) studies signed residuals and GPU-native scoring on the same checkpoints.

The [SSIM experiment](SSIM_EXPERIMENT.md) diagnoses Carpet's ranking failures and compares structural dissimilarity with both frozen scoring baselines. Its [executed notebook](cae_ssim.ipynb) includes all 15 categories, native-resolution localization metrics, and matched RTX 4050 timings.

The [Carpet inpainting pilot](INPAINTING_PILOT.md) tests masked training with the existing CAE architecture and measures defect copying, healthy reconstruction, detection, localization, and inference latency. The [executed notebook](cae_inpainting.ipynb) includes training curves and reconstruction examples.

The [Carpet structural loss pilot](STRUCTURAL_LOSS_PILOT.md) compares matched L1 and L1 + SSIM training with the same RGB scoring rule. The [executed notebook](cae_structural.ipynb) includes validation curves, detection and localization metrics, paired reconstruction crops, and commands to retrain both models.

The [spatial Carpet pilot](SPATIAL_PILOT.md) compares a 4 × 28 × 28 CAE with the saved 16 × 14 × 14 L1 control. Its [executed notebook](cae_spatial.ipynb) measures gradient alignment, defect copying, native-resolution metrics and matched GPU latency.

The [denoising pilot](DENOISING_PILOT.md) compares clean and corrupted-input training on Carpet and Tile. Its [executed notebook](cae_denoising.ipynb) contains paired validation probes, real test results, reconstruction examples and a retraining option.

The [frozen latent study](LATENT_SCORING.md) compares the denoising encoders' Mahalanobis scores with full-resolution and coarse RGB residuals. Its [executed notebook](cae_latent.ipynb) includes paired AUROC intervals, per-defect results and healthy border diagnostics.

The [coarse RGB transfer experiment](COARSE_RGB_TRANSFER.md) applies the same eight-pixel averaging rule to the original 15 frozen CAEs. Its [executed notebook](cae_coarse_rgb.ipynb) includes native-resolution localization by defect size, paired image AUROC changes, and fresh-process RTX 4050 benchmarks.

The [combined scoring experiment](COMBINED_SCORING.md) evaluates a dual scorer with one output for detection and one for localization, plus a fixed fine–coarse blend. The [executed notebook](cae_combined.ipynb) includes parity checks, per-category metrics, results by defect size, and fresh-process benchmarks.

## Read or retrain the notebook

Open [the bottle experiment](cae_bottle.ipynb) to follow the four-image training check, full training run, validation curve and frozen test examples. Saved outputs allow the notebook to be read without rerunning the experiment.

From the repository root in Git Bash on Windows, use Python 3.13 and an isolated environment:

```bash
python -m venv .venv
source .venv/Scripts/activate
python -m pip install -r models/cae/requirements.txt
```

On the RTX 4050 with a compatible NVIDIA driver, install the CUDA build in the same environment and confirm that it can see the GPU. [PyTorch installation guide](https://docs.pytorch.org/get-started/)

```bash
python -m pip install "torch==2.15.0+cu132" --index-url https://download.pytorch.org/whl/cu132
python -c "import torch; print(torch.__version__, torch.cuda.is_available()); print(torch.cuda.get_device_name() if torch.cuda.is_available() else 'CPU')"
```

In VS Code, choose the project’s `.venv` as the notebook kernel and select **Restart Kernel and Run All Cells**. The first code cell prints the hardware and shows the training settings. The notebook runs on CPU when CUDA is unavailable. Each run creates timestamped checkpoints and exports. It retains the best normal-validation checkpoint through epoch 20 and the best over the full run of up to 100 epochs. From epoch 20 onward, training stops after 12 epochs without a validation improvement.

## Reproduce from the command line

Run both commands from the repository root with the environment active. Use a fresh checkpoint and output path for each experiment.

```bash
python -m models.cae.train --device cuda --epochs 100 --checkpoint checkpoints/cae/bottle-01.pt --reference-checkpoint checkpoints/cae/bottle-through20.pt
python -m models.cae.export --checkpoint checkpoints/cae/bottle-01.pt --run-dir outputs/cae/bottle-01
python -m data_tools.evaluate --run-dir outputs/cae/bottle-01 --output outputs/cae/bottle-01/evaluation.json
python -m models.cae.benchmark --device cuda --checkpoint checkpoints/cae/bottle-01.pt --output outputs/cae/bottle-01/benchmark.json
```

Use the fixed 16-channel recipe to train a separate model for each planned category and combine the outputs. Pass `--categories all` to cover every saved split. An interrupted category sweep can reuse checkpoints whose category, training settings, split, and device match. Choose an unused output directory when publishing.

```bash
python -m models.cae.run_categories --categories bottle hazelnut tile --checkpoint-dir checkpoints/cae/reference --run-dir outputs/cae/reference
python -m data_tools.evaluate --run-dir outputs/cae/reference --output outputs/cae/reference/evaluation.json
```

| File | Purpose |
| --- | --- |
| [cae_bottle.ipynb](cae_bottle.ipynb) | Walkthrough, figures and end-to-end reproduction |
| [cae_scoring.ipynb](cae_scoring.ipynb) | Frozen scoring experiment, category results, failure analysis and runtime |
| [model.py](model.py) | Encoder, decoder and anomaly scoring |
| [train.py](train.py) | Normal-image loading, training and checkpoint selection |
| [export.py](export.py) | Checkpoint loading and generation of the evaluator inputs |
| [normal_error.py](normal_error.py) | Fit category-specific references and export the adjusted predictions |
| [run_categories.py](run_categories.py) | Training and combined export across categories |
| [benchmark.py](benchmark.py) | Batch-one latency and peak memory in a fresh process |
| [evaluate.py](../../data_tools/evaluate.py) | Method-independent evaluation of frozen exports |
| [PLAN.md](PLAN.md) | Design rationale, alternative experiment and group roles |

## Hand off a run

Share the complete `outputs/cae/<run-id>/` folder. For bottle it contains `predictions.csv` with 42 validation and 83 test rows, `maps/` with one raw float32 map per row, `checkpoint.pt` and `run.json`. A combined run names one checkpoint per category under `checkpoints/` and includes every completed category in the CSV. The manifest records training settings, split, package versions, base Git commit and source hashes. Training history and selected epoch are stored in each checkpoint. Git tracks the two published team exports. Other generated runs and the local environment are ignored.

The single-run evaluator reports ranking metrics for each category and threshold decisions for Bottle. The [joint comparison](../../notebooks/all15_comparison.ipynb) covers all 15 categories at their own normal-validation cutoffs. See the [evaluation protocol](../../docs/experiment_protocol.md) and [matched T4 timings](../../outputs/benchmarks/t4-002/overall.csv). For archived checkpoints, only a consistent change between LF and CRLF line endings is accepted. From the repository root, run `python -m unittest -v models.cae.test_split_manifest` to check the saved manifests without PyTorch.
