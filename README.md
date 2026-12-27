# The Invisible Defect: Beyond Reconstruction

How well can a model trained on normal products detect and locate a defect it has never seen? We compared two reconstruction models and a custom PatchCore implementation on all 15 categories of MVTec AD.

**[Live demo](https://youssefbzbz-invisible-defect-demo.static.hf.space/) / [Presentation](docs/presentation/) / [Open the comparison notebook](notebooks/all15_comparison.ipynb)** · [Results by category](outputs/comparison/all15/image_metrics.csv) · [Evaluation protocol](docs/experiment_protocol.md) · [Offline viewer](app/README.md) · [Notebook guide](#notebook-guide) · [Delivery checklist](docs/project_progress.md)

## Results

[Full report (72 pages)](docs/synthesis/revised/The-Invisible-Defect-Revised.pdf) · [Scientific synthesis (36 pages)](docs/synthesis/synthesis.pdf) · [Methods and reproduction](docs/synthesis/README.md) · [Downloadable figures](docs/synthesis/figures/)

Each category contributes equally to these averages. The five image scores use four sets of localization maps. Both VAE scores use the same exported map.

| Configuration | Image AUROC | Image AP | F1 | Pixel AUROC | Pixel AP |
| --- | ---: | ---: | ---: | ---: | ---: |
| CAE Reference | 63.12% | 81.94% | 26.10% | 74.58% | 13.97% |
| CAE Adjusted | 73.16% | 88.11% | 38.72% | 67.33% | 15.73% |
| VAE Raw | 74.16% | 87.91% | 47.72% | 85.29% | 26.45% |
| VAE Adjusted | 78.62% | 89.86% | 47.75% | 85.29% | 26.45% |
| Custom PatchCore | **86.85%** | **93.53%** | **62.65%** | **94.65%** | **43.32%** |

PatchCore had the highest image AUROC in 10 categories. The adjusted VAE led on Cable, Grid, Toothbrush and Transistor. The adjusted CAE led on Screw. On Grid, the adjusted VAE scored 97.83% AUROC but detected only 20 of 57 defects at its normal-validation cutoff. This gap is why we report both ranking and alert decisions.

The study uses 2,903 normal training images, 726 normal validation images and 1,725 official test images. Thresholds come from validation scores. Localization uses the original masks and includes normal images. Some scoring variants were explored after examining test results, so the comparison is exploratory.

[Macro averages](outputs/comparison/all15/macro.csv) · [Pixel metrics](outputs/comparison/all15/pixel_metrics.csv) · [Individual decisions](outputs/comparison/all15/per_image.csv) · [Defect types](outputs/comparison/all15/by_defect.csv) · [Defect sizes](outputs/comparison/all15/by_size.csv)

## Inference on a Tesla T4

The reference CAE had the lowest median latency in all 15 categories. Custom PatchCore gained 23.73 percentage points in macro image AUROC over that baseline. Its median latency was 3.48 times as high, and its peak GPU allocation reached 278.47 MiB on Hazelnut.

| Configuration | Median (ms) | P95 (ms) | Images/s | Peak GPU (MiB) | Peak process RAM (MiB) |
| --- | ---: | ---: | ---: | ---: | ---: |
| CAE Reference | 2.142 | 2.865 | 440.86 | 10.93 | 1,351.45 |
| CAE Adjusted | 2.873 | 7.163 | 292.06 | 10.93 | 1,351.78 |
| VAE Raw | 7.871 | 12.039 | 113.94 | 74.50 | 1,542.15 |
| VAE Adjusted | 7.871 | 11.531 | 115.77 | 74.50 | 1,543.81 |
| Custom PatchCore | 7.463 | 10.296 | 127.56 | 278.47 | 1,451.97 |

Each configuration processed the same 1,725 images three times at batch size one in FP32. The median and P95 pool all 5,175 calls per configuration, so larger categories carry more weight. Throughput uses mean latency. Timing starts with a prepared image in CPU memory and ends when the score and heatmap are back on the CPU. Loading, resizing and file access are excluded.

Memory columns show the largest category peak. GPU measures PyTorch allocations during inference. Process RAM includes worker setup and prepared inputs. The two VAE medians agree to three decimals. This run gives little evidence of a median latency difference between them.

[Overall timings](outputs/benchmarks/t4-002/overall.csv) · [Timings by category](outputs/benchmarks/t4-002/by_category.csv) · [Run settings](outputs/benchmarks/t4-002/protocol.json) · [Measurement protocol](docs/experiment_protocol.md#runtime-and-memory)

## Notebook guide

Start with [the 15-category comparison](notebooks/all15_comparison.ipynb) for the report. It reads the saved tables. The other notebooks answer specific questions.

| Task | Notebook | Use |
| --- | --- | --- |
| Inspect one category | [15 category notebooks](notebooks/categories/) | Read the saved audit and inspect examples. |
| Understand the shared split | [Data preparation](notebooks/data_preparation.ipynb) | Review the split before any training. Keep the saved IDs fixed. |
| Review the first Bottle comparison | [Bottle pilot](notebooks/model_comparison.ipynb) | Earlier VAE and PatchCore runs. Its export cells write to the pilot folder. |
| Investigate localization failures | [CAE and PatchCore](notebooks/cae_vs_patchcore.ipynb) | Explore border responses, defect size and calibration. Export cells write analysis files. |
| Replay the five scores | [Common inference](notebooks/common_inference.ipynb) | Colab, with the separate VAE checkpoint archive. |
| Inspect runtime and memory | [GPU benchmark](notebooks/gpu_benchmark.ipynb) | The published measurements use run `t4-002`. |
| Compare bottlenecks | [CAE-8 and CAE-16](notebooks/cae_bottleneck_bottle.ipynb) | Separate Bottle experiment. For the local demo use sections 4 and 11 with PyTorch. |

### Bottle follow-up

We retrained two CAEs with 8 or 16 latent channels on the same Bottle split. Each model flagged 38 of 83 test images. CAE-8 detected 34 of 63 defects and raised 4 false alarms among 20 normal images. CAE-16 detected 32 and raised 6 false alarms. Both missed 15 of 21 contamination cases. The finding is exploratory and limited to this category and seed.

[Paired results](outputs/bottle-width-demo/summary.csv) · [Example](outputs/bottle-width-demo/normal_rim.png) · [Demo instructions](app/README.md) · [Presentation outline](docs/presentation/README.md)

## Setup

The [comparison notebook](notebooks/all15_comparison.ipynb) contains saved figures and tables. You can read it on GitHub without downloading the dataset. To run it locally, use Python 3.13 and Git Bash. The clone includes the images and frozen exports and can take several gigabytes. If you already have this branch locally, skip the clone and use your existing environment.

```bash
git clone --branch main --single-branch https://github.com/youssefbouzine20/the-invisible-defect.git
cd the-invisible-defect
python -m venv .venv
source .venv/Scripts/activate
python -m pip install -r requirements.txt
code .
```

Open [all15_comparison.ipynb](notebooks/all15_comparison.ipynb), select the `.venv` kernel and choose **Run All**. The notebook reads the saved tables. Change `category` in the last code cell to inspect another product.

## Reproduce the comparison

From the repository root, run the checks and evaluate the frozen outputs. This needs CPU, temporary disk space and the shared dependencies. It does not train models or require a GPU.

```bash
python -m unittest data_tools.test_evaluate data_tools.test_compare
python -m data_tools.compare --output outputs/comparison/all15_repeat
```

Choose a new output folder each time. The evaluator refuses to overwrite an existing run. To view a repeat, change the notebook's `folder` variable. The [run manifest](outputs/comparison/all15/protocol.json) records input hashes and score columns.

## Reproduce the timing study

The [benchmark folder](outputs/benchmarks/t4-002/) contains the 75 raw records and both CSV tables. Section 7 of the [Colab notebook](notebooks/gpu_benchmark.ipynb) can read the saved records from Drive without a GPU. Copy the folder to `MyDrive/The Invisible Defect/benchmarks/t4-002` if needed and set `summary_id = "t4-002"` in that section. A fresh summary goes into a separate subfolder.

For new measurements, use the [validation notebook](notebooks/common_inference.ipynb) with the separate checkpoint archive to rebuild the training references. Point the benchmark notebook at that validation run. Keep the pinned data revision and upload [inference.py](data_tools/inference.py) and [benchmark.py](data_tools/benchmark.py) when prompted. Choose a fresh run ID in section 4 and keep the same runtime through section 6. The report uses only `t4-002`.

## Who does what

| Contributor | Work | Where to start |
| --- | --- | --- |
| Youssef Bouzine | Data, evaluation and comparative analysis | [Data preparation](notebooks/data_preparation.ipynb) · [Evaluator](data_tools/compare.py) |
| Omar Jebbari | Convolutional autoencoder and residual scoring | [CAE](models/cae/) · [Paper](docs/cae-paper/cae-paper.pdf) |
| Rime Khazraoui | Variational autoencoder and adjusted image scoring | [VAE](models/vae/) · [Report](models/vae/REPORT_VAE.pdf) |
| Houssam El Mezgueldi | Patch features and nearest-neighbor scoring | [Custom PatchCore](models/patchcore/) |

The CAE scores share model weights. The custom PatchCore run uses a frozen ImageNet ResNet-18 and random 10% patch sampling. The benchmark used the 15 original VAE checkpoints supplied separately by Rime. The checkpoints stay outside Git.

Published comparisons use the saved exports in `outputs/`. Keep private checkpoints in `checkpoints/` and local archives in `outputs/_local/`. Both locations are excluded from Git.

## Data and attribution

[MVTec AD](https://www.mvtec.com/research-teaching/datasets/mvtec-ad) by Bergmann et al. is distributed under [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/). See the [dataset guide](data/), [saved splits](splits/) and [audit](outputs/audit/all.json).
