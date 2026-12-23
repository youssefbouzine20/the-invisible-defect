# The Invisible Defect: Beyond Reconstruction

How well can a model trained on normal products detect and locate a defect it has never seen? We compared two reconstruction models and a custom PatchCore implementation on all 15 categories of MVTec AD.

**[Open the comparison notebook](notebooks/all15_comparison.ipynb)** · [Results by category](outputs/comparison/all15/image_metrics.csv) · [Evaluation protocol](docs/experiment_protocol.md) · [Progress and open questions](docs/project_progress.md)

## Results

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

## Setup

The notebook contains saved figures and tables. You can read it on GitHub without downloading the dataset. To run it locally, use Python 3.13 and Git Bash. The clone includes the images and frozen exports and can take several gigabytes. If you already have this branch locally, skip the clone and use your existing environment.

```bash
git clone --branch codex/integration --single-branch https://github.com/youssefbouzine20/the-invisible-defect.git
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

## Who does what

| Contributor | Work | Where to start |
| --- | --- | --- |
| Youssef Bouzine | Data, evaluation and comparative analysis | [Data preparation](notebooks/data_preparation.ipynb) · [Evaluator](data_tools/compare.py) |
| Omar Jebbari | Convolutional autoencoder and residual scoring | [CAE](models/cae/) · [Paper](docs/cae-paper/cae-paper.pdf) |
| Rime Khazraoui | Variational autoencoder and adjusted image scoring | [VAE](models/vae/) · [Report](models/vae/REPORT_VAE.pdf) |
| Houssam El Mezgueldi | Patch features and nearest-neighbor scoring | [Custom PatchCore](models/patchcore/) |

The CAE scores share model weights. The custom PatchCore run uses a frozen ImageNet ResNet-18 and random 10% patch sampling. The VAE export contains scores and maps. The original 15 VAE checkpoints are still needed for matched inference timing.

The [Bottle pilot](notebooks/model_comparison.ipynb) uses earlier VAE and PatchCore runs. The [CAE and PatchCore analysis](notebooks/cae_vs_patchcore.ipynb) examines calibration, defect size and border effects. Keep these studies separate from the full comparison above.

## Data and attribution

[MVTec AD](https://www.mvtec.com/research-teaching/datasets/mvtec-ad) by Bergmann et al. is distributed under [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/). See the [dataset guide](data/), [saved splits](splits/) and [audit](outputs/audit/all.json).
