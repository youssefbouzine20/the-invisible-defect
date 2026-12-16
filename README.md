# The Invisible Defect: Beyond Reconstruction

We compare CAE, VAE, and PatchCore for detecting and locating defects in industrial images across **all 15 MVTec AD categories**. Bottle is the pilot category, not the project limit. The clone includes the original images, masks, and saved splits for every category. [Browse the dataset](data/)

## Setup

In Git Bash on Windows, check that `python --version` shows Python 3.13, then run the commands below. The dataset is about **5 GB**, so the first clone takes longer.

```bash
git clone https://github.com/youssefbouzine20/the-invisible-defect.git
cd the-invisible-defect
python -m venv .venv
source .venv/Scripts/activate
python -m pip install -r requirements.txt
```

Open that folder in VS Code. For notebooks, install the Python and Jupyter extensions and select the `.venv` kernel. The requirements file installs the shared data tools. Each model guide is where its owner records framework dependencies and run commands.

If you already have a clone with a manually downloaded dataset, make a fresh clone in a separate folder. Keep your old clone if it contains model work you still need.

## Who does what

Create your feature branch from the latest `main` before adding your model code.

| Person | Work |
| --- | --- |
| Youssef | Prepares the data and compares the finished models. [Data analysis and preparation](docs/data_work.md) |
| Omar | Builds the CAE on `feature/cae`. [CAE guide](models/cae/README.md) |
| Rime | Builds the VAE on `feature/vae`. [VAE guide](models/vae/README.md) |
| Houssam | Builds PatchCore on `feature/patchcore`. [PatchCore guide](models/patchcore/README.md) |

## Use the shared data

For every category, use its saved split and shared 224 × 224 RGB preparation. Fit on normal training images, choose settings using normal validation images, then freeze the model before scoring the official test images. Across all categories the splits contain **2,903 training**, **726 validation**, and **1,725 test** images. Bottle is the small pilot example: 167 / 42 / 83. [All splits](splits/) · [Loading example](data/#load-the-data)

## What to hand back

Open a pull request with your code and exact setup, training, and export commands. Share your run folder separately under `outputs/<method>/<run-id>/`.

| File | Required content |
| --- | --- |
| `predictions.csv` | Header `sample_id,split,anomaly_score,map_path`. Include one finite score per validation or test image in each completed category. One category has `validation + test` rows; all 15 categories together require **2,451 rows**. Use dataset-relative IDs such as `bottle/test/good/000.png` and split values `validation` and `test`. |
| Heatmaps | One finite 224 × 224 `float32` NumPy `.npy` file per CSV row. Each `map_path` is relative to the run folder and includes the category. Higher raw values and scores mean more anomalous. |
| `run.json` | Method, Git commit, package versions, device, and per-category split version, seed, settings, scoring rule, and checkpoint or memory-bank filename. |

Send Youssef the exact checkpoint or memory bank used for the export. Youssef will set thresholds and compare the methods. [Evaluation protocol](docs/experiment_protocol.md) · [Project status](docs/project_progress.md)

## Explore predictions with Streamlit

Install the optional dashboard dependencies and start the local app from the repository root:

```bash
python -m pip install -r requirements-streamlit.txt
streamlit run app.py
```

The dashboard discovers runs under `outputs/<method>/<run-id>/`, displays image and pixel AUROC, accuracy, precision, recall, and F1, and lets you inspect each exported heatmap beside its source image and ground-truth mask. It uses the bottle image-threshold rule from the experiment protocol and calibrates a pixel threshold at the 99th percentile of normal validation heatmaps.
