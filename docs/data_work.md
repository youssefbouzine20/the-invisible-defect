# Data analysis and preparation

The saved integrity audit passed for all 15 MVTec AD categories. The category notebooks show the inventory, mask overlays, and defect sizes. Six categories have reviewed visual runs. [Category notebooks](../notebooks/categories/) · [Progress log](project_progress.md)

## What is ready

The preparation notebook generated all 15 split files. They cover **2,903 training**, **726 validation**, and **1,725 official test** images. Bottle has **167 training**, **42 validation**, and **83 official test** images. [Dataset and loader](../data/) · [Preparation notebook](../notebooks/data_preparation.ipynb)

The shared code uses seed `42` to set aside about 20% of each category's normal training images for validation. Each category keeps its official test set. [Preparation code](../data_tools/preparation.py)

## Reproduce the notebooks

From the project root in Git Bash, activate `.venv` and run the audit you need. [Setup](../README.md#setup)

```bash
source .venv/Scripts/activate
python data_tools/audit.py --root data/raw/mvtec-ad --category bottle
python data_tools/audit.py --root data/raw/mvtec-ad --all
```

The first audit command creates `outputs/audit/bottle.json` for the bottle notebook. The second creates `outputs/audit/all.json` for the other category notebooks and the preparation notebook. For model work, use the saved split files directly. [Team guides](../README.md#who-does-what)

## When the model runs arrive

Collect the three run folders and compare the methods on their shared categories. [Handoff requirements](../README.md#what-to-hand-back) · [Evaluation plan](experiment_protocol.md)
