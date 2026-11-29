# MVTec AD data

## What comes with the clone

The original MVTec AD dataset lives in `data/raw/mvtec-ad/` and contains **15 categories**, **5,354 images**, and **1,258 ground-truth masks**. Each category has its own `train/`, `test/`, and `ground_truth/` folders. [Browse all categories](raw/mvtec-ad/) · [All saved splits](../splits/)

Start with bottle. Its official training folder has 209 normal images. The saved split puts 167 in training and 42 in validation. The official test set has 83 images, including 63 with defect masks. [Browse bottle files](raw/mvtec-ad/bottle/) · [Bottle split](../splits/bottle.json)

## Load the data

From the repository root, use the same loading and resizing code in each model:

```python
from pathlib import Path

from data_tools.preparation import category_image_ids, prepare_image

root = Path("data/raw/mvtec-ad")
ids = category_image_ids(root, Path("splits/bottle.json"), "bottle", "train")
image = prepare_image(root / ids[0])
```

`prepare_image` returns the full frame as a NumPy `float32` array with shape `(3, 224, 224)` and values from 0 to 1. Pass `"validation"` or `"test"` to get the other IDs. [Shared preparation code](../data_tools/preparation.py)

To switch categories, change both `"bottle"` and the split filename. For example, use `"cable"` with `splits/cable.json`.

## Source and license

MVTec AD, copyright 2019 MVTec Software GmbH. The dataset files are redistributed without modification for noncommercial use under CC BY-NC-SA 4.0. Cite Paul Bergmann, Michael Fauser, David Sattlegger, and Carsten Steger, *MVTec AD — A Comprehensive Real-World Dataset for Unsupervised Anomaly Detection*, CVPR 2019. [Original dataset](https://www.mvtec.com/research-teaching/datasets/mvtec-ad) · [Original license](raw/mvtec-ad/license.txt) · [License summary](https://creativecommons.org/licenses/by-nc-sa/4.0/) · [Paper](https://openaccess.thecvf.com/content_CVPR_2019/html/Bergmann_MVTec_AD_--_A_Comprehensive_Real-World_Dataset_for_Unsupervised_Anomaly_Detection_CVPR_2019_paper.html)
