# Houssam — PatchCore

Work in this folder on `feature/patchcore`. Start with bottle using the shared split and loader. [Team setup](../../README.md#setup) · [Load bottle](../../data/#load-the-data)

## Build and run

1. Use a frozen pretrained backbone to extract patches from the 167 normal bottle training images and build a memory bank. Use the 42 normal validation images to choose the settings.
2. Use distances to the memory bank to make one heatmap and one anomaly score per image. Record the pretrained weights, feature layers, patch selection, and scoring rule.
3. Freeze the memory bank, preprocessing, and scoring rule before exporting predictions for validation and test. Keep the heatmaps aligned with the full image.
4. After bottle works, repeat for other categories using a separate memory bank and each category's saved split.

## Hand back

- Open a GitHub pull request with your code and exact commands to install dependencies, train, and export.
- Share `outputs/patchcore/<run-id>/` with Youssef. Include 125 bottle prediction rows, one heatmap per row, and `run.json`. Provide the exact memory bank used for that run. [Required export format](../../README.md#what-to-hand-back)

## Implementation

The implementation is in `patchcore.py`. It uses frozen
`torchvision.models.resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)`,
concatenates features from `layer2` and `layer3`, resizes `layer3` to the
`layer2` grid, and keeps 224 × 224 heatmaps aligned to the full frame.

The memory-bank patch count is 10% of the project training patches, selected
with a seeded deterministic random subset. Image anomaly score is the maximum
pixel value in the 224 × 224 bilinearly upsampled heatmap.

Setup and run commands from the repository root:

```bash
py -3.13 -m venv .venv
source .venv/Scripts/activate
python -m pip install -r requirements.txt
python models/patchcore/patchcore.py all --category bottle --run-id bottle-001
python models/patchcore/patchcore.py validate --run-id bottle-001
```
