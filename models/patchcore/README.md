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
