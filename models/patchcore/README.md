# PatchCore handoff

The [full export](../../outputs/patchcore/all-001/) contains 15 memory banks, 2,451 validation and test predictions and their heatmaps. The [original Bottle pilot](../../outputs/patchcore/bottle-001/) remains separate. This custom PyTorch implementation uses a frozen ImageNet backbone. The proposal originally named Anomalib.

## Bottle protocol

- Fit only on the 167 normal images in `splits/bottle.json`'s `train` section. The 42 normal validation images and 83 official test images are used for export only; neither is added to the memory bank.
- Shared preprocessing converts the full RGB frame to 224 x 224 using the project preparation function, then applies ImageNet mean and standard deviation.
- Use the frozen torchvision ResNet-18 ImageNet-1K V1 weights. Concatenate `layer2` (128 channels at 28 x 28) with bilinearly resized `layer3` (256 channels resized to the 28 x 28 layer2 grid). Each grid location is one 384-dimensional patch descriptor.
- Flatten all training descriptors and select `round(patch_count * 0.10)` with a seeded uniform random sample without replacement. This is the saved memory bank.
- For every query patch, calculate its Euclidean distance to every bank vector and retain the nearest distance. Reshape the 28 x 28 distances and bilinearly upsample to 224 x 224. The image score is the maximum value in that map; scores and maps are unthresholded.
- Export one float32 NumPy map for each validation/test image and one CSV row per image. The validator checks exact split coverage, unique IDs, finite scores/maps, map shape/dtype, and memory-bank presence and checksum.

## Difference from original PatchCore

Original PatchCore uses locally aggregated patch features, a greedy approximate k-center coreset, and an image-level reweighting based on nearest-neighbor support. This implementation does not implement those steps: it uses a concatenation of two ResNet feature layers as a point descriptor, seeded random 10% subsampling, and the maximum nearest-memory distance as image score. It also uses direct PyTorch nearest-neighbor distance calculations instead of Anomalib's implementation. These are methodological differences, not equivalent substitutions. Report this run as a custom PatchCore variant and compare its results accordingly. Random subsampling is selected to keep Bottle fitting simple and deterministic; it does not claim to preserve the original greedy coreset behavior.

## Reuse the saved run

See the [common comparison](../../notebooks/all15_comparison.ipynb) to review all 15 categories without rebuilding the banks. The [run metadata](../../outputs/patchcore/all-001/run.json) records the device, library versions, bank hashes and scoring rule. Export durations include image preparation and cannot serve as the matched latency benchmark.

## Repeat the Bottle pilot

Use a separate model environment with compatible PyTorch and torchvision builds. The full run used torch 2.14.1+cu130 and torchvision 0.29.1+cu130 on a Tesla T4. Install the shared project requirements in that environment. Torchvision may download the original ResNet-18 weights on first use.

From the repository root, choose an unused run ID and run the following in Git Bash. Add `--device cuda` to the first command on a compatible GPU.

```bash
python models/patchcore/patchcore.py all --category bottle --run-id bottle-repeat --seed 42 --coreset-ratio 0.10 --batch-size 16
python models/patchcore/patchcore.py validate --category bottle --run-id bottle-repeat
```

For a full repeat use `--category all` and another unused run ID. Retain the shared splits and evaluation rule.
