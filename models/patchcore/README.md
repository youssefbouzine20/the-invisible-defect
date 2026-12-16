# PatchCore handoff

This implementation is a custom PyTorch PatchCore-inspired baseline. The approved proposal named Anomalib; this contribution does not use Anomalib. It is intended to establish a reproducible Bottle baseline before deciding whether to port it.

## Bottle protocol

- Fit only on the 167 normal images in `splits/bottle.json`'s `train` section. The 42 normal validation images and 83 official test images are used for export only; neither is added to the memory bank.
- Shared preprocessing converts the full RGB frame to 224 x 224 using the project preparation function, then applies ImageNet mean and standard deviation.
- Use the frozen torchvision ResNet-18 ImageNet-1K V1 weights. Concatenate `layer2` (512 channels at 28 x 28) with bilinearly resized `layer3` (256 channels resized to the 28 x 28 layer2 grid). Each grid location is one 768-dimensional patch descriptor.
- Flatten all training descriptors and select `round(patch_count * 0.10)` with a seeded uniform random sample without replacement. This is the saved memory bank.
- For every query patch, calculate its Euclidean distance to every bank vector and retain the nearest distance. Reshape the 28 x 28 distances and bilinearly upsample to 224 x 224. The image score is the maximum value in that map; scores and maps are unthresholded.
- Export one float32 NumPy map for each validation/test image and one CSV row per image. The validator checks exact split coverage, unique IDs, finite scores/maps, map shape/dtype, and memory-bank presence and checksum.

## Difference from original PatchCore

Original PatchCore uses locally aggregated patch features, a greedy approximate k-center coreset, and an image-level reweighting based on nearest-neighbor support. This implementation does not implement those steps: it uses a concatenation of two ResNet feature layers as a point descriptor, seeded random 10% subsampling, and the maximum nearest-memory distance as image score. It also uses direct PyTorch nearest-neighbor distance calculations instead of Anomalib's implementation. These are methodological differences, not equivalent substitutions. Report this run as a custom PatchCore variant and compare its results accordingly. Random subsampling is selected to keep Bottle fitting simple and deterministic; it does not claim to preserve the original greedy coreset behavior.

## Run from the repository root

The project pins PyTorch 2.8.0 and torchvision 0.23.0. Use an environment where the matching torchvision ResNet-18 ImageNet weights are available (the first run may download pretrained weights).

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python models/patchcore/patchcore.py all --category bottle --run-id bottle-001 --seed 42 --coreset-ratio 0.10 --batch-size 16
python models/patchcore/patchcore.py validate --category bottle --run-id bottle-001
```

On Git Bash, activate with `source .venv/Scripts/activate` and run the same Python commands. Add `--device cuda` to the export command when using a compatible CUDA environment; otherwise it defaults to CPU. The run folder is `outputs/patchcore/bottle-001/` and contains `predictions.csv`, `run.json`, `bottle_memory_bank.pt`, and 125 maps below `bottle/`.

`run.json` records split version/seed, training and export counts, package versions, Python/platform/device/hardware, backbone and feature layers, patch and bank sizes, selection/scoring rules, memory-bank SHA-256, and elapsed fit/export times. Export time includes image preparation and model inference but excludes CSV/JSON serialization; it is a handoff diagnostic, not the protocol's controlled latency benchmark.

## Extend after Bottle

To run Tile, use `--category tile --run-id tile-001`. After reviewing Bottle, all saved categories can be run sequentially with `--category all --run-id mvtec15-001`. Each category receives its own bank and category outputs. Keep the shared split files and evaluation rules unchanged.
