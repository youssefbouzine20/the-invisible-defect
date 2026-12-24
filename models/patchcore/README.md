# PatchCore handoff

The [full export](../../outputs/patchcore/all-001/) contains 15 memory banks, 2,451 validation and test predictions and their heatmaps. The [original Bottle pilot](../../outputs/patchcore/bottle-001/) remains separate. This custom PyTorch implementation uses a frozen ImageNet backbone. The proposal originally named Anomalib.

## Protocol

Each category uses only the normal fitting IDs in its [shared split](../../splits/).
For Bottle that means 167 training images. The bank excludes the 42 validation images and
83 official test images. The full export covers 726 validation and 1,725 test images.

1. Resize the full RGB frame to 224 × 224 and apply ImageNet normalization.
2. Use a frozen ImageNet ResNet-18. Combine layer 2 (128 channels at 28 × 28) and
   bilinearly resized layer 3 (256 channels). Each image yields 784 descriptors of length 384.
3. Sample 10% of fitting descriptors uniformly without replacement, rounded to the
   nearest integer, with seed 42. Bottle has 130,928 fitting descriptors and 13,093 retained.
4. For each query patch, find its nearest Euclidean distance to the bank. Interpolate
   the 28 × 28 distance grid to 224 × 224 and take the maximum of the interpolated map.
   The [shared evaluator](../../data_tools/compare.py) applies the validation cutoff separately.

Report this as **custom PatchCore**. It omits neighborhood aggregation, greedy k-center
selection and image-level reweighting. Use the [matched T4 benchmark](../../outputs/benchmarks/t4-002/overall.csv)
for latency. Per-export durations include image preparation.

## Check the archived runs on CPU

From the repository root with the shared environment active, run

```bash
python -m unittest -v models.patchcore.test_handoff
```

The [tests](test_handoff.py) read both saved runs. They check IDs, map paths, finite
nonnegative float32 maps, score agreement with the map maximum at ten significant digits,
and bank sizes, patch counts and SHA-256 digests. They compare the 125 Bottle scores and
maps across both exports. Write scenarios use temporary folders. The checks do not load
PyTorch, deserialize banks or reproduce inference.

The [full run](../../outputs/patchcore/all-001/run.json) records revision `69ac805`.
The [pilot](../../outputs/patchcore/bottle-001/run.json) records `d0ae661`. Their source
hashes describe the earlier exporter. The current safeguards apply to future runs.
Open the [shared notebook](../../notebooks/all15_comparison.ipynb) for the 15-category comparison.

## Repeat the Bottle pilot

Use a separate model environment with compatible PyTorch and torchvision builds. The full run used torch 2.14.1+cu130 and torchvision 0.29.1+cu130 on a Tesla T4. Install the shared project requirements in that environment. Torchvision may download the original ResNet-18 weights on first use.

From the repository root, choose an unused run ID and run the following in Git Bash. Add `--device cuda` to the first command on a compatible GPU.

```bash
python models/patchcore/patchcore.py all --category bottle --run-id bottle-repeat --seed 42 --coreset-ratio 0.10 --batch-size 16
python models/patchcore/patchcore.py validate --category bottle --run-id bottle-repeat
```

For a full repeat, pass `--category all` to both commands with a new ID. One invocation
reserves the directory for all 15 categories. Every existing run directory, including a
partial one, is refused. Preserve interrupted runs and choose another ID. The export
writes its manifest after all requested categories have finished.
