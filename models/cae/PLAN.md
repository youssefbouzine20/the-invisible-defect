# Omar’s CAE implementation plan

This document records the experiment design. The [running guide](README.md) contains the current setup and commands. The first full bottle run uses 20 of the proposed maximum of 100 epochs.

The follow-up experiment holds the architecture and score fixed at 16 bottleneck channels, L1 loss and top-1% pooling. It compares the best normal-validation checkpoint through epoch 20 with the best through the full CUDA run. Up to 100 epochs with 12 epochs of patience define the shared category recipe. Each category starts from new weights. The original CPU run is a historical reference, and the two CUDA checkpoints provide the controlled training-budget comparison.

**Your first milestone is a reproducible detector for `bottle`.** Youssef should be able to load your checkpoint, give it a prepared image, and get back a score for the whole bottle and a heatmap showing where it may be defective. The architecture and training settings below are proposed starting points. The image size, splits, and export format come from the [team’s experiment protocol](../../docs/experiment_protocol.md).

### 1. Understand the signal and prepare one batch

Imagine a bottle with a chip in its rim. The encoder compresses the image, and the decoder tries to reconstruct it. If the decoder has learned what an intact rim looks like and fills in the chip, the difference between the two images highlights the damage. If it copies the chip, the detector can miss it. A slight shift in a healthy rim can also produce a false alarm. Inspecting the reconstruction and its error map helps distinguish these cases.

- Use the bottle images included in this checkout. The first training ID in the shared split resolves to `data/raw/mvtec-ad/bottle/train/good/009.png` from the project root. [Dataset and loading example](../../data/README.md#load-the-data)
- Follow the project setup. For the proposed PyTorch implementation, record the installed PyTorch version and the installation command for your machine in this folder. [Project setup](../../README.md#setup)
- Call `category_image_ids` with `splits/bottle.json`, then call `prepare_image` for each ID and convert its array with `torch.from_numpy`. The input image is also the training target. Keep the ID alongside the tensor so you can trace every prediction back to its image. [Shared preparation functions](../../data_tools/preparation.py)
- **Check the batch.** Confirm that the 167 training IDs and 42 validation IDs are unique and disjoint. Display one prepared image and check that a batch has shape `(B, 3, 224, 224)`, dtype `float32`, and values in `[0, 1]`.

### 2. Build the baseline and check that it learns

| Component | Proposed first experiment | Reason |
| --- | --- | --- |
| Encoder | Use four 3 × 3 convolutions with stride 2, padding 1, ReLU, and 32, 64, 96, and 128 channels. Project to 16 channels with a 1 × 1 convolution. | The image width falls from 224 to 112, 56, 28, and 14. The 16 × 14 × 14 bottleneck preserves spatial layout while limiting how much detail the model can copy. |
| Decoder | Use four blocks that double the resolution by bilinear upsampling, followed by a 3 × 3 convolution with padding 1 and ReLU. Use 96, 64, 32, and 16 channels. Finish with a 1 × 1 RGB projection and a sigmoid. | The output matches the input size and range. All image information passes through the bottleneck. |
| Training | Start from random weights with seed 42. Use mean absolute error (L1), Adam at 0.001, a batch size of 16, and no augmentation. Train for up to 100 epochs and stop after 12 epochs without a lower mean validation L1. | L1 measures the pixel difference used in the baseline heatmap. Keep the checkpoint from the epoch with the lowest validation L1. |

**First, deliberately overfit four normal training images.** Plot the loss and display each input beside its reconstruction and error map. Look for falling loss and details that distinguish one bottle from another. If all four outputs stay gray or identical, check the input range, output shape, and whether the optimizer updates the weights. Then start again with fresh weights for the run on all 167 training images.

During the full run, save training and validation loss curves. At each checkpoint, compare the same six normal validation bottles using a fixed heatmap color scale. Note whether errors consistently follow healthy rims, reflections, or the background. Validation loss tells you how well the CAE reconstructs healthy bottles. The final evaluation measures whether it detects defects.

### 3. Turn reconstruction error into an anomaly score

At each pixel, average the absolute input–reconstruction difference over the three color channels. This gives one 224 × 224 error map. For the image score, start with the **mean of the 502 largest errors**. That is the highest 1% of the 50,176 pixels, rounded up. Averaging the whole map can dilute a small chip, while taking the maximum can let one bright pixel dominate. Fix the fraction before scoring the official test set.

- **Check the math.** Identical images should produce a zero map and score. Next compare an all-black RGB image with a copy containing a white 10 × 10 square. Expect a map of 1 on the square and 0 elsewhere, and a score of approximately 0.199 (`100 / 502`). Place the square at known, unequal row and column offsets to catch a transposed map.
- **Preserve the scale.** Use raw map values for both scoring and export. Scaling each map to its own minimum and maximum can make a tiny residual on a healthy bottle look as strong as a large defect. Apply color only when making figures.
- **Optional experiment.** If healthy edges or textures dominate validation heatmaps, try a local structural similarity (SSIM) map using `(1 - SSIM) / 2` on reconstructions from the same checkpoint. Keep the top-502 pooling rule. Fix the window, border handling, and `data_range=1` before testing. Report L1 as the primary result and SSIM as a separate experiment. Bergmann and colleagues studied this approach for texture defects. [Research paper](https://arxiv.org/abs/1807.02011)

### 4. Implement, export, and verify the bottle run

| Proposed file | Responsibility |
| --- | --- |
| `model.py` | Define the CAE and one prediction function that returns both the score and heatmap. The exporter and Youssef’s speed benchmark can call the same function. |
| `train.py` | Load the shared splits, train one category, log losses, and save the best validation checkpoint. |
| `export.py` | Reload the checkpoint in evaluation mode, disable gradients, call the same prediction function for validation and test, and write the results. |

1. Freeze the checkpoint, preprocessing, and scoring rule before scoring the official test images. Once the modules exist, document the exact installation, training, and export commands. Run the modules from the project root using `python -m models.cae.train` and `python -m models.cae.export` with the arguments your implementation defines.
2. Check that `outputs/cae/<run-id>/predictions.csv` contains exactly **125 data rows**, covering the 42 validation IDs and 83 test IDs once each. Each row must reference its own finite 224 × 224 `float32` map and contain a finite image score. A relative path such as `maps/bottle/test/broken_small/000.npy` keeps files named `000.png` in different defect groups distinct.
3. Supply `run.json` and the checkpoint named in it. Record the Git commit used for the run, split version, seed, package versions, device, architecture, training settings, selected epoch, and scoring formula. **Verify the handoff.** Start a new process, reload the checkpoint, and reproduce one validation score and its map within numerical tolerance.

### 5. Compare with Rime and Houssam, then expand

| Question | How the team answers it |
| --- | --- |
| Does the CAE detect defective bottles? | Youssef computes image-level AUROC and average precision (AP) on 83 test images. To flag individual bottles, he sorts the 42 normal validation scores in ascending order and uses the 41st as the threshold. A score strictly above it triggers an alert. Report misses among the 63 defective bottles and false alarms among the 20 healthy ones. |
| Does it locate the defect? | Youssef upsamples the maps to the original resolution and computes pixel-level AUROC and AP against the masks. Show the same bottle for all three methods. Include the CAE reconstruction so the audience can see whether it copied a defect or raised an alarm on a healthy rim. |
| How quickly can each model inspect one item? | Supply the checkpoint and prediction function. Youssef times the methods on the same device and at the same precision with batch size one. Timing starts with a prepared input in CPU memory and ends when the score and map are back in CPU memory. The protocol uses 10 warm-up images and three timed passes, and reports median latency, 95th-percentile latency, and peak memory. |

**Suggested sequence.** Spend the first session reconstructing four bottles, the second training and inspecting the bottle baseline, and the third exporting and verifying the handoff. Then train a fresh CAE for each additional category. Agree on the next category with Rime and Houssam so all three models cover it. If the team wants a texture after the bottle experiment, `carpet` is an option. Aim for all 15 categories as compute allows, and give each category completed by all three methods equal weight in the comparison.
