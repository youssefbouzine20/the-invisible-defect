# Rime — Variational autoencoder (VAE)

Work in this folder on `feature/vae`. Start with bottle using the shared split and loader. [Team setup](../../README.md#setup) · [Load bottle](../../data/#load-the-data)

## Build and run

1. Train a variational autoencoder on the 167 normal bottle training images. Use the 42 normal validation images to choose the checkpoint and settings.
2. Record the reconstruction loss, KL weight, and scoring rule. For reproducible inference, decode the latent mean or record the sampling seed, sample count, and how you combine the samples.
3. Freeze the checkpoint, preprocessing, and scoring rule before exporting predictions for validation and test. Keep the heatmaps aligned with the full image.
4. After bottle works, repeat for other categories using a separate model and each category's saved split.

## Hand back

- Open a GitHub pull request with your code and exact commands to install dependencies, train, and export.
- Share `outputs/vae/<run-id>/` with Youssef. Include 125 bottle prediction rows, one heatmap per row, and `run.json`. Provide the exact checkpoint used for that run. [Required export format](../../README.md#what-to-hand-back)
