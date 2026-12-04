# Rime — Convolutional Variational Autoencoder (ConvVAE)

This folder contains the **ConvVAE** implementation, Kaggle/Colab notebook, evaluation report, and qualitative visual results for the **`bottle`** benchmark (`feature/vae` branch).

---

## 1. Summary of Approach & Compliance

* **Model**: 5-layer Convolutional Variational Autoencoder (`ConvVAE`, `latent_dim=128`) trained **from scratch** (zero external pre-training).
* **Data Split (`splits/bottle.json`)**:
  * **Train**: `167` normal images (`224 × 224` RGB in `[0, 1]`), augmented only during training with `RandomAffine(degrees=2, translate=(0.02, 0.02))` and `ColorJitter(brightness=0.04, contrast=0.03)`.
  * **Validation**: `42` normal images (frozen during gradient updates; used strictly for best checkpointing and threshold calibration).
  * **Test**: `83` official test images (`20` normal + `63` defective across `broken_large`, `broken_small`, `contamination`).
* **Loss Function**:
  $$\mathcal{L} = 1.0\,\mathcal{L}_1 + 1.0\,(1 - \text{SSIM}) + 0.5\,\mathcal{L}_{\text{Sobel}} + \beta(t)\,D_{\text{KL}}$$
  with monotonic KL annealing from `0` to `0.0003` over the first `25` epochs (150 epochs total, `AdamW` `lr=3e-4`, `CosineAnnealingLR`).
* **Deterministic Inference & Pure Reconstruction Scoring**:
  * At test time (`model.eval()` and `torch.inference_mode()`), only the deterministic latent mean $\mu(x)$ is decoded (no random sampling noise).
  * Spatial anomaly map (`224 × 224`, `float32`): Gaussian-smoothed ($\sigma=2.0$) `0.4 * L1 + 0.4 * (1 - SSIM) + 0.2 * Sobel`.
  * Image anomaly score: `percentile_99.5(heatmap)`.

---

## 2. Verified Bottle Results (Zero Overfitting)

| Metric | Value | Notes |
| :--- | :---: | :--- |
| **Image-level AUROC** | **92.54%** | Official 83-image test split |
| **Pixel-level AUROC** | **87.04%** | Against MVTec ground-truth masks |
| **Validation Normal Mean / Max (`n=42`)** | `0.3978 / 0.4893` | Strictly unseen during weight updates |
| **Unseen Test Normal Mean / Max (`n=20`)** | `0.4176 / 0.5202` | Matches validation distribution |
| **Unseen Test Defective Mean / Min / Max (`n=63`)** | `0.5858 / 0.3909 / 0.7855` | Clear separation from normal scores |
| **Accuracy / Recall @ 95th pct (`0.4532`)** | `84.34%` / `85.71%` (`54/63`) | `4/20` false positives |
| **Accuracy / Recall @ 99th pct (`0.4755`)** | `84.34%` / `80.95%` (`51/63`) | `1/20` false positives |

### Error Analysis (Lowest-Scoring Defective Samples)
Four of the five lowest-scoring defective images are subtle, low-contrast `contamination` anomalies at `224 × 224` (`contamination/009.png`: `0.3909`, `019.png`: `0.4054`, `016.png`: `0.4214`, `003.png`: `0.4227`) plus one small chip (`broken_small/005.png`: `0.4220`). This reflects the natural smoothing limit of a continuous Gaussian VAE bottleneck and motivates comparing against PatchCore.

---

## 3. Qualitative Visual Results (`results/`)

All three qualitative comparison figures (Input | Ground Truth Mask | ConvVAE Reconstruction from $\mu$ | Anomaly Heatmap) are stored in [`results/`](results/):

1. **Unseen Normal Sample (`bottle/test/good/000.png`)**  
   ![Unseen Normal Sample](results/exhibit_good.png)
2. **Defective Sample — Small Break (`bottle/test/broken_small/000.png`)**  
   ![Broken Small Sample](results/exhibit_broken_small.png)
3. **Defective Sample — Contamination (`bottle/test/contamination/000.png`)**  
   ![Contamination Sample](results/exhibit_contamination.png)

---

## 4. Files in This Folder

* `vae_mvtec_pipeline.ipynb` — Complete end-to-end GPU notebook (data verification, model, `train_one_epoch` / `validate`, AUROC check, 125-row export, qualitative plots).
* `REPORT_VAE.md` — Written technical report section for the VAE component.
* `requirements.txt` — PyTorch and evaluation dependencies required for VAE.
* `results/` — Qualitative 4-panel PNG figures (`exhibit_good.png`, `exhibit_broken_small.png`, `exhibit_contamination.png`).

---

## 5. Setup, Training & Export Commands

### Install VAE Dependencies
Inside the repository root virtual environment:
```bash
pip install -r models/vae/requirements.txt
```

### Run via Notebook (Recommended — GPU)
Open `models/vae/vae_mvtec_pipeline.ipynb` (on Kaggle or Google Colab with T4 GPU) and run all cells sequentially. It reads `splits/bottle.json` and `data/raw/mvtec-ad/`, trains `ConvVAE` for 150 epochs, saves `checkpoints/best_vae.pth`, verifies metrics, and packages `outputs/vae/run-01/` (`predictions.csv` with 125 rows, 125 `224×224` `float32` `.npy` heatmaps, and `run.json`) into `vae_handoff_run01.zip`.

---

## 6. Benchmark Handoff (Sent Separately per `.gitignore`)

Because `/outputs/` and `/checkpoints/` are excluded in the repository `.gitignore`:
* **`outputs/vae/run-01/`** (`predictions.csv`, `run.json`, `maps/bottle/*.npy`) is delivered via `vae_handoff_run01.zip`.
* **Trained Checkpoint**: `best_vae.pth` (delivered alongside the run zip).
