# ConvVAE — MVTec AD Benchmark (15 Categories)

**Author**: Rime Khazraoui  
**Course**: Deep Learning (BDIA 2, ENSA Tétouan — Dr. A. Belcaid)  
**Project**: *The Invisible Defect: Beyond Reconstruction*

This directory contains the Convolutional Variational Autoencoder (`ConvVAE`) implementation, executed 15-category notebook, evaluation/benchmark scripts, figures, and experimental research report across all **15 MVTec AD categories** (`10` objects and `5` textures).

---

## Verified Results (2,451 Scored Images)

| Metric | ConvVAE (Raw) | ConvVAE (Adjusted) | Omar's CAE (Dual) |
| :--- | ---: | ---: | ---: |
| **15-category Mean Image AUROC** | **74.16%** | **78.62%** | `73.16%` |
| **15-category Mean Image AP** | **87.91%** | — | `88.11%` |
| **15-category Mean Pixel AUROC** | **85.25%** | **85.25%** | `78.98%` |
| **15-category Mean Pixel AP** | **26.34%** | **26.34%** | `20.01%` |
| **Bottle Image AUROC** | **92.54%** | **96.51%** | `91.60%` |
| **Bottle Pixel AUROC / AP** | **86.54% / 38.16%** | **86.54% / 38.16%** | `— / 16.6%` |

- **Generalization (no systematic overfitting):** Mean `|val_normal_mean - test_normal_mean| = 0.0298` across all 15 categories.
- **Latency & Memory (Tesla T4, batch size 1):** `4.724 ms` mean category median latency (`8.195 ms` max p95), `142.47 MiB` peak GPU allocation.
- **Full Research Report:** [`REPORT_VAE.pdf`](REPORT_VAE.pdf) (16 pages, LaTeX-style with all 19 figures and code walkthrough).

---

## Contents

| File | Purpose |
| :--- | :--- |
| `vae_mvtec_all15_pipeline.ipynb` | Executed 15-category Kaggle notebook (`2,903` train / `726` val / `1,725` test; `2,451` exported rows). |
| `REPORT_VAE.pdf` | Final 16-page research report with tables, equations, code walkthrough, and all 19 figures. |
| `REPORT_VAE.md` | Markdown source of the experimental report. |
| `build_paper_pdf.py` | Script used to compile `REPORT_VAE.pdf` via headless Chrome. |
| `models/vae.py` | `ConvVAE` architecture (`encoder`, `reparameterize`, `decoder` with deterministic $\mu$ inference). |
| `losses/ssim_loss.py` | Differentiable SSIM, Sobel gradient loss, and annealed KL ELBO objective. |
| `dataset.py` | MVTec AD data loaders supporting shared `splits/<category>.json` manifests. |
| `score.py` | Multi-cue anomaly map (`L1 + SSIM + Sobel`), 99.5th-percentile scoring, and location-adjusted median/MAD reference. |
| `train.py` | CLI trainer (`--categories all`) saving one best-validation checkpoint per category. |
| `export_predictions.py` | Exports `predictions.csv` (`2,451` rows), `224×224` `float32` `.npy` heatmaps, and `run.json`. |
| `benchmark.py` | Synchronized batch-1 latency (median/p95 ms) and peak host/GPU memory measurement. |
| `figures/` | All 19 extracted qualitative exhibits and quantitative diagnostic charts. |
| `requirements.txt` | Package dependencies. |

---

## CLI Reproduction (From Repository Root)

```bash
pip install -r models/vae/requirements.txt
python -m models.vae.train --categories all --data_dir data/raw/mvtec-ad --splits_dir splits --device cuda
python -m models.vae.export_predictions --categories all --data_dir data/raw/mvtec-ad --splits_dir splits --run_id run-all15 --use_location_adjust
python -m models.vae.benchmark --categories all --data_dir data/raw/mvtec-ad
python -m data_tools.evaluate --run-dir outputs/vae/run-all15 --output outputs/vae/vae-evaluation-replay.json
```

*(Note: `/outputs/` and `/checkpoints/` are excluded by `.gitignore`, so `vae_export_all15.zip` and trained checkpoints are shared separately for Youssef's common evaluator.)*
