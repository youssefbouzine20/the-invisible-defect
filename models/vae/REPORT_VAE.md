# Technical Report Section: Convolutional Variational Autoencoder (ConvVAE)
**Project**: *The Invisible Defect: Beyond Reconstruction*  
**Course**: Deep Learning (BDIA 2, ENSA Tétouan) — Dr. A. Belcaid  
**Author**: Rime Khazraoui  
**Component**: Probabilistic Latent Generative Modeling (`ConvVAE` on MVTec AD — `bottle`)  

---

## 1. Problem Statement & Motivation

In unsupervised visual industrial inspection, models are trained exclusively on defect-free (*nominal*) samples and must detect unseen structural anomalies at inference time without pixel-level supervision during training.

A standard Convolutional Autoencoder (CAE) trained with Mean Squared Error (MSE) exhibits two well-known failure modes on industrial glass surfaces such as MVTec AD `bottle`:
1. **Sensitivity to Specular Reflections and Illumination Shifts**: Raw pixel-wise quadratic penalties treat harmless specular highlights and minor ambient brightness shifts as large reconstruction errors ("pixel agreement is not semantic agreement"), generating false-positive alarms.
2. **Loss of Structural Edge Sensitivity**: Physical defects such as micro-cracks, chipped glass edges (`broken_small`, `broken_large`), and surface foreign material (`contamination`) manifest primarily as abrupt spatial discontinuities and local surface-normal shadow transitions, which can be diluted when averaged globally by pixel-level MSE.

To overcome these limitations, we formulate a **Convolutional Variational Autoencoder (`ConvVAE`)** with a compact probabilistic latent bottleneck, a multi-cue structural and gradient-aware ELBO objective, and a dual-signal anomaly scoring mechanism calibrated strictly on nominal validation samples.

---

## 2. Dataset Protocol & Regularized Preprocessing

Experiments follow the unified team benchmark partition (`splits/bottle.json`) on the MVTec AD `bottle` category ($224 \times 224 \times 3$ RGB inputs normalized to $[0, 1]$):
* **Training Set**: 167 nominal (`train/good`) images.
* **Validation Set**: 42 nominal (`train/good`) images (unseen during parameter updates, used strictly for early stopping and statistical calibration).
* **Test Set**: 83 images (20 nominal `test/good`, 20 `broken_large`, 22 `broken_small`, 21 `contamination`) with pixel-level binary ground-truth masks.

During training only, two physically grounded augmentations are applied:
* **Micro-Affine Jitter** (`RandomAffine(degrees=2, translate=(0.02, 0.02))`): Enforces tolerance to minor object positioning offsets without introducing boundary artifacts.
* **Conservative Photometric Jitter** (`ColorJitter(brightness=0.04, contrast=0.03)`): Absorbs mild ambient lighting fluctuations while remaining narrow enough to preserve sensitivity to dark `contamination` spots.

Validation and test images undergo deterministic resizing and tensor scaling only.

---

## 3. Model Architecture (`ConvVAE`)

Our `ConvVAE` (`models/vae.py`) uses a symmetric convolutional encoder-decoder architecture with dual Gaussian latent heads:

| Stage | Architecture Details | Output Shape |
| :--- | :--- | :--- |
| **Input** | RGB image normalized to $[0, 1]$ | `(B, 3, 224, 224)` |
| **Encoder** | 5 × (`Conv2d(k=4, s=2, p=1)` → `BatchNorm2d` → `LeakyReLU(0.2)`), channels $3 \to 32 \to 64 \to 128 \to 256 \to 512$ | `(B, 512, 7, 7)` |
| **Latent Heads** | Flattened vector (`25,088`) → parallel linear projections `fc_mu` and `fc_logvar` | `mu, logvar: (B, 128)` |
| **Latent Code ($z$)** | Reparameterization during training: $z = \mu + \exp(0.5 \cdot \log \sigma^2) \odot \epsilon$, $\epsilon \sim \mathcal{N}(0, I_{128})$. Deterministic mean $z = \mu$ during evaluation. | `(B, 128)` |
| **Decoder** | Linear projection `128 → 25,088` → reshaped `(512, 7, 7)` → 4 × (`ConvTranspose2d(k=4, s=2, p=1)` → `BatchNorm2d` → `LeakyReLU(0.2)`) → final `ConvTranspose2d` + `Sigmoid` | `(B, 3, 224, 224)` |

### Why a Compact 128-Dimensional Bottleneck?
Whereas generative synthesis benefits from high-capacity bottlenecks, unsupervised anomaly detection relies on an **information bottleneck**: compressing into $d = 128$ latent coordinates forces the decoder to represent only global nominal geometry (bottle symmetry, neck contour, glass base) while discarding localized irregular cracks or contaminations. Consequently, defective inputs are reconstructed as "healed" nominal bottles, creating high residual contrast against the true input.

---

## 4. Training Objective: Structural ELBO & KL Annealing

Rather than optimizing standard pixel MSE, we minimize a composite Evidence Lower Bound (ELBO) objective:

$$\mathcal{L}_{\text{total}}(x, \hat{x}, \mu, \log \sigma^2) = \mathcal{L}_1(x, \hat{x}) + \big(1 - \text{SSIM}(x, \hat{x})\big) + 0.5 \, \mathcal{L}_{\text{Sobel}}(x, \hat{x}) + \beta(t) \, D_{\text{KL}}\big(q_\phi(z \mid x) \,\|\, p(z)\big)$$

1. **$\mathcal{L}_1$ Pixel Residual**: Provides robust pixel fidelity without over-penalizing sharp local outliers.
2. **Differentiable SSIM ($1 - \text{SSIM}$)**: Evaluates local luminance, contrast, and structure independently over $11 \times 11$ Gaussian windows ($\sigma = 1.5$), suppressing false alarms from uniform lighting shifts and specular reflections.
3. **2D Sobel Surface Gradient Loss ($\mathcal{L}_{\text{Sobel}}$)**: Computes $\mathcal{L}_1$ discrepancy between horizontal and vertical Sobel intensity gradients on luminance-weighted grayscale projections, forcing the decoder to reconstruct crisp nominal edges.
4. **Monotonic KL Annealing**: The analytical Gaussian KL divergence,
   $$D_{\text{KL}} = -\frac{1}{2B}\sum_{i=1}^{B}\sum_{j=1}^{128}\Big(1 + \log \sigma_{ij}^2 - \mu_{ij}^2 - \sigma_{ij}^2\Big),$$
   is warmed up linearly over the first 25 epochs via $\beta(t) = \min(0.0003, \, 0.0003 \cdot t / 25)$. This prevents early **posterior collapse**, ensuring the latent space encodes meaningful structural identity before prior regularization reaches full strength.

Training is performed for **150 epochs** using `AdamW` (`lr = 3e-4`, `weight_decay = 1e-5`) and a `CosineAnnealingLR` schedule (`eta_min = 1e-6`), checkpointing the lowest validation reconstruction loss (`L1 + (1 - SSIM)`).

---

## 5. Pure Reconstruction Anomaly Localization & Scoring

At inference (`model.eval()` and `torch.inference_mode()`), evaluation is performed deterministically by decoding the posterior mean $\mu(x)$ without random sampling.

### 5.1 Spatial Localization Map ($224 \times 224$ `float32`)
We fuse three complementary pixel-level discrepancy cues:
$$M_{\text{raw}}(x, \hat{x}) = 0.4\,|x - \hat{x}|_{\text{ch}} + 0.4\,\big(1 - \text{SSIM}_{\text{map}}(x, \hat{x})\big)_{\text{ch}} + 0.2\,\big|\nabla_{\text{Sobel}}(x) - \nabla_{\text{Sobel}}(\hat{x})\big|$$
followed by a $15 \times 15$ 2D Gaussian filter ($\sigma = 2.0$) to suppress high-frequency sensor noise while preserving localized fracture boundaries.

### 5.2 Image-Level Anomaly Score
Rather than averaging over the entire bottle background (which dilutes small localized defects), we take the upper tail of the smoothed residual map:
$$S(x) = \text{Percentile}_{99.5}(M_{\text{smooth}})$$

---

## 6. Quantitative & Ablation Results (`MVTec AD - Bottle`)

| ConvVAE Configuration | Best Val Loss | Image AUROC | Key Takeaway |
| :--- | :---: | :---: | :--- |
| **v1 Baseline** (`latent_dim=256`, L1 + SSIM + KL, $\sigma=4.0$) | `0.1506` | `88.10%` | Outperforms raw MSE intuition; wide 256-dim bottleneck and $\sigma=4.0$ slightly blur fine cracks. |
| **v1 + Sobel Scoring Tuning** ($\sigma=3.0$, max score) | `0.1506` | `89.44%` | Edge-aware post-processing sharpens crack separation. |
| **v2 Pure Reconstruction** (`latent_dim=128`, +Sobel training, $\sigma=2.0$, Final Run) | `0.1207` | **`92.54%`** | **+4.44% over baseline** using pure visual reconstruction error with zero overfitting. |

**Final Benchmark Metrics (Official 125-Sample Team Split)**:
* **Image-level AUROC (Detection)**: `92.54%`
* **Pixel-level AUROC (Localization)**: `87.04%`
* **Validation Nominal Mean / Max (`n=42`)**: `0.3978 / 0.4893`
* **Unseen Test Normal Mean / Max (`n=20`)**: `0.4176 / 0.5202`
* **Unseen Test Defective Mean / Min / Max (`n=63`)**: `0.5858 / 0.3909 / 0.7855`
* **Threshold Sensitivity (Validation-Only Calibration)**:
  * **95th percentile (`0.4532`)**: `84.34%` Accuracy, `85.71%` Recall (`54/63`), `4/20` False Positives.
  * **99th percentile (`0.4755`)**: `84.34%` Accuracy, `80.95%` Recall (`51/63`), `1/20` False Positives.

### Positioning Within the Team Benchmark
| Model | Owner | Pre-trained Backbone? | Image AUROC | Operational Profile |
| :--- | :--- | :---: | :---: | :--- |
| **Standard CAE** | Omar | No (from scratch) | `[Insert Omar's AUROC]` | Baseline pixel MSE reconstruction. |
| **ConvVAE (Ours)** | **Rime** | **No (167 images only)** | **`92.54%`** | Lightweight (~few MB), single-pass real-time inference, pure reconstruction anomaly maps. |
| **PatchCore** | Houssam | Yes (ImageNet, 1.2M imgs) | `[Insert Houssam's AUROC]` | Near-ceiling accuracy via coreset nearest-neighbor memory bank; high RAM footprint and no generative reconstruction. |

---

## 7. Critical Discussion & Theoretical Limitations

To evaluate our model rigorously, we note four structural boundaries inherent to ConvVAE:
1. **Gaussian Bottleneck Smoothing & Subtle Contamination Limits**: Optimizing the continuous unimodal Gaussian ELBO acts as a mild low-pass filter, softening fine micro-textures compared to nearest-neighbor feature banks (`PatchCore`). In error analysis on the 63 defective test images, 4 of the 5 lowest-scoring missed defects were faint, low-contrast `contamination` cases (`contamination/009.png`: `0.3909`, `019.png`: `0.4054`, `016.png`: `0.4214`, `003.png`: `0.4227`) plus one subtle chip (`broken_small/005.png`: `0.4220`) at `224×224` resolution.
2. **Global Alignment Assumption**: Fixed-grid convolutional comparison assumes centered objects (valid for MVTec's controlled turntable); unconstrained conveyor belts would require an upstream bounding-box detector or Spatial Transformer Network (STN).
3. **Defect-Scale Sensitivity of $\sigma$**: A Gaussian smoothing width of $\sigma = 2.0$ suits `bottle` cracks and contaminations; thin hairline scratches (e.g., `cable` or `screw`) require cross-validating smaller kernels.
4. **1D Latent Vector vs. Spatial Bottleneck**: Flattening $512 \times 7 \times 7 \to 128$ adheres to the course standard $z \in \mathbb{R}^d$ prior, whereas a fully convolutional spatial latent grid ($H' \times W' \times C'$) could preserve finer local geometry as a future extension.
