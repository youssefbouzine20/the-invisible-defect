# The Invisible Defect

### Experimental research report

**Detecting and localizing industrial defects with a convolutional variational autoencoder**

Reconstruction, structural scoring, and a 15-category comparison on MVTec AD

Rime Khazraoui

Deep Learning, BDIA 2, ENSA Tétouan (course by A. Belcaid)

December 2026

---

## Abstract

An autoencoder can reproduce a defect and still assign a healthy part a large reconstruction error.
We studied a convolutional variational autoencoder (ConvVAE) trained from scratch on normal images
for each of the 15 MVTec AD categories, scoring and localizing from the reconstruction alone.
Across all 15 categories (`2,451` scored validation and test images), the ConvVAE achieved a mean
raw image AUROC of **0.7416** (**0.7862** with a location-specific healthy reference), a mean image
AP of **0.8791**, a mean pixel AUROC of **0.8525**, and a mean pixel AP of **0.2634**. On the
reference Bottle split, the ConvVAE reached image AUROC **0.9254** (**0.9651** location-adjusted),
pixel AUROC **0.8654**, and pixel AP **0.3816**. Healthy validation and unseen-test score
distributions closely align across categories (mean absolute gap **0.0298**), showing no systematic
overfitting, while diagnostic checks reveal two concrete failure modes on textures: validation-to-test
nominal shift on Leather and Carpet, and partial KL collapse on Tile and Wood. Batch-1 GPU profiling
on a Tesla T4 measured a mean category median latency of **4.724 ms** and peak GPU allocation of
**142.47 MiB**.

## 1 Research question

For an inspector, deciding whether a part needs attention and locating suspicious material are
distinct tasks. A reconstructive detector answers both from the same residual, so the two answers
can disagree. A specular reflection on glass can produce a large residual on a healthy part. A
faint defect spread across a genuinely damaged patch can produce a small one. Both failures occur
downstream of the same reconstruction.

We asked three questions. Can a variational bottleneck trained from scratch reconstruct nominal
structure accurately enough that a purely reconstructive score separates healthy from defective
parts? Does a location-specific healthy reference computed on identical reconstructions improve
image ranking across categories, and when does it fail? How do object and texture categories behave
under one frozen architecture, loss, and scoring rule?

This study is one component of a team comparison on the same MVTec AD protocol alongside a
convolutional autoencoder (CAE) and a nearest-neighbor feature-bank method (PatchCore).

## 2 From healthy images to a variational reconstruction model

### 2.1 Protocol and splits

MVTec AD contains normal training images and official test images with image labels and
native-resolution masks [1]. The healthy training IDs were sorted, shuffled with seed 42, and the
first 20% (rounded) reserved for validation. Across the 15 categories this gives **2,903** healthy
fitting images, **726** healthy validation images, and **1,725** official test images (**2,451**
scored rows per model). Bottle contributes 167 fitting images, 42 validation images, 20 healthy test
images, and 63 defective test images.

The common loader converts the full frame to RGB, resizes it bilinearly to `224 × 224`, scales
intensity to `[0, 1]`, and returns a channel-first `float32` tensor. Each category has its own
model. Training applies two conservative augmentations: micro-affine jitter (`RandomAffine`, 2
degrees, 2% translation) and mild photometric jitter (`ColorJitter`, brightness 0.04, contrast
0.03). Validation and test images are deterministic.

### 2.2 Architecture

| Stage | Operation | Output shapes |
| :--- | :--- | :--- |
| Input | Full frame | `3 × 224 × 224` |
| Encoder | Five stride-2 convolutions, `Conv2d(k=4, s=2, p=1)`, batch norm, leaky ReLU | `32@112, 64@56, 128@28, 256@14, 512@7` |
| Latent heads | Flatten to 25,088, then two linear layers | `mu, logvar: 128` |
| Latent code | `z = mu + exp(0.5 logvar) * eps`, `eps ~ N(0, I)`; `z = mu` at inference | `128` |
| Decoder | Linear to 25,088, reshape `512 × 7 × 7`, four transposed convolutions, batch norm, leaky ReLU | `256@14, 128@28, 64@56, 32@112` |
| Output | One transposed convolution, sigmoid | `3 × 224 × 224` |

The bottleneck holds 128 values for 150,528 input values, a 1,176:1 compression ratio. The decoder
must therefore represent recurring nominal structure (such as bottle symmetry or grid regularity)
and cannot store a localized crack. A defect tends to be decoded as a healed nominal part, leaving
a large residual against the true input.

### 2.3 Training objective

Rather than plain pixel MSE, we minimize a composite variational objective:

$$\mathcal{L} = \mathcal{L}_{1} + (1-\mathrm{SSIM}) + 0.5\,\mathcal{L}_{Sobel} + \beta(t)\,D_{KL}$$

The first three terms act on the reconstruction. $\mathcal{L}_1$ penalizes absolute deviation,
$1-\mathrm{SSIM}$ penalizes structural disagreement over `11 × 11` Gaussian windows ($\sigma=1.5$),
and the Sobel term penalizes gradient mismatch on luminance projections. The last term is the
analytic Gaussian KL divergence,

$$D_{KL} = -\frac{1}{2B}\sum_{i=1}^{B}\sum_{j=1}^{128}(1+\log\sigma_{ij}^2-\mu_{ij}^2-\sigma_{ij}^2)$$

annealed linearly over the first 25 epochs with $\beta(t)=\min(0.0003,\,0.0003\,t/25)$. Training
uses AdamW (`lr = 3e-4`, `weight_decay = 1e-5`) and a cosine schedule to `1e-6` for **150 epochs**
at batch size 16 and seed 42. Model selection retains the lowest healthy-validation reconstruction
loss, $\mathcal{L}_1 + (1-\mathrm{SSIM})$. Total training time across all 15 categories on a Tesla
T4 GPU was **46.6 minutes**.

## 3 Scoring a reconstruction

At inference the model runs in evaluation mode (`model.eval()` and `torch.inference_mode()`) and
decodes the posterior mean $\mu$ deterministically, so one forward pass produces both scores. The
localization map combines three residuals:

$$M_{raw}(x,\hat{x}) = 0.4\,|x-\hat{x}|_{ch} + 0.4\,(1-\mathrm{SSIM}_{map}(x,\hat{x}))_{ch} + 0.2\,|\nabla_{Sobel}(x)-\nabla_{Sobel}(\hat{x})|$$

followed by a `15 × 15` Gaussian blur ($\sigma = 2.0$) to suppress sensor noise while preserving
localized fracture boundaries.

**Raw image score.** $S(x) = \text{Percentile}_{99.5}(M_{raw})$ captures the upper tail of the
smoothed map so a small defect is not diluted by the healthy background.

**Location adjustment.** Reconstruct the healthy fitting images. At each coordinate compute the
median residual $m(p)$ and scaled median absolute deviation $d(p)$. The normalized map is

$$A(p) = \frac{\max(M_{raw}(p)-m(p),\,0)}{\max(1.4826\,d(p),\,0.01)}$$

and the adjusted image score is the mean of the largest $\lceil 0.01HW\rceil$ pixels of $A$. Because
each pixel is normalized against the same coordinate across healthy training images, alignment and
repeatable object boundaries strongly influence whether adjustment helps or hurts.

## 4 Bottle: detailed analysis and operating point

### 4.1 Metrics and validation operating points

| Metric | Value |
| :--- | :--- |
| Image AUROC (raw / location-adjusted) | **0.9254 / 0.9651** |
| Image AP | **0.9775** |
| Pixel AUROC / Pixel AP | **0.8654 / 0.3816** |
| Validation nominal mean / max (`n = 42`) | `0.4015 / 0.4838` |
| Unseen test normal mean / max (`n = 20`) | `0.4226 / 0.5252` |
| Unseen test defective mean / min (`n = 63`) | `0.5896 / 0.4011` |
| 95th-percentile threshold (`0.46303`) | `83.13%` accuracy, `84.13%` recall (`53/63`), `4/20` FA |
| 41st-of-42 threshold (`0.46558`) | `81.93%` accuracy, `82.54%` recall (`52/63`), `4/20` FA |
| 99th-percentile threshold (`0.47630`) | `84.34%` accuracy, `82.54%` recall (`52/63`), `2/20` FA |

The validation and unseen-test normal means closely agree (`0.4015` vs. `0.4226`), confirming no
overfitting to the 167 fitting bottles.

### 4.2 Failure analysis by defect type and size (Bottle)

At the team's 41st-of-42 validation threshold (`0.46558`), the detector flagged **52 of 63**
defective bottles (11 misses):

| Defect type | Total | Detected | Detection rate | Mean score |
| :--- | ---: | ---: | ---: | ---: |
| `broken_large` | 20 | 20 | **100.0%** | `0.6274` |
| `broken_small` | 22 | 20 | **90.9%** | `0.6142` |
| `contamination` | 21 | 12 | **57.1%** | `0.5278` |

By native mask-area band: `0.1%–<1%` detected `2/3` (`66.7%`, mean `0.5739`), and `≥1%` detected
`50/60` (`83.3%`, mean `0.5904`). Eight of the ten weakest missed defects were faint
`contamination` anomalies (e.g., `contamination/009.png` at `0.4011` and `contamination/019.png` at
`0.4140`), plus `broken_small/005.png` (`0.4171`) and `broken_small/015.png` (`0.4491`).

### 4.3 Bottle exhibits

![Bottle good](figures/exhibit_bottle_good.png)
*Figure 1. Bottle, good. Nominal geometry is reconstructed with low residual.*

![Bottle broken_small](figures/exhibit_bottle_broken_small.png)
*Figure 2. Bottle, broken_small. The composite SSIM and Sobel residual localizes the rim break.*

![Bottle contamination](figures/exhibit_bottle_contamination.png)
*Figure 3. Bottle, contamination. Low-contrast surface soiling produces a localized but weaker residual.*

![Bottle reconstruction check](figures/fig_reconstruction_grid.png)
*Figure 4. Bottle reconstruction check across nominal and defective classes.*

![Bottle ROC and precision-recall](figures/fig_roc_pr_bottle.png)
*Figure 5. Bottle image ROC and precision-recall curves (AP = 0.978).*

![Bottle pixel ROC and precision-recall](figures/fig_pixel_roc_pr_bottle.png)
*Figure 6. Bottle pixel-level ROC and precision-recall curves computed from exported `.npy` maps.*

![Bottle score by defect type](figures/fig_score_by_defect_bottle.png)
*Figure 7. Bottle test anomaly score distribution by defect type.*

![Bottle training curve](figures/fig_training_curve_bottle.png)
*Figure 8. Bottle training objective against healthy-validation reconstruction loss over 150 epochs.*

## 5 Transfer across all 15 categories

The identical ConvVAE architecture, structural ELBO objective, and scoring rule were trained
independently on all 15 categories.

| Category | Train | Val | Test | Best Val Loss | Img AUROC (raw) | Img AUROC (adj) | Img AP | Pix AUROC | Pix AP |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Bottle | 167 | 42 | 83 | 0.1253 | 0.9254 | 0.9651 | 0.9775 | 0.8654 | 0.3816 |
| Cable | 179 | 45 | 150 | 0.4139 | 0.5525 | 0.7835 | 0.6956 | 0.8655 | 0.1137 |
| Capsule | 175 | 44 | 132 | 0.0616 | 0.5477 | 0.6478 | 0.8537 | 0.9412 | 0.1884 |
| Carpet | 224 | 56 | 117 | 0.3564 | 0.5654 | 0.5851 | 0.7505 | 0.8127 | 0.0426 |
| Grid | 211 | 53 | 78 | 0.3247 | 0.9323 | 0.9783 | 0.9708 | 0.8712 | 0.1099 |
| Hazelnut | 313 | 78 | 110 | 0.1170 | 0.9482 | 0.6375 | 0.9721 | 0.9784 | 0.6684 |
| Leather | 196 | 49 | 124 | 0.3088 | 0.7259 | 0.7242 | 0.9043 | 0.8745 | 0.3691 |
| Metal Nut | 176 | 44 | 115 | 0.2401 | 0.5323 | 0.7361 | 0.8516 | 0.8693 | 0.4553 |
| Pill | 214 | 53 | 167 | 0.0688 | 0.6798 | 0.6571 | 0.9303 | 0.9299 | 0.3151 |
| Screw | 256 | 64 | 160 | 0.0891 | 0.6874 | 0.7129 | 0.8625 | 0.9697 | 0.0875 |
| Tile | 184 | 46 | 117 | 0.8936 | 0.7219 | 0.7698 | 0.8872 | 0.3741 | 0.1055 |
| Toothbrush | 48 | 12 | 42 | 0.1661 | 0.9194 | 0.9472 | 0.9699 | 0.9679 | 0.3703 |
| Transistor | 170 | 43 | 100 | 0.1324 | 0.7237 | 0.8692 | 0.6729 | 0.8844 | 0.3256 |
| Wood | 198 | 49 | 79 | 0.4389 | 0.9509 | 0.9553 | 0.9852 | 0.7169 | 0.1938 |
| Zipper | 192 | 48 | 151 | 0.3677 | 0.7111 | 0.8246 | 0.9031 | 0.8671 | 0.2248 |
| **Mean (15)** | **2,903** | **726** | **1,725** | **0.2736** | **0.7416** | **0.7862** | **0.8791** | **0.8525** | **0.2634** |

### 5.1 Object and texture groups

| Group | Img AUROC (raw) | Img AUROC (adj) | Img AP | Pix AUROC | Pix AP |
| :--- | ---: | ---: | ---: | ---: | ---: |
| 10 objects | 0.7228 | 0.7781 | 0.8689 | **0.9139** | **0.3130** |
| 5 textures | **0.7793** | **0.8025** | **0.8996** | 0.7299 | 0.1642 |

Objects achieve much stronger pixel localization (**0.9139** vs. **0.7299** AUROC) because their
global silhouette anchors reconstruction, whereas irregular textures challenge pixel-level
localization even when image-level ranking remains competitive.

### 5.2 Generalization, distribution shift, and KL collapse diagnostics

Across all 15 categories, the mean absolute shift between healthy validation and unseen healthy test
means is **0.0298**, confirming no systematic overfitting. Two localized diagnostic findings stand
out:

1. **Nominal score shift on textures (Leather & Carpet).** On Leather, `val_normal_mean = 0.2450`
   (`max = 0.2967`) shifts up to `test_normal_mean = 0.3328` (`max = 0.3687`), producing `32/32`
   false alarms at the validation 95th-percentile threshold (`0.28`) despite strong ranking metrics
   (`0.7259` image AUROC, `0.8745` pixel AUROC, `0.3691` pixel AP). Carpet shows a similar upward
   shift (`0.4680` to `0.6340`, `12/28` false alarms). This is a threshold/domain-shift issue on
   textured surfaces rather than memorization.
2. **Partial KL collapse on Tile & Wood.** While 13 categories maintained healthy latent KL
   divergence (`22.9–299.3` at epoch 150), Tile collapsed to **KL = 3.39** (validation plateau
   `0.8936` at epoch 71, pixel AUROC **0.3741**) and Wood fell to **KL = 5.06** (validation plateau
   `0.4389` at epoch 124, pixel AUROC **0.7169**). High-frequency irregular textures reduce the
   benefit of a low-dimensional global bottleneck without free-bits or spatial latent codes.
3. **Alignment sensitivity of location adjustment.** Per-pixel median/MAD normalization boosted
   aligned categories dramatically — Cable (`+23.1 pts`), Metal Nut (`+20.4 pts`), Transistor
   (`+14.6 pts`), Zipper (`+11.4 pts`), Capsule (`+10.0 pts`), Grid (`+4.6 pts`), Bottle (`+4.0 pts`)
   — yet dropped **Hazelnut** from **0.9482** to **0.6375** (`−31.1 pts`) because hazelnuts appear
   at arbitrary rotations across images.

### 5.3 Cross-category figures

![Per-category AUROC](figures/fig_auroc_per_category.png)
*Figure 9. Per-category image AUROC (raw and location-adjusted) alongside pixel AUROC.*

![Object versus texture](figures/fig_object_vs_texture.png)
*Figure 10. Mean AUROC for the 10 object categories versus the 5 texture categories.*

![Per-category metric bars](figures/fig_metrics_by_category.png)
*Figure 11. Sorted horizontal comparison across all three AUROC metrics with 15-category means.*

![Location-adjustment effect](figures/fig_adjust_delta.png)
*Figure 12. Change in image AUROC per category after location adjustment (aligned vs. unaligned objects).*

![Score distributions](figures/fig_score_distribution.png)
*Figure 13. Pooled healthy vs. defective test score distributions across all 15 categories.*

![Score distribution per category](figures/fig_score_by_category.png)
*Figure 14. Paired healthy vs. defective test anomaly score boxplots for every category.*

![Detection versus localization](figures/fig_detection_vs_localization.png)
*Figure 15. Image AUROC plotted against pixel AUROC, colored by object or texture group.*

![Cross-category qualitative examples](figures/fig_cross_category_examples.png)
*Figure 16. Representative defective samples across 9 object and texture categories.*

![Training curves](figures/fig_training_curves.png)
*Figure 17. Healthy-validation reconstruction loss across 150 epochs for all 15 categories.*

## 6 Latency and memory

The benchmark ran at batch size 1 on a **Tesla T4 GPU** (`10` warm-up passes + `50` CUDA-synchronized
timed passes per category, from prepared CPU tensor to CPU score and heatmap).

| Metric (15-category summary) | Value |
| :--- | ---: |
| Mean category median latency | **4.724 ms/image** |
| Fastest / slowest category median | `4.567 ms` (`metal_nut`) / `5.034 ms` (`bottle`) |
| Maximum p95 latency | **8.195 ms** (`tile`) |
| Peak host RAM (`tracemalloc`) | **0.818 MiB** |
| Peak PyTorch GPU memory allocated | **142.47 MiB** |

![Latency](figures/fig_latency.png)
*Figure 18. Batch-1 median and p95 latency per category on Tesla T4.*

![Peak memory](figures/fig_memory_per_category.png)
*Figure 19. Peak host and GPU memory allocation per category.*

## 7 Comparison against the companion CAE study

| Model | Pre-trained? | Bottle Img AUROC | 15-Cat Mean Img AUROC | 15-Cat Mean Pix AUROC | 15-Cat Mean Pix AP |
| :--- | :---: | ---: | ---: | ---: | ---: |
| CAE, raw RGB (Omar) | No | `0.665–0.691` | `0.6312` | `0.7458` | `0.1397` |
| CAE, dual scorer (Omar) | No | `0.9160` | `0.7316` | `0.7898` | `0.2001` |
| **ConvVAE, raw (this report)** | **No** | **0.9254** | **0.7416** | **0.8525** | **0.2634** |
| **ConvVAE, adjusted (this report)** | **No** | **0.9651** | **0.7862** | **0.8525** | **0.2634** |
| PatchCore (Houssam) | Yes (ImageNet) | _(pending)_ | _(pending)_ | _(pending)_ | _(pending)_ |

Using no external pre-training, the ConvVAE outperforms the companion CAE baseline across every
15-category ranking and localization mean: **+11.04 pts** raw image AUROC (**+5.46 pts** adjusted),
**+6.27 pts** pixel AUROC over dual CAE, and **+6.33 pts** pixel AP over dual CAE (and more than
2× pixel AP on Bottle: `0.3816` vs. `0.166`).

## 8 Limitations and conclusion

1. **Gaussian bottleneck smoothing.** The unimodal Gaussian objective acts as a mild low-pass filter,
   softening faint low-contrast contamination (8 of 11 missed Bottle defects).
2. **Texture KL collapse.** Tile (`KL = 3.39`) and Wood (`KL = 5.06`) collapsed partially under the
   global 128-dim bottleneck; free-bits KL regularization or spatial latent grids are natural next
   steps.
3. **Distribution shift on fixed thresholds.** Leather and Carpet exhibit upward normal test shifts
   that break validation-only percentile thresholds despite healthy ranking metrics.
4. **Alignment assumption.** Location-specific median/MAD adjustment substantially helps aligned
   objects (`Cable`, `Metal Nut`, `Transistor`, `Bottle`, `Grid`) but severely degrades unaligned
   categories (`Hazelnut`: `0.9482 → 0.6375`).
5. **Single seed & exploratory scope.** One training seed (`42`) was used per category at `224 × 224`
   resolution under the shared project protocol.

## 9 Implementation and reproduction

```
models/vae.py                   ConvVAE: encoder, reparameterize, decoder
losses/ssim_loss.py             differentiable SSIM, Sobel gradient loss, composite ELBO
dataset.py                      generic MVTec loader for any category
score.py                        anomaly map, percentile score, location-adjusted reference
train.py                        --categories all -> one checkpoint per category
export_predictions.py           all 15 categories -> predictions.csv (2,451 rows) + maps + run.json
benchmark.py                    batch-1 latency and peak memory per category
vae_mvtec_all15_pipeline.ipynb  self-contained 15-category notebook
```

To train, export, and benchmark all 15 categories from the repository root:

```bash
python -m models.vae.train --categories all --data_dir data/raw/mvtec-ad \
    --splits_dir splits --checkpoint_dir checkpoints --epochs 150 --device cuda
python -m models.vae.export_predictions --categories all \
    --data_dir data/raw/mvtec-ad --splits_dir splits \
    --checkpoint_dir checkpoints --run_id run-all15 --use_location_adjust
python -m models.vae.benchmark --categories all \
    --data_dir data/raw/mvtec-ad --checkpoint_dir checkpoints
```

## Appendix A — Category-level counts

| Category | Train | Val | Test | Total Scored |
| :--- | ---: | ---: | ---: | ---: |
| Bottle | 167 | 42 | 83 | 125 |
| Cable | 179 | 45 | 150 | 195 |
| Capsule | 175 | 44 | 132 | 176 |
| Carpet | 224 | 56 | 117 | 173 |
| Grid | 211 | 53 | 78 | 131 |
| Hazelnut | 313 | 78 | 110 | 188 |
| Leather | 196 | 49 | 124 | 173 |
| Metal Nut | 176 | 44 | 115 | 159 |
| Pill | 214 | 53 | 167 | 220 |
| Screw | 256 | 64 | 160 | 224 |
| Tile | 184 | 46 | 117 | 163 |
| Toothbrush | 48 | 12 | 42 | 54 |
| Transistor | 170 | 43 | 100 | 143 |
| Wood | 198 | 49 | 79 | 128 |
| Zipper | 192 | 48 | 151 | 199 |
| **Total** | **2,903** | **726** | **1,725** | **2,451** |

## Appendix B — Code walkthrough for independent reproduction

**Variational forward pass (`models/vae.py`).**

```python
class ConvVAE(nn.Module):
    def encode(self, x):
        h = self.flatten(self.encoder(x))
        return self.fc_mu(h), self.fc_logvar(h)

    def reparameterize(self, mu, logvar):
        if self.training:
            std = (0.5 * logvar).exp()
            eps = torch.randn_like(std)
            return mu + eps * std
        return mu

    def decode(self, z):
        h = self.unflatten(self.decoder_input(z))
        return self.decoder(h)

    def forward(self, x):
        mu, logvar = self.encode(x)
        z = self.reparameterize(mu, logvar)
        return self.decode(z), mu, logvar
```

**Optimization step and validation (`train.py`).**

```python
def train_one_epoch(model, loader, optimizer, kl_w, device):
    model.train()
    total_loss = 0.0
    for x in loader:
        x = x.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        recon, mu, logvar = model(x)
        assert recon.shape == x.shape
        rec = F.l1_loss(recon, x) + (1.0 - ssim_metric(recon, x)) + 0.5 * sobel_grad_diff(x, recon).mean()
        kl = 0.5 * (mu.square() + logvar.exp() - 1.0 - logvar).sum(dim=1).mean()
        loss = rec + kl_w * kl
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * x.size(0)
    return total_loss / len(loader.dataset)

def validate(model, val_tensors, device, batch_size=16):
    model.eval()
    total_val = 0.0
    with torch.inference_mode():
        for i in range(0, val_tensors.size(0), batch_size):
            vx = val_tensors[i:i + batch_size].to(device, non_blocking=True)
            vrecon, _, _ = model(vx)
            vloss = F.l1_loss(vrecon, vx) + (1.0 - ssim_metric(vrecon, vx))
            total_val += vloss.item() * vx.size(0)
    return total_val / val_tensors.size(0)
```

**Single-image deterministic inference (`score.py` and `export_predictions.py`).**

```python
model.eval()
with torch.inference_mode():
    recon, _, _ = model(image)
    heatmap = compute_anomaly_map(image, recon, sigma=2.0)
    raw_score = percentile_score(heatmap, 99.5)
    adj_score = ref.adjusted_score(heatmap)
```

To verify the exported predictions independently with the shared evaluator:

```bash
python -m data_tools.evaluate --run-dir outputs/vae/run-all15 \
    --output outputs/vae/vae-evaluation-replay.json
```

## References

[1] P. Bergmann, M. Fauser, D. Sattlegger, and C. Steger. MVTec AD, a comprehensive real-world dataset for unsupervised anomaly detection. CVPR, 2019.

[2] Z. Wang, A. C. Bovik, H. R. Sheikh, and E. P. Simoncelli. Image quality assessment: from error visibility to structural similarity. IEEE Transactions on Image Processing 13(4), 600–612, 2004.

[3] D. P. Kingma and M. Welling. Auto-encoding variational Bayes. ICLR, 2014.

[4] O. Jebbari and project collaborators. The Invisible Defect, CAE experiment snapshot, 2026.
