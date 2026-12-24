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
We scored 726 validation images and evaluated 1,725 official test images. Across categories,
mean image AUROC rose from **0.7416** for a raw percentile to **0.7862** for the adjusted
tail mean. Hazelnut fell from 0.9482 to 0.6375. The raw score achieved mean image AP of
**0.8791**. Both scores share the raw localization map. With masks resized to 224 × 224
by nearest neighbor, mean pixel AUROC was **0.8525** and mean pixel AP was **0.2634**.
Section 7 gives the team's native-resolution results.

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

We minimize a composite variational objective.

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

followed by a `15 × 15` Gaussian blur ($\sigma = 2.0$). Let $M$ denote the smoothed map.

**Raw image score.** $S(x) = \text{Percentile}_{99.5}(M_{raw})$ captures the upper tail of the
smoothed map so a small defect is not diluted by the healthy background.

**Location adjustment.** At each coordinate compute the median $m(p)$ and unscaled median
absolute deviation $d(p)$ of the smoothed maps from the normal fitting images.

$$A(p) = \frac{\max(M(p)-m(p),\,0)}{\max(1.4826\,d(p),\,0.01)}$$

The adjusted score averages the largest $\lceil 0.01HW\rceil$ values of $A$. The scores differ
in normalization and pooling. Both use $M$ for localization.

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

The shared rule flags a score strictly above the 41st sorted normal validation value.
`contamination/014.png` scored 0.46548, above the interpolated P95 but below that cutoff.
This accounts for the one extra detection at P95 on the same full-study export.

### 4.2 Failure analysis by defect type and size (Bottle)

At the team's 41st-of-42 validation threshold (`0.46558`), the detector flagged **52 of 63**
defective bottles (11 misses):

| Defect type | Total | Detected | Detection rate | Mean score |
| :--- | ---: | ---: | ---: | ---: |
| `broken_large` | 20 | 20 | **100.0%** | `0.6274` |
| `broken_small` | 22 | 20 | **90.9%** | `0.6142` |
| `contamination` | 21 | 12 | **57.1%** | `0.5278` |

The 11 misses comprised **nine contaminations and two small breaks**. Eight of the ten
lowest-scoring misses were contamination. The small breaks were 005 and 015.
Using the notebook's right-closed native mask-area bands, the detector found 2/3 defects
above 0.1% through 1% of the image and 50/60 above 1%.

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

### 5.2 Normal scores and category differences

The average absolute gap between the validation and test normal-score means was **0.0298**.
The gap alone cannot rule out overfitting or identify a shift's cause.

1. **Normal scores.** Leather rose from 0.2450 to 0.3328 and Carpet from 0.4680 to 0.6340.
   At the standalone interpolated validation P95 the raw score flagged 32/32 normal Leather
   images and 12/28 normal Carpet images. The team uses a separate rank rule.
2. **Latent codes.** Epoch 150 KL was 3.39 on Tile and 5.06 on Wood, compared with 22.9 to
   299.3 elsewhere. Establishing posterior collapse would require additional evidence of how
   the decoder uses the latent code.
3. **Scoring.** Image AUROC rose by 23.1 percentage points on Cable and fell by 31.1 on
   Hazelnut. Orientation may affect normalization. The experiment did not isolate its effect.

### 5.3 Cross-category figures

![Per-category AUROC](figures/fig_auroc_per_category.png)
*Figure 9. Per-category image AUROC (raw and location-adjusted) alongside pixel AUROC.*

![Object versus texture](figures/fig_object_vs_texture.png)
*Figure 10. Mean AUROC for the 10 object categories versus the 5 texture categories.*

![Per-category metric bars](figures/fig_metrics_by_category.png)
*Figure 11. Sorted horizontal comparison across all three AUROC metrics with 15-category means.*

![Location-adjustment effect](figures/fig_adjust_delta.png)
*Figure 12. Change in image AUROC after changing normalization and pooling together.*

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

The standalone Tesla T4 benchmark used one prepared image per category, 10 warm-ups and
50 synchronized batch-one calls. The shared [T4 benchmark](../../outputs/benchmarks/t4-002/)
used all test images over three passes. The pooled VAE Raw median there was 7.871 ms.

| Metric (15-category summary) | Value |
| :--- | ---: |
| Mean category median latency | **4.724 ms/image** |
| Fastest / slowest category median | `4.567 ms` (`metal_nut`) / `5.034 ms` (`bottle`) |
| Maximum p95 latency | **8.195 ms** (`tile`) |
| Peak Python allocation traced by `tracemalloc` | **0.818 MiB** |
| Peak PyTorch GPU memory allocated | **142.47 MiB** |

![Latency](figures/fig_latency.png)
*Figure 18. Batch-1 median and p95 latency per category on Tesla T4.*

![Peak memory](figures/fig_memory_per_category.png)
*Figure 19. Peak host and GPU memory allocation per category.*

## 7 Joint evaluation

The [team table](../../outputs/comparison/all15/macro.csv) weights each category equally.
The evaluator interpolates continuous heatmaps to native mask resolution before scoring
all test pixels. Sections 4 and 5 use masks resized to 224 × 224.

| Configuration | Image AUROC | Image AP | Pixel AUROC | Pixel AP |
| --- | ---: | ---: | ---: | ---: |
| CAE Reference | 0.6312 | 0.8194 | 0.7458 | 0.1397 |
| CAE Adjusted | 0.7316 | 0.8811 | 0.6733 | 0.1573 |
| VAE Raw | 0.7416 | 0.8791 | 0.8529 | 0.2645 |
| VAE Adjusted | 0.7862 | 0.8986 | 0.8529 | 0.2645 |
| Custom PatchCore | 0.8685 | 0.9353 | 0.9465 | 0.4332 |

CAE Adjusted uses the adjusted residual map. Omar's [dual scorer](../cae/COMBINED_SCORING.md)
uses a separate coarse map. Both VAE scores share one raw map.

## 8 Limitations and conclusion

At the shared cutoff the raw VAE missed nine contamination cases and two small breaks on
Bottle. The observed errors cannot identify their cause. We used one training seed per category.
Some scoring choices followed inspection of test results. Confirming the findings requires
new independent observations.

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

The archived notebook produced the original export. The [guide](README.md) describes a
separate CLI repeat with fresh destinations. The excerpts below illustrate the method.
For the team's reported comparison, read the [six tables](../../outputs/comparison/all15/).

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

To repeat the shared evaluation of the frozen exports in a fresh local directory, use
`python -m data_tools.verify_comparison`. The check reuses the original metric implementation.

## References

[1] P. Bergmann, M. Fauser, D. Sattlegger, and C. Steger. MVTec AD, a comprehensive real-world dataset for unsupervised anomaly detection. CVPR, 2019.

[2] Z. Wang, A. C. Bovik, H. R. Sheikh, and E. P. Simoncelli. Image quality assessment: from error visibility to structural similarity. IEEE Transactions on Image Processing 13(4), 600–612, 2004.

[3] D. P. Kingma and M. Welling. Auto-encoding variational Bayes. ICLR, 2014.

[4] O. Jebbari and project collaborators. The Invisible Defect, CAE experiment snapshot, 2026.
