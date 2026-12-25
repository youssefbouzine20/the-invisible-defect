# Questions for the defense

Start with the short answer. Give the numbers if the examiner asks for evidence. The [report](../synthesis/synthesis.pdf) and [comparison tables](../../outputs/comparison/all15/) contain the full results.

## Data and evaluation

**1. What did you contribute, Youssef?**

I prepared and audited the common data splits, integrated the prediction exports and compared the models with one evaluation protocol. I checked image and pixel metrics, fixed thresholds and inference costs. Omar worked on the CAE, Rime on the VAE and Houssam on PatchCore.

**2. How can you learn to detect a defect you never saw in training?**

We model what normal products look like. A high reconstruction error or an unfamiliar feature patch can signal a defect. A harmless change in lighting can also raise the score, so we measure false alarms separately.

**3. Why use three splits?**

We learned normal appearance from 2,903 images and estimated thresholds on 726 other normal images. We evaluated on 1,725 official test images. We never fitted a threshold on test scores. We did see earlier test results while developing some scoring variants, which makes the final comparison exploratory.

**4. How did you choose the threshold?**

For one category and one configuration, sort the normal validation scores in ascending order. Use the value at the one-based rank `min(n, ceil(0.95 × (n + 1)))`. Bottle has 42 validation images, so the rank is 41. Only a strictly higher score triggers an alert. We used 75 cutoffs across 15 categories and five scores.

**5. Does that guarantee 5% false alarms?**

No. The validation exceedance rate depends on the same sample that set the threshold. Small validation sets and shifts in normal appearance can change the test rate. For example, the adjusted VAE flagged all 32 normal Leather test images. We have not established why.

**6. Why can AUROC be high when many defects go undetected?**

AUROC measures ranking across thresholds. Recall counts detections at one chosen threshold. On Screw, the adjusted CAE reached 95.22% image AUROC but detected only 16 of 119 defective images at its cutoff. Many defects can outrank normal test images while remaining below that cutoff.

**7. Why report 50.24% and 54.43% recall for PatchCore?**

Pooling test images gives 632 / 1,258 = 50.24%. Averaging the 15 category recalls gives 54.43%. A category with many defective images has more influence on the first calculation.

**8. Why include pixel average precision?**

Most pixels often belong to the background. Pixel AUROC compares rankings across positive and negative pixels. Average precision shows how much precision we retain as recall increases. On Grid, PatchCore achieved about 89.2% pixel AUROC and 5.0% pixel AP.

**9. How do you compare maps with different resolutions?**

We bilinearly resize continuous responses to the original mask dimensions, then evaluate against the original binary masks. We include normal images with all-negative masks. We pool pixels within each category and give categories equal weight. Upsampling cannot restore details lost at the input.

## Methods

**10. What changes between the CAE and VAE?**

A convolutional autoencoder encodes an image into a latent tensor and reconstructs it. The variational model learns a distribution over latent values and regularizes it during training. We decode its mean for repeatable inference.

**11. Why do five scores give only four map families?**

The CAE exports two maps. The two VAE scoring rules use the same exported localization map. PatchCore adds a fourth. The VAE raw score uses the 99.5th percentile. The adjusted score uses training statistics and averages the top 1%. Both operations changed, so we cannot isolate a normalization effect.

**12. What makes your PatchCore implementation different?**

We use a frozen ImageNet ResNet-18. Layers 2 and 3 give a 28 × 28 grid with 384 values per patch. We sample 10% of normal descriptors randomly in each category. Each query uses its nearest normal neighbor. We take the maximum of the resized distance map. The proposal mentioned Anomalib. We implemented the variant directly in PyTorch without the original greedy coreset selection or score reweighting.

**13. Is the comparison fair?**

The inputs, splits, evaluation and timing procedure are consistent. PatchCore uses external ImageNet pretraining, whereas the autoencoders train on normal category images. We compare complete configurations. We cannot attribute all performance differences to architecture.

**14. Did a smaller bottleneck cause more false alarms?**

Our hypothesis predicted more errors after compression. In this Bottle run, CAE-8 produced four false alarms and CAE-16 produced six. The latent grid stayed at 14 × 14. Reducing channels from 16 to 8 halved its values from 3,136 to 1,568. We would need repeated runs and other categories to generalize.

**15. Why does the CAE-16 in Bottle lab differ from CAE Reference?**

The width comparison uses a separate paired training run with its own weights and cutoffs. The main benchmark uses its original checkpoints. The two experiments answer different questions and keep their results separate.

## Interpretation and demonstration

**16. Can a model find the right location but miss the image?**

Yes. At least one maximum can fall inside the mask while the score remains below the cutoff. This happened on 264 defective PatchCore images. Conversely, all maxima fell outside the mask in 103 of its 632 detections. A peak hit alone also says little about the area covered.

**17. Did border responses cause the Grid errors?**

The data show an association. A PatchCore maximum touched the border on 54 of 57 defective grids. To investigate causality we would fix a border treatment beforehand, keep the original baseline and evaluate on fresh images including real edge defects.

**18. What did you learn about small defects?**

Among 17 images with less than 0.1% annotated area, PatchCore raised ten alerts and had six peak hits. Four images met both conditions. Fourteen examples came from Capsule and Pill, so size and category are difficult to disentangle.

**19. Is the browser demo as fast as the T4 benchmark?**

We did not benchmark the browser. The Tesla T4 study used batch size one and timed prepared input through returned scores and maps, including transfers. Loading and preprocessing fell outside the interval. Three passes over 1,725 test images gave 5,175 calls per configuration.

**20. What exactly did you verify online?**

Both ONNX models reproduced the saved decisions and four-decimal scores on the same 83 Bottle files in Edge. That verifies 166 implementation results. It gives no new estimate of accuracy on unfamiliar photos. The separate five-configuration validation replay had 38 decision changes among 3,630 comparisons, all tied at the saved cutoff.

**21. Can an external photo prove the detector works in a factory?**

An external photo has no verified label or mask. Framing, background and glare can all change its score. We would first collect representative normal and defective examples under real conditions, agree on the cost of errors, fix thresholds on separate calibration data and evaluate once on an independent sample.
