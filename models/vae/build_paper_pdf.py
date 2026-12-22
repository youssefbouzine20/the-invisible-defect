"""Build a clean, LaTeX-style academic PDF matching cae-paper.pdf using Chrome headless."""

import os
import subprocess
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
FIG_DIR = os.path.join(HERE, "figures")
EQ_DIR = os.path.join(HERE, "_pdf_build", "cm_eq")
HTML_PATH = os.path.join(HERE, "_pdf_build", "report_vae.html")
OUT_PDF = os.path.join(HERE, "REPORT_VAE.pdf")

CHROME = r"C:\Program Files\Google\Chrome\Application\chrome.exe"
EDGE = r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"

plt.rcParams.update({
    "mathtext.fontset": "cm",
    "font.family": "serif",
    "text.usetex": False,
})


def render_eq(name, latex, fontsize=12.5, dpi=300, max_w_pt=420):
    os.makedirs(EQ_DIR, exist_ok=True)
    out = os.path.join(EQ_DIR, f"{name}.png")
    fig = plt.figure(figsize=(0.01, 0.01))
    fig.text(0.5, 0.5, f"${latex}$", fontsize=fontsize, ha="center", va="center", color="#111111")
    fig.savefig(out, dpi=dpi, transparent=True, bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)
    w_px, h_px = Image.open(out).size
    scale = 72.0 / dpi
    w_pt, h_pt = w_px * scale, h_px * scale
    if w_pt > max_w_pt:
        k = max_w_pt / w_pt
        w_pt, h_pt = w_pt * k, h_pt * k
    uri = "file:///" + out.replace("\\", "/")
    return f'<img class="eq" src="{uri}" style="width:{w_pt:.1f}pt;height:{h_pt:.1f}pt;" alt="{name}">'


def fig_uri(fname):
    p = os.path.join(FIG_DIR, fname)
    assert os.path.exists(p), f"Missing figure: {p}"
    return "file:///" + p.replace("\\", "/")


def build_html():
    eq_elbo = render_eq(
        "elbo",
        r"\mathcal{L}(\theta,\phi;x) = \mathcal{L}_{1}(x,\hat{x}) + (1 - \mathrm{SSIM}(x,\hat{x})) + 0.5\,\mathcal{L}_{\mathrm{Sobel}}(x,\hat{x}) + \beta(t)\,D_{\mathrm{KL}}(q_\phi(z|x)\,\|\,p(z))",
        fontsize=11.0,
        max_w_pt=445,
    )
    eq_kl = render_eq(
        "kl",
        r"D_{\mathrm{KL}} = \frac{1}{2B}\sum_{i=1}^{B}\sum_{j=1}^{128}(\mu_{ij}^{2} + e^{\log\sigma_{ij}^{2}} - 1 - \log\sigma_{ij}^{2}), \qquad \beta(t) = \min\!\left(0.0003,\; 0.0003\cdot\frac{t}{25}\right)",
        fontsize=10.8,
        max_w_pt=445,
    )
    eq_map = render_eq(
        "map",
        r"M_{\mathrm{raw}}(x,\hat{x}) = 0.4\,|x-\hat{x}|_{\mathrm{ch}} + 0.4\,(1-\mathrm{SSIM}_{\mathrm{map}}(x,\hat{x}))_{\mathrm{ch}} + 0.2\,|\nabla_{\mathrm{Sobel}}(x)-\nabla_{\mathrm{Sobel}}(\hat{x})|",
        fontsize=10.5,
        max_w_pt=445,
    )
    eq_score = render_eq(
        "score",
        r"S(x) = \mathrm{Percentile}_{99.5}(G_{\sigma=2.0} * M_{\mathrm{raw}}(x,\hat{x})), \qquad A(p) = \frac{\max(M(p) - m(p),\, 0)}{\max(1.4826\,d(p),\, 0.01)}",
        fontsize=10.8,
        max_w_pt=445,
    )

    css = """
    @page {
        size: A4;
        margin: 22mm 23mm 22mm 23mm;
        @bottom-center {
            content: counter(page);
            font-family: "Times New Roman", "Liberation Serif", Georgia, serif;
            font-size: 9.5pt;
            color: #111;
        }
    }
    * { box-sizing: border-box; }
    body {
        font-family: "Times New Roman", "Liberation Serif", Georgia, serif;
        font-size: 10pt;
        line-height: 1.38;
        color: #111111;
        margin: 0;
        padding: 0;
        text-rendering: optimizeLegibility;
    }
    .kicker {
        font-size: 8.5pt;
        letter-spacing: 0.11em;
        text-transform: uppercase;
        color: #333;
        margin: 0 0 10pt 0;
    }
    .kicker span.sep {
        margin: 0 7pt;
        color: #666;
    }
    h1.title {
        font-size: 17.5pt;
        line-height: 1.22;
        font-weight: bold;
        margin: 0 0 7pt 0;
        color: #000;
    }
    .subtitle {
        font-size: 10.5pt;
        color: #222;
        margin: 0 0 10pt 0;
    }
    .author-line {
        font-size: 10pt;
        margin: 0 0 18pt 0;
        color: #111;
    }
    .author-line strong { font-weight: bold; }
    .author-line span.meta { margin-left: 10pt; color: #333; }
    .abstract-heading {
        font-size: 10pt;
        font-weight: bold;
        margin: 0 0 6pt 0;
    }
    .abstract-body {
        font-size: 9.6pt;
        line-height: 1.38;
        text-align: justify;
        margin: 0 0 18pt 0;
    }
    h2 {
        font-size: 12.2pt;
        font-weight: bold;
        margin: 18pt 0 7pt 0;
        color: #000;
        break-after: avoid;
        page-break-after: avoid;
    }
    h2 span.secnum { margin-right: 7pt; }
    h3 {
        font-size: 10.2pt;
        font-weight: bold;
        margin: 12pt 0 4pt 0;
        color: #000;
        break-after: avoid;
        page-break-after: avoid;
    }
    p {
        margin: 0 0 7pt 0;
        text-align: justify;
        hyphens: auto;
    }
    .eq-wrap {
        text-align: center;
        margin: 9pt 0;
        break-inside: avoid;
    }
    .eq { display: inline-block; max-width: 100%; height: auto; }
    table.booktabs {
        width: 100%;
        border-collapse: collapse;
        margin: 10pt 0 11pt 0;
        font-size: 8.8pt;
        break-inside: avoid;
        page-break-inside: avoid;
    }
    table.booktabs.compact { font-size: 8.2pt; }
    table.booktabs thead tr {
        border-top: 1.1pt solid #000;
        border-bottom: 0.6pt solid #000;
    }
    table.booktabs th {
        font-weight: normal;
        padding: 4pt 5pt;
        text-align: left;
        vertical-align: bottom;
    }
    table.booktabs th.num, table.booktabs td.num {
        text-align: right;
        font-variant-numeric: tabular-nums;
    }
    table.booktabs th.ctr, table.booktabs td.ctr {
        text-align: center;
    }
    table.booktabs td {
        padding: 2.6pt 5pt;
        vertical-align: top;
    }
    table.booktabs tbody tr:last-child {
        border-bottom: 1.1pt solid #000;
    }
    table.booktabs tbody tr.summary-row {
        border-top: 0.6pt solid #000;
        font-weight: bold;
    }
    .fig {
        margin: 10pt 0 13pt 0;
        text-align: center;
        break-inside: avoid;
        page-break-inside: avoid;
    }
    .fig img {
        max-width: 100%;
        height: auto;
        display: block;
        margin: 0 auto;
    }
    .fig img.tall { max-height: 112mm; width: auto; }
    .fig img.plate-img { max-height: 92mm; width: auto; max-width: 100%; }
    .fig img.plate-tall { max-height: 185mm; width: auto; max-width: 100%; }
    .tbl-caption {
        font-size: 8.7pt;
        line-height: 1.3;
        color: #111;
        text-align: center;
        margin: 10pt auto 3pt auto;
        break-after: avoid;
        page-break-after: avoid;
    }
    .tbl-caption strong { font-weight: bold; }
    .caption {
        font-size: 8.7pt;
        line-height: 1.32;
        color: #111;
        text-align: center;
        margin: 5pt auto 0 auto;
        max-width: 94%;
    }
    .caption strong { font-weight: bold; }
    pre.code {
        font-family: "Consolas", "DejaVu Sans Mono", "Courier New", monospace;
        font-size: 7.7pt;
        line-height: 1.34;
        background: #fafafa;
        border-top: 0.5pt solid #ccc;
        border-bottom: 0.5pt solid #ccc;
        padding: 6pt 8pt;
        margin: 6pt 0 10pt 0;
        white-space: pre-wrap;
        break-inside: avoid;
    }
    code.inline {
        font-family: "Consolas", "DejaVu Sans Mono", "Courier New", monospace;
        font-size: 8.4pt;
    }
    ol.refs {
        font-size: 8.9pt;
        line-height: 1.36;
        padding-left: 18pt;
        margin: 5pt 0 0 0;
    }
    ol.refs li { margin-bottom: 3.5pt; text-align: justify; }
    .page-break { page-break-before: always; break-before: page; }
    .plate-title {
        font-size: 10pt;
        font-weight: bold;
        margin: 10pt 0 4pt 0;
        color: #000;
    }
    """

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>ConvVAE Experimental Research Report — MVTec AD</title>
<style>{css}</style>
</head>
<body>

<div class="kicker">The Invisible Defect<span class="sep">/</span>Experimental Research Report</div>
<h1 class="title">Detecting and localizing industrial defects<br>with a convolutional variational autoencoder</h1>
<div class="subtitle">Reconstruction, structural scoring, and 15-category evaluation on MVTec AD</div>
<div class="author-line"><strong>Rime Khazraoui</strong><span class="meta">BDIA 2, ENSA T&eacute;touan &middot; Deep Learning (Dr. A. Belcaid) &middot; December 2026</span></div>

<div class="abstract-heading">Abstract</div>
<p class="abstract-body">
An autoencoder can reconstruct a defect and still assign a healthy product a large residual error. We evaluated a convolutional variational autoencoder (ConvVAE) trained from scratch on normal images for each of the 15 MVTec AD categories, using a composite structural objective combining L1, differentiable SSIM, Sobel surface gradients, and linearly annealed KL divergence. Across all 15 categories (2,451 validation and test images), the ConvVAE achieved a mean raw image AUROC of 0.7416 (0.7862 with location-specific median/MAD normalization), a mean image average precision (AP) of 0.8791, a mean pixel AUROC of 0.8525, and a mean pixel AP of 0.2634. On the reference Bottle split, it reached 0.9254 raw image AUROC (0.9651 adjusted), 0.8654 pixel AUROC, and 0.3816 pixel AP. Across categories, the mean absolute shift between healthy validation and unseen healthy test scores was 0.0298, indicating no systematic overfitting. Diagnostic analyses identify two texture-specific failure modes: upward nominal shift on Leather and Carpet, and partial KL collapse on Tile and Wood. Batch-1 GPU profiling on a Tesla T4 measured a mean category median latency of 4.724&nbsp;ms and peak GPU memory allocation of 142.47&nbsp;MiB.
</p>

<h2><span class="secnum">1</span>Research question</h2>
<p>For an industrial inspector, deciding whether a part is defective and localizing damaged material are distinct tasks. A reconstructive detector answers both from the same residual map, so the two answers can disagree. Specular reflections on glass can trigger large errors on healthy bottles, while low-contrast surface contamination can produce modest residuals even when localized properly.</p>
<p>We investigated three questions. First, can a compact variational bottleneck trained from scratch on healthy images separate normal and defective products using pure reconstruction error? Second, does a location-specific healthy reference computed on identical reconstructions improve image ranking, and where does it fail? Third, how do aligned object categories differ from high-frequency texture categories under one frozen architecture, objective, and scoring rule?</p>
<p>This study is one component of the team comparison on the shared MVTec AD protocol: Omar developed the convolutional autoencoder (CAE), Rime the variational autoencoder (ConvVAE), and Houssam the PatchCore method, with Youssef maintaining the shared data splits and evaluator.</p>

<h2><span class="secnum">2</span>From healthy images to a variational reconstruction model</h2>
<p>MVTec AD supplies normal training images and official test images with image labels and native-resolution binary defect masks&nbsp;[1]. For each category, healthy training IDs were sorted, shuffled with seed&nbsp;42, and the first 20% (rounded) reserved for validation. Across the 15 categories this yields 2,903 fitting images, 726 validation images, and 1,725 official test images (2,451 scored rows). Bottle contributes 167 fitting, 42 validation, 20 healthy test, and 63 defective test images.</p>
<p>Images are converted to RGB, resized bilinearly to 224&times;224, scaled to [0,1], and processed per category by an independent model. Training applies light micro-affine jitter (<code class="inline">degrees=2</code>, <code class="inline">translate=(0.02, 0.02)</code>) and mild photometric jitter (<code class="inline">brightness=0.04</code>, <code class="inline">contrast=0.03</code>). Validation and test images remain deterministic.</p>

<div class="tbl-caption"><strong>Table 1.</strong> ConvVAE architecture for 224&times;224 RGB inputs (compression ratio 1,176:1).</div>
<table class="booktabs">
<thead>
<tr><th>Stage</th><th>Operation</th><th class="num">Output shape</th></tr>
</thead>
<tbody>
<tr><td>Input</td><td>Full-frame RGB image</td><td class="num">3 &times; 224 &times; 224</td></tr>
<tr><td>Encoder</td><td>Five stride-2 <code class="inline">Conv2d(4&times;4)</code>, BatchNorm, LeakyReLU(0.2)</td><td class="num">32@112, 64@56, 128@28, 256@14, 512@7</td></tr>
<tr><td>Latent heads</td><td>Flatten (25,088) &rarr; two linear heads (<code class="inline">fc_mu</code>, <code class="inline">fc_logvar</code>)</td><td class="num">2 &times; 128</td></tr>
<tr><td>Latent code</td><td>Reparameterization in training; deterministic &mu; in evaluation</td><td class="num">128</td></tr>
<tr><td>Decoder</td><td>Linear (25,088) &rarr; four stride-2 <code class="inline">ConvTranspose2d</code>, BN, LeakyReLU</td><td class="num">256@14, 128@28, 64@56, 32@112</td></tr>
<tr><td>Output</td><td>Final <code class="inline">ConvTranspose2d</code>, Sigmoid</td><td class="num">3 &times; 224 &times; 224</td></tr>
</tbody>
</table>

<p>The 128-dimensional bottleneck compresses 150,528 input scalars by a factor of 1,176:1. Rather than mean squared error, each model minimizes a composite variational objective:</p>
<div class="eq-wrap">{eq_elbo}</div>
<p>The first three terms supervise reconstruction quality: L1 penalizes absolute deviation, differentiable SSIM&nbsp;[2] over 11&times;11 Gaussian windows (&sigma;&nbsp;=&nbsp;1.5) reduces glare sensitivity, and the Sobel term preserves crisp edge gradients on luminance projections. The analytical diagonal Gaussian KL divergence is annealed linearly over the first 25 epochs:</p>
<div class="eq-wrap">{eq_kl}</div>
<p>Training runs for 150 epochs per category with AdamW (<code class="inline">lr=3e-4</code>, <code class="inline">weight_decay=1e-5</code>), cosine learning-rate decay to <code class="inline">1e-6</code>, batch size&nbsp;16, and seed&nbsp;42. Only the checkpoint achieving the lowest healthy-validation reconstruction loss (<code class="inline">L1 + (1 - SSIM)</code>) is retained. Total training time across all 15 categories on a Tesla T4 GPU was 46.6&nbsp;minutes.</p>

<h2><span class="secnum">3</span>Scoring a reconstruction</h2>
<p>At inference, the model runs in evaluation mode (<code class="inline">model.eval()</code> and <code class="inline">torch.inference_mode()</code>) and decodes the posterior mean &mu; deterministically. Each 224&times;224 anomaly map combines three cues before 15&times;15 Gaussian smoothing (&sigma;&nbsp;=&nbsp;2.0):</p>
<div class="eq-wrap">{eq_map}</div>
<p><strong>Raw image score and location adjustment.</strong> To prevent localized defects from being diluted by healthy background pixels, the raw image score takes the 99.5th percentile of the smoothed map. On identical reconstructions, we also evaluate a location-adjusted score fitted exclusively on the category&rsquo;s healthy fitting images using the per-pixel median <em>m</em>(<em>p</em>) and scaled median absolute deviation <em>d</em>(<em>p</em>):</p>
<div class="eq-wrap">{eq_score}</div>
<p>The adjusted image score averages the largest &lceil;0.01&nbsp;<em>HW</em>&rceil; pixels of <em>A</em>. Because every coordinate is normalized against healthy images at the same pixel position, object alignment directly governs whether adjustment helps or degrades ranking.</p>

<h2><span class="secnum">4</span>Bottle: detailed analysis and operating point</h2>
<p>Bottle serves as the reference operating-point category. On the official 83-image test split (20 healthy, 63 defective), the ConvVAE achieved 0.9254 raw image AUROC, 0.9651 location-adjusted image AUROC, 0.9775 image AP, 0.8654 pixel AUROC, and 0.3816 pixel AP. Healthy validation scores (mean 0.4015, max 0.4838) closely match unseen healthy test scores (mean 0.4226, max 0.5252), while defective bottles shift clearly upward (mean 0.5896).</p>

<div class="tbl-caption"><strong>Table 2.</strong> Bottle test metrics across validation-calibrated operating points (n&nbsp;=&nbsp;83).</div>
<table class="booktabs">
<thead>
<tr><th>Threshold rule (validation-only)</th><th class="num">Threshold</th><th class="num">Accuracy</th><th class="num">Recall</th><th class="num">False alarms</th></tr>
</thead>
<tbody>
<tr><td>95th percentile of validation normals</td><td class="num">0.46303</td><td class="num">83.13%</td><td class="num">84.13% (53/63)</td><td class="num">4/20</td></tr>
<tr><td>41st of 42 sorted validation normals</td><td class="num">0.46558</td><td class="num">81.93%</td><td class="num">82.54% (52/63)</td><td class="num">4/20</td></tr>
<tr><td>99th percentile of validation normals</td><td class="num">0.47630</td><td class="num">84.34%</td><td class="num">82.54% (52/63)</td><td class="num">2/20</td></tr>
</tbody>
</table>

<p>At the team&rsquo;s 41st-of-42 threshold (0.46558), the detector flagged 52 of 63 defective bottles. Detection reached 100.0% on <code class="inline">broken_large</code> (20/20, mean score 0.6274), 90.9% on <code class="inline">broken_small</code> (20/22, mean 0.6142), and 57.1% on <code class="inline">contamination</code> (12/21, mean 0.5278). Eight of the ten weakest missed defects were low-contrast <code class="inline">contamination</code> samples (lowest: <code class="inline">contamination/009.png</code> at 0.4011 and <code class="inline">019.png</code> at 0.4140), reflecting the smoothing limit of a Gaussian bottleneck on faint surface soiling.</p>

<div class="fig">
  <img src="{fig_uri('exhibit_bottle_broken_small.png')}" alt="Bottle broken small">
  <div class="caption"><strong>Figure 1.</strong> Bottle, <code class="inline">broken_small</code>. Input image, ground-truth mask, deterministic ConvVAE reconstruction from &mu;, and composite anomaly map highlighting the rim break.</div>
</div>

<div class="fig">
  <img src="{fig_uri('fig_roc_pr_bottle.png')}" alt="Bottle image ROC and PR">
  <div class="caption"><strong>Figure 2.</strong> Bottle image-level ROC and precision&ndash;recall curves computed from the exported test scores (AP&nbsp;=&nbsp;0.978).</div>
</div>

<h2><span class="secnum">5</span>Transfer across all 15 categories</h2>
<p>Applying the identical architecture, loss, and scoring rule to every category produced 2,451 exported validation and test predictions. Table&nbsp;3 reports the complete per-category evaluation metrics alongside best healthy-validation loss.</p>

<div class="tbl-caption"><strong>Table 3.</strong> Per-category evaluation results across all 15 MVTec AD categories (2,451 scored images).</div>
<table class="booktabs compact">
<thead>
<tr>
  <th>Category</th><th class="num">Train</th><th class="num">Val</th><th class="num">Test</th>
  <th class="num">Best val</th><th class="num">Img AUROC</th><th class="num">Adj. AUROC</th>
  <th class="num">Img AP</th><th class="num">Pix AUROC</th><th class="num">Pix AP</th>
</tr>
</thead>
<tbody>
<tr><td>Bottle</td><td class="num">167</td><td class="num">42</td><td class="num">83</td><td class="num">.1253</td><td class="num">.9254</td><td class="num">.9651</td><td class="num">.9775</td><td class="num">.8654</td><td class="num">.3816</td></tr>
<tr><td>Cable</td><td class="num">179</td><td class="num">45</td><td class="num">150</td><td class="num">.4139</td><td class="num">.5525</td><td class="num">.7835</td><td class="num">.6956</td><td class="num">.8655</td><td class="num">.1137</td></tr>
<tr><td>Capsule</td><td class="num">175</td><td class="num">44</td><td class="num">132</td><td class="num">.0616</td><td class="num">.5477</td><td class="num">.6478</td><td class="num">.8537</td><td class="num">.9412</td><td class="num">.1884</td></tr>
<tr><td>Carpet</td><td class="num">224</td><td class="num">56</td><td class="num">117</td><td class="num">.3564</td><td class="num">.5654</td><td class="num">.5851</td><td class="num">.7505</td><td class="num">.8127</td><td class="num">.0426</td></tr>
<tr><td>Grid</td><td class="num">211</td><td class="num">53</td><td class="num">78</td><td class="num">.3247</td><td class="num">.9323</td><td class="num">.9783</td><td class="num">.9708</td><td class="num">.8712</td><td class="num">.1099</td></tr>
<tr><td>Hazelnut</td><td class="num">313</td><td class="num">78</td><td class="num">110</td><td class="num">.1170</td><td class="num">.9482</td><td class="num">.6375</td><td class="num">.9721</td><td class="num">.9784</td><td class="num">.6684</td></tr>
<tr><td>Leather</td><td class="num">196</td><td class="num">49</td><td class="num">124</td><td class="num">.3088</td><td class="num">.7259</td><td class="num">.7242</td><td class="num">.9043</td><td class="num">.8745</td><td class="num">.3691</td></tr>
<tr><td>Metal Nut</td><td class="num">176</td><td class="num">44</td><td class="num">115</td><td class="num">.2401</td><td class="num">.5323</td><td class="num">.7361</td><td class="num">.8516</td><td class="num">.8693</td><td class="num">.4553</td></tr>
<tr><td>Pill</td><td class="num">214</td><td class="num">53</td><td class="num">167</td><td class="num">.0688</td><td class="num">.6798</td><td class="num">.6571</td><td class="num">.9303</td><td class="num">.9299</td><td class="num">.3151</td></tr>
<tr><td>Screw</td><td class="num">256</td><td class="num">64</td><td class="num">160</td><td class="num">.0891</td><td class="num">.6874</td><td class="num">.7129</td><td class="num">.8625</td><td class="num">.9697</td><td class="num">.0875</td></tr>
<tr><td>Tile</td><td class="num">184</td><td class="num">46</td><td class="num">117</td><td class="num">.8936</td><td class="num">.7219</td><td class="num">.7698</td><td class="num">.8872</td><td class="num">.3741</td><td class="num">.1055</td></tr>
<tr><td>Toothbrush</td><td class="num">48</td><td class="num">12</td><td class="num">42</td><td class="num">.1661</td><td class="num">.9194</td><td class="num">.9472</td><td class="num">.9699</td><td class="num">.9679</td><td class="num">.3703</td></tr>
<tr><td>Transistor</td><td class="num">170</td><td class="num">43</td><td class="num">100</td><td class="num">.1324</td><td class="num">.7237</td><td class="num">.8692</td><td class="num">.6729</td><td class="num">.8844</td><td class="num">.3256</td></tr>
<tr><td>Wood</td><td class="num">198</td><td class="num">49</td><td class="num">79</td><td class="num">.4389</td><td class="num">.9509</td><td class="num">.9553</td><td class="num">.9852</td><td class="num">.7169</td><td class="num">.1938</td></tr>
<tr><td>Zipper</td><td class="num">192</td><td class="num">48</td><td class="num">151</td><td class="num">.3677</td><td class="num">.7111</td><td class="num">.8246</td><td class="num">.9031</td><td class="num">.8671</td><td class="num">.2248</td></tr>
<tr class="summary-row"><td>Mean (15)</td><td class="num">2,903</td><td class="num">726</td><td class="num">1,725</td><td class="num">.2736</td><td class="num">.7416</td><td class="num">.7862</td><td class="num">.8791</td><td class="num">.8525</td><td class="num">.2634</td></tr>
</tbody>
</table>

<div class="tbl-caption"><strong>Table 4.</strong> Unweighted mean metrics for object versus texture categories.</div>
<table class="booktabs">
<thead>
<tr><th>Category group</th><th class="num">Img AUROC (raw)</th><th class="num">Img AUROC (adj)</th><th class="num">Img AP</th><th class="num">Pix AUROC</th><th class="num">Pix AP</th></tr>
</thead>
<tbody>
<tr><td>10 objects</td><td class="num">.7228</td><td class="num">.7781</td><td class="num">.8689</td><td class="num">.9139</td><td class="num">.3130</td></tr>
<tr><td>5 textures</td><td class="num">.7793</td><td class="num">.8025</td><td class="num">.8996</td><td class="num">.7299</td><td class="num">.1642</td></tr>
</tbody>
</table>

<p><strong>Generalization and diagnostic findings.</strong> Across all 15 categories, the mean absolute shift between healthy validation and unseen healthy test scores is 0.0298, showing no systematic overfitting. Three distinct category-level behaviors explain the remaining errors:</p>
<p><em>Nominal shift on textures (Leather and Carpet).</em> On Leather, validation normal mean (0.2450, max 0.2967) shifts upward on test normals (0.3328, max 0.3687), producing 32/32 false alarms at the validation 95th-percentile threshold despite strong ranking (0.7259 image AUROC, 0.8745 pixel AUROC, 0.3691 pixel AP). Carpet shows a smaller upward shift (0.4680 to 0.6340, 12/28 false alarms). This points to a threshold calibration shift rather than memorization.</p>
<p><em>Partial KL collapse (Tile and Wood).</em> Thirteen categories maintained active latent codes at epoch&nbsp;150 (KL 22.9 to 299.3). By contrast, Tile dropped to KL&nbsp;=&nbsp;3.39 (validation plateau 0.8936 at epoch&nbsp;71, pixel AUROC 0.3741) and Wood to KL&nbsp;=&nbsp;5.06 (validation plateau 0.4389 at epoch&nbsp;124, pixel AUROC 0.7169). Irregular high-frequency textures limit the expressiveness of a single 128-dimensional global vector without free-bits or spatial latent codes.</p>
<p><em>Alignment sensitivity of location adjustment.</em> Per-pixel median/MAD normalization produced large gains on aligned objects and regular grids&mdash;Cable (+23.1 pts), Metal Nut (+20.4 pts), Transistor (+14.6 pts), Zipper (+11.4 pts), Capsule (+10.0 pts), Grid (+4.6 pts), and Bottle (+4.0 pts)&mdash;but dropped Hazelnut from 0.9482 to 0.6375 (&minus;31.1 pts) because hazelnuts appear at arbitrary rotations.</p>

<div class="fig">
  <img src="{fig_uri('fig_auroc_per_category.png')}" alt="Per-category AUROC">
  <div class="caption"><strong>Figure 3.</strong> Per-category raw and location-adjusted image AUROC alongside pixel AUROC across all 15 categories.</div>
</div>

<h2><span class="secnum">6</span>Latency, memory, and comparison with CAE</h2>
<p>Batch-1 inference latency was measured on a Tesla T4 GPU using 10 warm-up passes followed by 50 CUDA-synchronized iterations per category, timing from prepared CPU tensor input to CPU anomaly score and map. Mean category median latency was 4.724&nbsp;ms (fastest: Metal Nut at 4.567&nbsp;ms; slowest: Bottle at 5.034&nbsp;ms), maximum p95 latency was 8.195&nbsp;ms (Tile), peak host RAM traced by <code class="inline">tracemalloc</code> was 0.818&nbsp;MiB, and peak PyTorch GPU memory allocated was 142.47&nbsp;MiB.</p>

<div class="tbl-caption"><strong>Table 5.</strong> Comparison against the companion CAE study on the shared MVTec AD protocol.</div>
<table class="booktabs">
<thead>
<tr><th>Model</th><th class="ctr">Pre-trained</th><th class="num">Bottle Img AUROC</th><th class="num">15-cat Img AUROC</th><th class="num">15-cat Pix AUROC</th><th class="num">15-cat Pix AP</th></tr>
</thead>
<tbody>
<tr><td>CAE, raw RGB (Omar)</td><td class="ctr">No</td><td class="num">.665&ndash;.691</td><td class="num">.6312</td><td class="num">.7458</td><td class="num">.1397</td></tr>
<tr><td>CAE, dual scorer (Omar)</td><td class="ctr">No</td><td class="num">.9160</td><td class="num">.7316</td><td class="num">.7898</td><td class="num">.2001</td></tr>
<tr><td>ConvVAE, raw (this report)</td><td class="ctr">No</td><td class="num">.9254</td><td class="num">.7416</td><td class="num">.8525</td><td class="num">.2634</td></tr>
<tr class="summary-row"><td>ConvVAE, adjusted (this report)</td><td class="ctr">No</td><td class="num">.9651</td><td class="num">.7862</td><td class="num">.8525</td><td class="num">.2634</td></tr>
</tbody>
</table>

<p>Without any external pre-training, ConvVAE exceeds the companion CAE baseline across every 15-category ranking and localization mean: +11.04&nbsp;pts raw image AUROC (+5.46&nbsp;pts adjusted), +6.27&nbsp;pts pixel AUROC over dual CAE, and +6.33&nbsp;pts pixel AP over dual CAE (more than double Bottle pixel AP: 0.3816 vs. 0.166). Its heavier transposed-convolution decoder runs at 4.72&nbsp;ms median versus 1.65&nbsp;ms for the smaller dual CAE.</p>

<h2><span class="secnum">7</span>Limitations and conclusion</h2>
<p>Three structural limits define the operating boundary of ConvVAE on MVTec AD: (1)&nbsp;the unimodal Gaussian bottleneck mildly smooths low-contrast surface contamination, accounting for 8 of 11 missed Bottle defects; (2)&nbsp;Tile (KL&nbsp;=&nbsp;3.39) and Wood (KL&nbsp;=&nbsp;5.06) exhibit partial KL collapse under the global 128-dimensional code, motivating free-bits regularization or spatial latent grids; and (3)&nbsp;fixed-coordinate normalization assumes spatial alignment, causing Hazelnut to drop sharply under arbitrary rotation. Results use one training seed (42) at 224&times;224 resolution on the shared team splits.</p>

<div class="page-break"></div>

<h2><span class="secnum">A</span>Code walkthrough and reproduction</h2>
<p>All code resides in <code class="inline">models/vae/</code> and executes from the repository root against the shared <code class="inline">splits/</code> manifests and <code class="inline">data/raw/mvtec-ad/</code> images.</p>

<h3>A.1 Core variational module (<code class="inline">models/vae.py</code>)</h3>
<pre class="code">class ConvVAE(nn.Module):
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
        return self.decode(z), mu, logvar</pre>

<h3>A.2 Training step and validation (<code class="inline">train.py</code>)</h3>
<pre class="code">def train_one_epoch(model, loader, optimizer, kl_w, device):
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
    return total_val / val_tensors.size(0)</pre>

<h3>A.3 Deterministic single-image scoring and CLI commands</h3>
<pre class="code">model.eval()
with torch.inference_mode():
    recon, _, _ = model(image)
    heatmap = compute_anomaly_map(image, recon, sigma=2.0)
    raw_score = percentile_score(heatmap, 99.5)
    adj_score = ref.adjusted_score(heatmap)</pre>
<pre class="code">python -m models.vae.train --categories all --data_dir data/raw/mvtec-ad --splits_dir splits --epochs 150 --device cuda
python -m models.vae.export_predictions --categories all --data_dir data/raw/mvtec-ad --splits_dir splits --run_id run-all15 --use_location_adjust
python -m models.vae.benchmark --categories all --data_dir data/raw/mvtec-ad --checkpoint_dir checkpoints
python -m data_tools.evaluate --run-dir outputs/vae/run-all15 --output outputs/vae/vae-evaluation-replay.json</pre>

<h3>References</h3>
<ol class="refs">
  <li>P. Bergmann, M. Fauser, D. Sattlegger, and C. Steger. <em>MVTec AD&mdash;A Comprehensive Real-World Dataset for Unsupervised Anomaly Detection.</em> CVPR, 2019.</li>
  <li>Z. Wang, A. C. Bovik, H. R. Sheikh, and E. P. Simoncelli. <em>Image Quality Assessment: From Error Visibility to Structural Similarity.</em> IEEE Transactions on Image Processing, 13(4):600&ndash;612, 2004.</li>
  <li>D. P. Kingma and M. Welling. <em>Auto-Encoding Variational Bayes.</em> ICLR, 2014.</li>
  <li>O. Jebbari and project collaborators. <em>The Invisible Defect: CAE Experimental Research Report.</em> ENSA T&eacute;touan, 2026.</li>
</ol>

<div class="page-break"></div>
<h2><span class="secnum">B</span>Notebook figures</h2>
<p>The following plates reproduce the remaining figures generated directly by the executed 15-category ConvVAE notebook.</p>

<div class="plate-title">Bottle qualitative exhibits</div>
<div class="fig">
  <img class="plate-img" src="{fig_uri('exhibit_bottle_good.png')}" alt="Bottle good">
  <div class="caption"><strong>Figure 4.</strong> Bottle, <code class="inline">good</code>. Unseen healthy test image reconstructed with low residual error.</div>
</div>
<div class="fig">
  <img class="plate-img" src="{fig_uri('exhibit_bottle_contamination.png')}" alt="Bottle contamination">
  <div class="caption"><strong>Figure 5.</strong> Bottle, <code class="inline">contamination</code>. Low-contrast surface soiling produces a weaker residual than structural breaks.</div>
</div>

<div class="page-break"></div>
<div class="plate-title">Bottle reconstruction and curves</div>
<div class="fig">
  <img class="plate-img" src="{fig_uri('fig_pixel_roc_pr_bottle.png')}" alt="Bottle pixel ROC PR">
  <div class="caption"><strong>Figure 6.</strong> Bottle pixel-level ROC and precision&ndash;recall curves computed from exported <code class="inline">.npy</code> anomaly maps.</div>
</div>
<div class="fig">
  <img class="plate-img" src="{fig_uri('fig_score_by_defect_bottle.png')}" alt="Bottle score by defect">
  <div class="caption"><strong>Figure 7.</strong> Bottle anomaly score distributions across healthy images and each defect category.</div>
</div>
<div class="fig">
  <img class="plate-img" src="{fig_uri('fig_training_curve_bottle.png')}" alt="Bottle training curve">
  <div class="caption"><strong>Figure 8.</strong> Bottle training objective and healthy-validation reconstruction loss over 150 epochs.</div>
</div>

<div class="page-break"></div>
<div class="plate-title">Bottle reconstruction grid</div>
<div class="fig">
  <img class="plate-tall" src="{fig_uri('fig_reconstruction_grid.png')}" alt="Bottle reconstruction grid">
  <div class="caption"><strong>Figure 9.</strong> Bottle reconstruction check showing input, ConvVAE reconstruction, and mean L1 error per defect class.</div>
</div>

<div class="page-break"></div>
<div class="plate-title">Cross-category ranking comparisons</div>
<div class="fig">
  <img class="plate-img" src="{fig_uri('fig_object_vs_texture.png')}" alt="Objects vs textures">
  <div class="caption"><strong>Figure 10.</strong> Mean AUROC for the 10 object categories compared with the 5 texture categories.</div>
</div>
<div class="fig">
  <img class="plate-img" src="{fig_uri('fig_metrics_by_category.png')}" alt="Metrics by category">
  <div class="caption"><strong>Figure 11.</strong> Per-category raw image AUROC, location-adjusted image AUROC, and pixel AUROC sorted by raw AUROC.</div>
</div>

<div class="page-break"></div>
<div class="plate-title">Location adjustment and detection&ndash;localization balance</div>
<div class="fig">
  <img class="plate-img" src="{fig_uri('fig_adjust_delta.png')}" alt="Adjustment delta">
  <div class="caption"><strong>Figure 12.</strong> Change in image AUROC after location adjustment. Aligned parts gain substantially while rotated Hazelnut drops.</div>
</div>
<div class="fig">
  <img class="plate-img" src="{fig_uri('fig_detection_vs_localization.png')}" alt="Detection vs localization">
  <div class="caption"><strong>Figure 13.</strong> Image AUROC versus pixel AUROC per category, colored by object or texture group.</div>
</div>

<div class="page-break"></div>
<div class="plate-title">Score distributions across all 15 categories</div>
<div class="fig">
  <img class="plate-img" src="{fig_uri('fig_score_distribution.png')}" alt="Pooled score distribution">
  <div class="caption"><strong>Figure 14.</strong> Pooled healthy versus defective test anomaly score distributions across all 15 categories.</div>
</div>
<div class="fig">
  <img class="plate-img" src="{fig_uri('fig_score_by_category.png')}" alt="Score by category">
  <div class="caption"><strong>Figure 15.</strong> Paired healthy versus defective test score boxplots per category showing upward shift on Leather and Carpet.</div>
</div>

<div class="page-break"></div>
<div class="plate-title">Validation training curves across all 15 categories</div>
<div class="fig">
  <img class="plate-img" src="{fig_uri('fig_training_curves.png')}" alt="Training curves 15">
  <div class="caption"><strong>Figure 16.</strong> Healthy-validation reconstruction loss over 150 epochs for all 15 categories (note plateaus on Tile and Wood).</div>
</div>
<div class="plate-title">Latency and memory profiling</div>
<div class="fig">
  <img class="plate-img" src="{fig_uri('fig_latency.png')}" alt="Latency">
  <div class="caption"><strong>Figure 17.</strong> Batch-1 median and p95 inference latency per category on Tesla T4.</div>
</div>
<div class="fig">
  <img class="plate-img" src="{fig_uri('fig_memory_per_category.png')}" alt="Memory">
  <div class="caption"><strong>Figure 18.</strong> Peak host RAM and PyTorch GPU memory allocation per category.</div>
</div>

<div class="page-break"></div>
<div class="plate-title">Cross-category qualitative examples</div>
<div class="fig">
  <img class="plate-tall" src="{fig_uri('fig_cross_category_examples.png')}" alt="Cross category examples">
  <div class="caption"><strong>Figure 19.</strong> Representative defective samples across 9 object and texture categories (input, mask, ConvVAE reconstruction, anomaly heatmap).</div>
</div>

</body>
</html>
"""
    os.makedirs(os.path.dirname(HTML_PATH), exist_ok=True)
    with open(HTML_PATH, "w", encoding="utf-8") as f:
        f.write(html)
    print("Wrote HTML:", HTML_PATH)


def render_pdf():
    browser = CHROME if os.path.exists(CHROME) else EDGE
    assert os.path.exists(browser), "No Chromium browser found!"
    cmd = [
        browser,
        "--headless",
        "--disable-gpu",
        "--no-pdf-header-footer",
        f"--print-to-pdf={OUT_PDF}",
        "file:///" + HTML_PATH.replace("\\", "/"),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True)
    assert res.returncode == 0 and os.path.exists(OUT_PDF), f"PDF failed: {res.stderr}"
    size_kb = os.path.getsize(OUT_PDF) // 1024
    print(f"Rendered clean PDF: {OUT_PDF} ({size_kb} KB)")


if __name__ == "__main__":
    build_html()
    render_pdf()
