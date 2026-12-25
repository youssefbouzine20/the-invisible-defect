# The Invisible Defect · offline viewer

From the project root, with NumPy and Pillow installed, run

```bash
python app/server.py
```

Open [the local website](http://127.0.0.1:8765/) on the same computer. Keep the terminal open and press Ctrl+C to stop. The server listens only on the loopback address. The site uses local assets, with no external fonts or browser packages.

## Three views

- **Inspection** opens Bottle, Small break, sample 000. Choose a category, defect group and sample. The arrows step within that group. Random sample stays in the category. Select any model row to change the map. The mint outline shows the annotation. Switch it off, magnify both images or drag the comparison divider.
- **Results** reads the [shared evaluation](../outputs/comparison/all15/) and [T4 timings](../outputs/benchmarks/t4-002/). Select a category to see its metrics. The overall view averages metrics across categories and pools the timings for each model. Timing starts with prepared inputs.
- **Bottle lab** compares the two separately trained CAEs on the [same 83 test images](../outputs/bottle-width-demo/paired_decisions.csv). Start with Large break 013 and compare the decisions. The original five configurations are unchanged.

Inspection replays saved predictions. An alert means the score exceeded that configuration's frozen validation cutoff. Each heatmap uses its own minimum and maximum for display. The colors indicate relative intensity within the image. Both VAE scores use the same map. The ground truth is shown only for evaluation.

## Optional live Bottle inference

Start the server in an environment with NumPy, Pillow and PyTorch to enable **Run both on CPU** and **Open image**. No GPU or training is needed. The saved views work without PyTorch.

The server checks the hashes of the CAE-16 and CAE-8 weights against their frozen metadata. It runs the same architectures and scoring rule as the [Bottle notebook](../notebooks/cae_bottleneck_bottle.ipynb). The live view reports each decision alongside its archived score for test samples. Use **Show saved sample** to return to the archive.

For an external top-down bottle image, use a PNG or JPEG up to 10 MB and 12 megapixels. The server processes it in memory. No external image has a reference mask or verified label. Differences in framing and lighting can change the score. Keep these examples outside the reported evaluation.

## Notebook fallback

1. Open the repository root in VS Code. Select a fresh Python kernel with PyTorch, NumPy, Matplotlib and Pillow. The shared [requirements](../requirements.txt) cover saved analyses and omit PyTorch.
2. Check that [the paired export](../outputs/bottle-width-demo/) contains `cae-16/weights.pt`, `cae-8/weights.pt`, their frozen metadata, `display.json` and `paired_decisions.csv`.
3. Run **section 4** to define both architectures, then **section 11** to load the weights and score one image. Skip sections 1–3 and 5–10 for a local demonstration. They include Colab setup, training and export.
4. Change only `sample` at the top of section 11 and rerun that cell. Compare the live values with the archived scores printed below it.

## Suggested sequence

| Sample | What the saved run shows |
| --- | --- |
| [good/000.png](../data/raw/mvtec-ad/bottle/test/good/000.png) | Both models leave this normal bottle unflagged despite residuals on the rim. |
| [broken_large/013.png](../data/raw/mvtec-ad/bottle/test/broken_large/013.png) | CAE-16 misses the break. CAE-8 flags it. |
| [good/013.png](../data/raw/mvtec-ad/bottle/test/good/013.png) | CAE-16 raises a false alarm. CAE-8 leaves the bottle unflagged. |

The bright pixels show reconstruction error. The alert compares the mean of the largest 502 errors with the model's own frozen threshold. A score equal to the threshold produces no alert.

These examples were chosen after evaluation. Across all 83 bottles, only four decisions differed. Use the [paired counts](../outputs/bottle-width-demo/paired_counts.csv) to show how common each outcome was.

**Offline fallback** — Open the [saved normal example](../outputs/bottle-width-demo/normal_rim.png) and [results](../outputs/bottle-width-demo/summary.csv). Describe these as recorded outputs. If a live decision changes near a cutoff, keep the archived result in the report.
