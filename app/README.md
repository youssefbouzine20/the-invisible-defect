# Bottle demonstration

The [Bottle notebook](../notebooks/cae_bottleneck_bottle.ipynb) runs both trained autoencoders on a single test image. This guide covers the CPU demonstration. A separate application for all five scores is still a proposal.

## Before presenting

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
