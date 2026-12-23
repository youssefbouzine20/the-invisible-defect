# The Invisible Defect project progress

Updated 23 December 2026

## Current status

We evaluated all 15 categories of MVTec AD from the saved CAE, VAE and custom PatchCore exports. [Open the comparison](../notebooks/all15_comparison.ipynb) · [See the protocol](experiment_protocol.md)

| Date | Milestone | Evidence |
| --- | --- | --- |
| 20 December | Bottle pilot | [Four configurations](../notebooks/model_comparison.ipynb) on 83 test bottles |
| 21 December | CAE and PatchCore | [Calibration and localization](../notebooks/cae_vs_patchcore.ipynb) on 1,725 test images |
| 23 December | Full comparison | [Five scores](../outputs/comparison/all15/macro.csv), [four map families](../outputs/comparison/all15/pixel_metrics.csv) and [8,625 decisions](../outputs/comparison/all15/per_image.csv) |
| 23 December | Repository handoff | Included [2,451 VAE maps and two metadata files](../outputs/vae/run-all15/), [both audit reports](../outputs/audit/), the [evaluator](../data_tools/compare.py) and [checks](../data_tools/test_compare.py). The earlier pilots are preserved. |

## Next steps

- [x] Verify the full export, category splits, cutoffs, and saved figures. Review Grid, Leather and Hazelnut at fixed thresholds.
- [ ] Verify CAE and PatchCore inference against saved validation predictions before timing either model.
- [ ] Obtain the original VAE checkpoints for all 15 categories, identify their training run and recover the reference arrays or rebuild them from training IDs.
- [ ] Measure batch-one latency and memory on matched hardware using the [benchmark protocol](experiment_protocol.md#runtime-and-memory). Keep model loading and file access outside the timing window.
- [ ] Prepare the joint report and presentation. Include category counts for small defects, examples of false alarms and misses, and the limits of the comparison.

### Five image scores across MVTec AD — 23 December 2026

The [comparison notebook](../notebooks/all15_comparison.ipynb) reads the [saved results](../outputs/comparison/all15/). The [evaluator](../data_tools/compare.py) uses the two CAE exports, VAE run-all15 and PatchCore all-001. Original Bottle and CAE vs PatchCore results remain separate.

| Image score | Image AUROC | Image AP | F1 | Map family | Native pixel AUROC | Native pixel AP |
| --- | ---: | ---: | ---: | --- | ---: | ---: |
| CAE Reference | 63.12% | 81.94% | 26.10% | CAE Reference | 74.58% | 13.97% |
| CAE Adjusted | 73.16% | 88.11% | 38.72% | CAE Adjusted | 67.33% | 15.73% |
| VAE Raw | 74.16% | 87.91% | 47.72% | VAE | 85.29% | 26.45% |
| VAE Adjusted | 78.62% | 89.86% | 47.75% | VAE | 85.29% | 26.45% |
| PatchCore | 86.85% | 93.53% | 62.65% | PatchCore | 94.65% | 43.32% |

Each number averages 15 category metrics equally. Both VAE rows use the same raw heatmap. Localization pools all native test pixels within each category, including normals, after bilinear upsampling. This differs from the VAE report at 224 × 224 and from median per-image AP in the earlier notebook. The 75 cutoffs use normal validation scores only, rank `min(n, ceil(0.95 × (n+1)))` from one, and a strict greater-than decision. Equal scores remain normal. The validation rule does not guarantee a 5% test false alarm rate.

PatchCore led image AUROC on ten categories, adjusted VAE on Cable, Grid, Toothbrush and Transistor, and adjusted CAE on Screw. Adjusted VAE ranked Grid well (97.83% AUROC) but detected 20/57 defects at the fixed cutoff. Both VAE scores flagged 32/32 normal Leather images. Treat comparisons as exploratory given prior inspection of test performance.

**Handoff.** Verified `vae_export_all15.zip` (SHA-256 `8618de1b2eab60fa276b81f5f040732471ffef1e905e3f59303e564dd8a5abc9`) against 2,451 extracted maps, predictions.csv and run.json in `outputs/vae/run-all15/`. Recovered every raw VAE score from the 99.5th percentile. Adjusted image metrics use the supplied adjusted scores. No adjusted map or independent reconstruction of the training reference was provided.

**Checks.** Nine unit tests passed with `python -m unittest data_tools.test_evaluate data_tools.test_compare`. Verified 9,804 map paths, 726 validation and 1,725 test IDs per run, 75 image results, 60 native localization results and 8,625 test decisions. The 45 VAE image values agree with the handoff. The previous 5,175 CAE and PatchCore decisions agree with the shared evaluation. Both CAE runs reproduce the saved image and pixel metrics within floating-point precision. PatchCore led native pixel AP on 13 categories and the VAE led on Grid and Hazelnut.

To reproduce with all exports present, run `python -m data_tools.compare --output outputs/comparison/all15_repeat` from the repository root using an unused directory. The script refuses to overwrite a prior run. The tables include results by category, defect type and native mask area. The notebook reads the tables directly. The evaluator needs the four frozen exports.

### Proposal and evidence review — 23 December 2026

The [course gallery](https://anassbelcaid.github.io/deeplearning-course/student-projects/) lists the approved project. The submitted proposal asks about detection, localization of small defects and prediction time without faulty training examples. No detailed presentation rubric was found on the public pages reviewed.

- Reconciled all 23 input hashes in [protocol.json](../outputs/comparison/all15/protocol.json). For each of 75 category and score pairs, comparing every defective score with every normal score and awarding half credit for ties reproduced image AUROC. All 8,625 decisions matched the original scores and validation rule. The split lists cover 2,903 training and 726 validation images without overlap. All 15 PatchCore memory bank hashes match their metadata.
- The two CAE exports use identical checkpoint bytes in each category. Their difference is scoring. The Carpet geometry pilot keeps 3,136 latent values and changes several architectural details. It does not isolate bottleneck size. Disclose the optional experiment as unfulfilled unless separately documented. Identify the custom PatchCore variant, including ImageNet pretraining and random bank sampling.
- In [image_metrics.csv](../outputs/comparison/all15/image_metrics.csv), VAE Adjusted has Grid AUROC 97.83% with 20/57 detections and 0/21 false alarms. Both VAE scores flag 32/32 normal Leather images. Hazelnut AUROC drops from 94.82% to 63.75% after adjustment. These examples describe different outcomes at frozen scores and cutoffs. No causal interpretation is established.
- The area bands in [by_size.csv](../outputs/comparison/all15/by_size.csv) contain 17, 482 and 759 defective images. Below 0.1% of native area, Capsule and Pill each contribute seven images, Leather two and Screw one. PatchCore alerts on 10/17 and has a peak inside the mask on 6/17. VAE Raw alerts on 2/17 and has a peak inside on 10/17. Each count uses all 17 images. A peak hit only requires one maximum inside the mask. Composition and small counts limit generalization.
- Reproduction issue in [CAE export](../models/cae/export.py#L54). Both runs record split hashes matching the CRLF form of all 15 current LF manifests. A raw byte check can reject a fresh export. Verify line-ending equivalence and retain strict checks for any content change before replay. No manifests or checkpoints changed.
- 23 December 2026 — CAE and PatchCore handoff check. All 15 CAE checkpoint pairs and 15 bank hashes match the saved metadata. All 15 CAE reference files contain finite 224 × 224 median and scale arrays with positive scales. The saved model code supports reuse. Next, check parity on validation inputs in Colab with the original ResNet-18 weights before timing. Exclude disk reads from PatchCore timing. Runtime parity remains unverified.
- Next priority is the [matched latency protocol](experiment_protocol.md). The VAE export contains no weights. Obtain the original 15 category checkpoints and training references or rebuild references from the same training IDs. Verify score parity first. Draft the joint report in parallel and label comparisons exploratory because of previous test inspection. Do not infer inference latency from saved maps or export durations.

## Notes for the report

- **Bottle runs.** The raw VAE in the full export detects 52/63 defective bottles at rank 41/42, including 12/21 contamination cases. Nine of its eleven misses are contamination. The earlier pilot detects 53/63. Keep the run IDs with the results.
- **Localization.** The [VAE study](../models/vae/REPORT_VAE.md) evaluates 224 × 224 masks. Use native-resolution results from the common evaluator when comparing methods. The adjusted CAE and the dual scorer in the [CAE paper](cae-paper/cae-paper.pdf) are different configurations.
- **Border response.** On Grid, Carpet and Tile, the [PatchCore peak analysis](../outputs/comparison/cae_vs_patchcore/06_boundary_maxima.pdf) found 137 corner blocks, 60 edge strips and 115 interior peaks in 312 images. The pattern alone cannot establish its cause.
- **Hardware.** Model-specific exports and benchmarks use different timing boundaries. Their durations cannot establish a common speed ranking.

## Work completed

| Milestone | Evidence |
| --- | --- |
| Repository started | The first GitHub commit added the README and `.gitignore`. [Initial GitHub commit](https://github.com/youssefbouzine20/the-invisible-defect/commit/283f3fac121c125002da51b2a95b4afcd4f10ac9) |
| Dataset acquisition | All 15 categories are available under `data/raw/mvtec-ad/`. The acquisition check counted 5,354 images and 1,258 ground-truth masks. The project copy matched the extracted source file by file using SHA-256. [MVTec benchmark, Table 1](https://www.mvtec.com/fileadmin/Redaktion/mvtec.com/05_research_teaching/datasets/mvtec_ad.pdf) |
| Dataset sharing | Removed `data/` from `.gitignore` on 29 November. Checked that the complete Git tree matches the local dataset inventory: 15 categories, 5,354 images, 1,258 masks, and the 32 original license and attribution files. [Dataset guide](../data/) |
| Audit environment | The Windows project environment uses Python 3.13.7. Audit dependencies are listed in [requirements.txt](../requirements.txt). Youssef confirmed that the VS Code notebook kernel uses the project's `.venv`. |
| Experiment protocol | The [experiment protocol](experiment_protocol.md) specifies the split, input and prediction formats, validation-based threshold, metrics, and benchmarking rules. |
| Bottle audit | The notebook inventory agreed with the script's folder counts. The saved report `outputs/audit/bottle.json` has status `PASS`. |
| Missing-mask test | A test fixture contained a defective image without its mask. The auditor identified the expected mask path and returned exit code `1`. |
| Full dataset audit | `outputs/audit/all.json` records `PASS` for all 15 categories, 1,258 matched image–mask pairs, and zero integrity issues. Every audited mask retained at least one marked pixel at 224 × 224. |
| Bottle analysis | The [bottle notebook](../notebooks/categories/bottle_audit.ipynb) reports the inventory, integrity checks, and defect sizes. The mask overlay for the selected `broken_small` example aligns with the chip on the lower-left rim. |
| Individual category notebooks | [The category notebook folder](../notebooks/categories/) contains one audit for each of the 15 categories. Saved runs for bottle, cable, capsule, carpet, grid, and hazelnut all show `PASS`, matching mask counts, two figures each, and zero errors. The other nine notebooks are ready for visual review. The [shared analysis code](../data_tools/audit_analysis.py) supplies the tables and figures for the 14 additional categories. |
| Bottle data prepared | The [bottle split](../splits/bottle.json) contains 167 training and 42 validation images. The official test set contains 83 images. The preparation preview resized `bottle/train/good/009.png` to 224 × 224. |
| All categories prepared | The [preparation notebook](../notebooks/data_preparation.ipynb) saved all 15 split files. The run showed **2,903 training**, **726 validation**, and **1,725 official test** images. The training and validation lists are disjoint within each category. |
| Team handoff | Checked that all 15 split files cover their category's local normal training images with disjoint train and validation IDs. Each model folder explains what data is ready, what the owner builds, and what they return. The setup guide distinguishes shared data packages from each model owner's dependencies and explains how to reproduce the notebooks. [Shared splits](../splits/) · [Team guides](../README.md#who-does-what) · [Data guide](data_work.md) |

## Verified bottle results

The native bottle images and masks are 900 × 900 pixels. The counts below come from the local inventory and the saved audit report.

| Group | Training images | Official test images | Ground-truth masks |
| --- | ---: | ---: | ---: |
| Normal (`good`) | 209 | 20 | 0 |
| Large break (`broken_large`) | 0 | 20 | 20 |
| Small break (`broken_small`) | 0 | 22 | 22 |
| Contamination (`contamination`) | 0 | 21 | 21 |
| **Total** | **209** | **83** | **63** |

The audit matched all 63 defective test images by filename to their ground-truth masks. It found zero missing masks, zero unmatched masks, zero image or mask integrity issues, and zero exact pixel duplicate groups across the official training and test splits. All 63 masks retained at least one marked pixel when resized to 224 × 224 with nearest-neighbor interpolation. Use the native masks for localization scoring.

The saved notebook reports median mask areas of **2.4370%** for small breaks, **11.8670%** for large breaks, and **7.2479%** for contamination. The observed ranges overlap, so the planned size analysis should group defects by measured mask area.

### Common Bottle evaluation — 20 December 2026

The [pilot results](../outputs/comparison/bottle_comparison.json) use the original four Bottle exports, including VAE `run-01` and PatchCore `bottle-001`. Each threshold used the 41st of 42 sorted normal validation scores with a strict greater-than decision. Test metrics use 20 normal and 63 defective images. Pixel scores use the original 900 × 900 masks.

| Configuration | Image AUROC | Pixel AUROC | Image AP | Pixel AP | F1 | TP | FP | FN | TN |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| CAE Reference | 0.6651 | 0.7408 | 0.8907 | 0.1354 | 0.6535 | 33 | 5 | 30 | 15 |
| CAE Adjusted (exploratory) | 0.9159 | 0.7428 | 0.9737 | 0.2941 | 0.9180 | 56 | 3 | 7 | 17 |
| VAE | 0.9254 | 0.8708 | 0.9776 | 0.3829 | 0.8833 | 53 | 4 | 10 | 16 |
| Custom PatchCore | 0.9913 | 0.9804 | 0.9974 | 0.7300 | 0.9756 | 60 | 0 | 3 | 20 |

PatchCore detected 20/20 large breaks, 22/22 small breaks and 18/21 contamination cases. All three misses were contamination. CAE Adjusted detected 003 and 012. VAE detected 004 and 012. CAE Reference missed all three. These observations motivate visual inspection, without establishing that fusion improves performance. Only three defective masks covered less than 1% of the image and none covered less than 0.1%. Treat size comparisons as descriptive.

## Reproduce the audit

From the project root in Git Bash, activate the environment and run the bottle audit:

```bash
source .venv/Scripts/activate
python data_tools/audit.py --root data/raw/mvtec-ad --category bottle
```

The audit script saves the inventory, integrity findings, and per-image mask measurements in `outputs/audit/bottle.json`. [Audit script](../data_tools/audit.py) · [Reference inventory](../data_tools/mvtec_ad_inventory.json) · [MVTec AD extended benchmark, Tables 1 and 8](https://link.springer.com/content/pdf/10.1007/s11263-020-01400-4.pdf)

The full audit command uses the same checks and saves a separate report at `outputs/audit/all.json`:

```bash
python data_tools/audit.py --root data/raw/mvtec-ad --all
```
