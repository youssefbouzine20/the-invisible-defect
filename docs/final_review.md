# Final review of The Invisible Defect

24 December 2026 · Working branch `codex/integration` · [Code and results at abf55a8](https://github.com/youssefbouzine20/the-invisible-defect/tree/abf55a8b86fddd45db4c7f7bcbc74b061c179eda)

**Verdict.** The joint tables support an exploratory comparison of three methods. On 24 December the owner confirmed 28 passing tests across the shared evaluator (9), CAE (4), VAE (7) and PatchCore (8). All six comparison tables matched on replay. Publication review remains open. Keep the original scores, cutoffs and test images fixed.

This review uses the approved YAML, [public project description](https://anassbelcaid.github.io/deeplearning-course/student-projects/), current code, saved notebooks, reports, exports and Git history. It distinguishes calculations from saved records from fresh execution. It is not a new training run or a replacement for the instructor's rubric.

## 1. Findings in order of priority

| Priority | Evidence | Action before use |
| --- | --- | --- |
| Verified inputs and destinations | The revised [VAE notebook](../models/vae/vae_mvtec_all15_pipeline.ipynb) reserves an isolated directory. The [CLI](../models/vae/export_predictions.py) requires a fresh run ID. | Youssef confirmed 7/7 CPU handoff checks on 24 December. Saved notebook outputs document the earlier execution. |
| Corrected locally | The [VAE report](../models/vae/REPORT_VAE.pdf) and [Markdown](../models/vae/REPORT_VAE.md) reconcile the [joint counts](../outputs/comparison/all15/by_defect.csv). Of 11 misses, nine were contamination. Eight were in the ten lowest-scoring misses. | The [PDF builder](../models/vae/build_paper_pdf.py) now includes the common native-mask comparison in Table 5. Preserve the pilot separately. |
| Corrected locally | The report describes the 0.0298 mean absolute gap in normal score means and the low KL values. | Those summaries cannot rule out overfitting or establish posterior collapse. The experiment changes normalization and pooling together. |
| Verified 24 December | Both archived CAE runs match all 15 splits. The [shared check](../models/cae/split_manifest.py) handles uniform LF and CRLF. | Youssef ran `python -m unittest -v models.cae.test_split_manifest`. All 4 tests passed in 0.079 s, including rejection of irregular endings, content and order changes. |
| High | Live `main` was at `fc98789`, 11 commits behind integration. No open PR was returned. The new [report](synthesis/synthesis.pdf), LaTeX source, logo and figures were local at review time. | Keep the reports and figure sources together. Verify the staged paths, publish integration, then review a PR into the default branch. Share a link to the exact reviewed version. |
| Verified inputs | The [VAE loader](../models/vae/dataset.py) requires the shared splits. | The [CPU tests](../models/vae/test_handoff.py) cover missing or changed inputs and destination handling. They cannot establish GPU behavior or weight contents. |
| Verified 24 December | The revised [PatchCore handoff](../models/patchcore/handoff.py) reserves a fresh run directory and checks map identity and peak scores. | Youssef confirmed 8/8 [CPU tests](../models/patchcore/test_handoff.py) passed. The two archived runs agreed on all 125 Bottle scores and maps. The bank hashes matched the manifests. No GPU rerun was involved. |
| Medium | The Bottle and CAE–PatchCore analysis notebooks write figures and CSVs. [Audit](../data_tools/audit.py#L137) replaces its selected output. | Use new destinations for any repeats. For a read-only demonstration, open [all15_comparison](../notebooks/all15_comparison.ipynb). |
| Updated locally | The [VAE guide](../models/vae/README.md) identifies the tracked export and separate checkpoints. The [CAE guide](../models/cae/README.md) distinguishes earlier Bottle evaluation. | Use the [joint protocol](experiment_protocol.md) and [five-score evaluator](../data_tools/compare.py) for the comparison. |

**Bottle operating point.** At the 41st of 42 sorted normal validation scores the raw VAE detected 52 of 63 defective bottles. It missed nine contamination cases and two small breaks. The average absolute gap between validation and test normal-score means across categories was 0.0298. On Carpet the mean rose from 0.4680 to 0.6340 and on Leather from 0.2450 to 0.3328.

The [per-image rows](../outputs/comparison/all15/per_image.csv) identify the nine Bottle contamination IDs as `003, 008, 009, 011, 014, 015, 016, 019, 020`. The small breaks are `005, 015`. The earlier Bottle pilot uses a different VAE export. Retain both runs and identify the one used for each figure.

## 2. Evidence against the approved plan

| Requirement | Evidence and qualification |
| --- | --- |
| Scope and data | The 15-category study extends the Bottle and Tile proposal. The [saved audit](../outputs/audit/all.json) reports 15 passes, 1,258 paired masks, no reported integrity issues, no exact train/test image duplicates within category and no empty masks after resizing. It cannot exclude near duplicates or unseen production shifts. |
| Normal training and common split | [Preparation](../data_tools/preparation.py) shuffles sorted normal IDs with seed 42 per category, rounding 20% for validation. The [manifests](../splits/) cover 2,903 training and 726 validation examples. Official test has 467 normal and 1,258 defective images. Model fitting uses normal product images. The PatchCore backbone also uses ImageNet pretraining. |
| Common input, separate scoring | Full-frame RGB at 224 × 224. [CAE](../models/cae/model.py) shares weights for raw and location-adjusted residuals. [VAE](../models/vae/score.py) changes normalization and pooling together, retaining one raw map. [Custom PatchCore](../models/patchcore/README.md) concatenates two ResNet-18 layers, samples 10% of patches at random and scores by maximum distance. The proposal named Anomalib. Do not attribute these numbers to its implementation. |
| Detection and localization | The four frozen exports each cover 2,451 inputs. Five scores produce 75 category metrics and 8,625 test decisions. The evaluator uses 60 category-map combinations, interpolates continuous maps to the native masks and includes normal-image pixels. The VAE-only mask protocol gives 85.25% pixel AUROC and 26.34% pixel AP. Use 85.29% and 26.45% in the joint study. |
| Calibration and test independence | For each category and score the cutoff is the normal validation value at one-based rank `min(n, ceil(0.95 × (n + 1)))`. Only strictly higher scores trigger alerts. Some score variants followed test inspection, so final-test-only selection was not maintained. An independent confirmatory result needs fresh untouched observations. |
| Bottleneck experiment | The [Carpet pilot](../models/cae/SPATIAL_PILOT.md) compared 16 × 14 × 14 and 4 × 28 × 28. Both contain 3,136 numbers and their surrounding networks differ. The proposed two-size comparison remains open. The YAML allows omission under time or GPU constraints. State the scope change honestly and confirm it with the instructor if necessary. |
| Error analysis | The [joint report](synthesis/synthesis.pdf) covers false alarms, misses and four matched examples. Size groups contain 17, 482 and 759 defective images. Only four categories contribute to the smallest band. A peak hit permits ties and measures one location, not the fraction segmented. |
| Timing and memory | The [T4 run](../outputs/benchmarks/t4-002/) contains 75 records under one protocol, 10 warm-ups each, three passes over each test set, FP32 and batch one. The isolated worker includes transfers and scoring. It excludes file loading and preparation. GPU memory is peak PyTorch allocation and host memory is lifetime process peak RSS. |
| Submission | The [course gallery](https://anassbelcaid.github.io/deeplearning-course/student-projects/) confirms the title and four authors. The local synthesis has nine pages, six figures and four tables. No tracked team slide deck was found. Check the final submission instructions with the course announcement. |

## 3. Reconciliation of saved results

The category means below come from the [75 image rows](../outputs/comparison/all15/image_metrics.csv) and [60 localization rows](../outputs/comparison/all15/pixel_metrics.csv). Counts come from the individual decisions. The last two columns summarize the [recorded durations](../outputs/benchmarks/t4-002/) in milliseconds. These agree at report precision with the [macro table](../outputs/comparison/all15/macro.csv) and [timing summary](../outputs/benchmarks/t4-002/overall.csv).

| Configuration | Image AUROC | Pixel AP | Macro F1 | Detected / 1,258 | False alarms / 467 | Alert and peak in mask | Median | P95 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| CAE Reference | 63.12% | 13.97% | 26.10% | 247 | 43 | 181 | 2.142 | 2.865 |
| CAE Adjusted | 73.16% | 15.73% | 38.72% | 334 | 47 | 246 | 2.873 | 7.163 |
| VAE Raw | 74.16% | 26.45% | 47.72% | 418 | 64 | 309 | 7.871 | 12.039 |
| VAE Adjusted | 78.62% | 26.45% | 47.75% | 414 | 53 | 296 | 7.871 | 11.531 |
| Custom PatchCore | 86.85% | 43.32% | 62.65% | 632 | 29 | 529 | 7.463 | 10.296 |

- **Detection.** PatchCore leads image AUROC on ten categories, VAE Adjusted on Cable, Grid, Toothbrush and Transistor, CAE Adjusted on Screw. PatchCore has 54.43% mean category recall and 50.24% pooled recall. It misses 626 defects. AUROC is a ranking statistic.
- **Localization.** PatchCore leads pixel AP on 13 categories. VAE leads on Grid and Hazelnut. The standalone CAE dual scorer uses a coarse map that gives 20.01% mean pixel AP. The timed adjusted CAE uses a different map and gives 15.73%. See [Omar's experiment](../models/cae/COMBINED_SCORING.md).
- **Thresholds.** VAE Raw on Bottle illustrates the effect of a single case. Contamination 014 scored 0.46548, above the interpolated P95 of 0.46303 but below the shared cutoff of 0.46558. The two rules give 53 and 52 detections respectively on the same raw export. Retain the shared cutoff.
- **Failures.** On Grid, VAE Adjusted reaches 97.83% image AUROC and detects 20/57. On Leather it flags all 32 normal images. On Grid a PatchCore maximum touches the outer row or column of the 224 × 224 map in 54/57 defective images. In 53/57 no native maximum hits the annotation and a border maximum is present. This pattern does not identify a cause.
- **Speed.** The reference CAE is fastest by category median in all 15 categories. Pooled medians, P95, throughput and memory maxima agree with the 75 saved records. Each configuration has 5,175 timed calls on 1,725 distinct images. Repeated passes reuse those images.
- **Validation replay.** The [recovery notes](project_progress.md) report 38 changed decisions out of 3,630, all at exact saved cutoff ties. The 3,555 decisions away from ties agreed. This is a numerical reproducibility check on calibration data. The raw recovery tables remain separate from the tracked benchmark.

### Independent reading of the saved predictions

The 15 seed-42 manifests contain 2,903 distinct training IDs and 726 distinct validation IDs with no overlap. The Git inventory has 3,629 training-pool images, 1,725 test images and 1,258 masks. Across the four [prediction exports](../outputs/comparison/all15/protocol.json), each score has 726 normal validation values and 1,725 test values.

I used the sorted validation scores to recover all 75 cutoffs, then paired the saved test scores by image ID. All 8,625 score, threshold and decision combinations agreed with the published table. Each cutoff equalled exactly one validation score. No saved test score equalled its cutoff.

For each category, I calculated AUROC by counting correctly ordered positive–negative pairs, with half credit for ties. I calculated AP by averaging precision at each positive score, including all ties. The largest absolute difference from the 75 reported image AUROC and AP pairs was below 10⁻¹⁵. The confusion counts agreed exactly. The 365 defect rows and 170 size rows agree with the 6,290 defective image–configuration rows. Mask bands agree with the areas in the [saved audit](../outputs/audit/all.json). The two VAE scores have identical peak hits and per-image pixel AP on all 1,258 defects. The full CPU repeat reproduced all 60 pooled pixel metric rows from the saved maps.

**Why Bottle has two VAE counts.** The [pilot](../outputs/vae/run-01/predictions.csv) and [full export](../outputs/vae/run-all15/predictions.csv) both give raw image AUROC 92.54%. All 125 raw score values differ across those two runs. At the same validation rank, the pilot cutoff of 0.455504 gives 53/63 and the full cutoff of 0.465583 gives 52/63. Both give four false alarms. The full study also has a separate interpolated P95 calculation. Label the run and cutoff rule whenever presenting a count. All 125 saved Bottle PatchCore scores agree across its two exports.

**PatchCore operating point.** The [pilot manifest](../outputs/patchcore/bottle-001/run.json) and [full manifest](../outputs/patchcore/all-001/run.json) list the same Bottle bank digest. They record 167 × 784 = 130,928 fitting patches and a bank of 13,093. The shared image table gives 60/63 detections and 0/20 false alarms for Bottle, compared with 4/57 and 1/21 for Grid. The contrast at the original cutoffs illustrates category dependence. It cannot establish why a particular defect was missed.

**Numerical sensitivity.** Five saved CAE test scores sit closer to their cutoff than the largest absolute validation replay difference observed for that configuration across categories. The signed margin is the stored score minus the stored cutoff.

| Configuration | Test ID | Signed margin | Frozen decision |
| --- | --- | ---: | --- |
| CAE Reference | `hazelnut/test/cut/008.png` | +0.00011967 | Alert |
| CAE Reference | `leather/test/glue/004.png` | +0.00008679 | Alert |
| CAE Adjusted | `bottle/test/good/010.png` | −0.00889492 | Normal |
| CAE Adjusted | `pill/test/crack/011.png` | −0.00209808 | Normal |
| CAE Adjusted | `wood/test/scratch/007.png` | +0.00615788 | Alert |

The observed maxima were 0.0001475215 for CAE Reference and 0.01796722 for CAE Adjusted. These are descriptive values across validation images. They cannot bound the test errors or establish that any test decision changed. Preserve the full-precision scores and label benchmark timing separately from the frozen performance evaluation.

## 4. Repository and verification scope

- In the reviewed tree, Git tracks 17,174 paths including 33 notebooks. The four shared analysis notebooks, 11 CAE notebooks and VAE notebook have saved execution counts. No tracked notebook stores an error output. The 15 category notebooks and two Colab notebooks are source copies. Local visual outputs cover Bottle, Cable, Capsule, Carpet, Grid and Hazelnut. The saved dataset audit covers all 15.
- An ignored old copy of `data_preparation.ipynb` under `outputs/local_notebook_runs` still points to the retired package. The [current notebook](../notebooks/data_preparation.ipynb) uses the shared loader and records all 15 splits. Use the tracked notebook.
- The four main exports contain 9,804 validation and test maps. The additional 250 maps belong to the Bottle pilots. The [comparison manifest](../outputs/comparison/all15/protocol.json) fingerprints the 15 split files, four prediction CSVs and four run descriptions. Those 23 hashes alone cannot certify every map or raw image.
- The original VAE handoff lacks some provenance fields requested in the protocol, including a Git revision. Preserve it unchanged. The separate checkpoint archive, training references and Drive paths are dependencies for inference replay. Reading the comparison requires none of those private assets.
- The [shared tests](../data_tools/test_compare.py) and [metric tests](../data_tools/test_evaluate.py) cover ranking, ties, native alignment, malformed rows, split coverage and protection of existing outputs. On 24 December 2026 Youssef ran both modules in the project environment. All nine tests passed in 0.354 s. Unit tests do not verify all model weights, full datasets or notebook execution.

### Before handoff

1. Completed on 24 December 2026. All nine shared unit tests passed.
2. Completed the VAE document correction, seven VAE checks and eight PatchCore checks. The published outputs remain unchanged.
3. Completed on 24 December 2026. The owner reran the evaluator from the frozen exports. All 23 input hashes and all six tables agreed.
4. Resolve the proposed bottleneck experiment as a documented scope decision. Finish the joint presentation, review the PDF and its attributions, then verify the exact GitHub link the instructor will receive.

### Full comparison repeat on 24 December 2026

The owner ran `python -m data_tools.verify_comparison` from the repository root. The evaluator read 2,904 validation maps and 6,900 test maps across 15 categories and four map families. It used the test maps to recompute localization. All 23 recorded input hashes matched. All six tables agreed with the original comparison under the comparison rules below.

| Table | Matching rows |
| --- | ---: |
| Image metrics | 75 |
| Pixel metrics | 60 |
| Macro averages | 5 |
| Per-image decisions | 8,625 |
| Defect types | 365 |
| Defect sizes | 170 |

The local repeat is in `outputs/review-_gj3cj8v/comparison/`. The [original comparison](../outputs/comparison/all15/) remains the reporting source. This repeat predates the CAE split compatibility edits and does not exercise the legacy export tools.

### Reproduction commands for the project owner

Use Git Bash from the repository root with the project environment active. Run the shared tests first and review any failures before proceeding.

```bash
python -m unittest -v data_tools.test_evaluate data_tools.test_compare
```

The [full comparison check](../data_tools/verify_comparison.py) checks the 23 recorded input hashes and repeats the common evaluation on CPU. It reads the validation maps for shape, type and finite values and uses the test maps for localization. It writes the new tables under a unique ignored `outputs/review-*/comparison/` directory. Keep the original files unchanged.

```bash
python -m data_tools.verify_comparison
```

The expected final line is `PASS - all 6 tables agree with the original comparison.` Scores, thresholds, decisions, image IDs, peak hits and size bands must match exactly. The remaining numeric comparisons use relative tolerance 1e-10 and absolute tolerance 1e-12. A mismatch stops the run and identifies the difference.

This comparison can reveal changed outputs. It reuses the same metric implementation, so the known-answer unit tests serve a separate purpose. A matching repeat cannot establish independent test performance or reproduce training.

### Document inspection

The 20-page CAE report, 16-page VAE report and nine-page synthesis all rendered without blank pages. For the joint presentation, use the six figures from [the synthesis](synthesis/figures/). Keep the independent CAE and VAE experiments labeled with their original protocols.
