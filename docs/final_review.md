# Final review of The Invisible Defect

24 December 2026 · [Reviewed revision on main, 06aec6a](https://github.com/youssefbouzine20/the-invisible-defect/tree/06aec6a457547b7ed3ca7b4b3230003dcca4fadc)

**Verdict.** The joint tables support an exploratory comparison of three methods. On 24 December the owner confirmed 28 passing tests across the shared evaluator (9), CAE (4), VAE (7) and PatchCore (8). All six comparison tables matched on replay. The [Bottle CAE width study](#bottle-cae-width-study) was completed separately after the reviewed revision. Its two runs leave the joint comparison unchanged.

This review uses the approved YAML, [public project description](https://anassbelcaid.github.io/deeplearning-course/student-projects/), current code, saved notebooks, reports, exports and Git history. It distinguishes calculations from saved records from fresh execution. It is not a new training run or a replacement for the instructor's rubric.

## 1. Findings in order of priority

| Priority | Evidence | Action before use |
| --- | --- | --- |
| Verified inputs and destinations | The revised [VAE notebook](../models/vae/vae_mvtec_all15_pipeline.ipynb) reserves an isolated directory. The [CLI](../models/vae/export_predictions.py) requires a fresh run ID. | Youssef confirmed 7/7 CPU handoff checks on 24 December. Saved notebook outputs document the earlier execution. |
| Corrected locally | The [VAE report](../models/vae/REPORT_VAE.pdf) and [Markdown](../models/vae/REPORT_VAE.md) reconcile the [joint counts](../outputs/comparison/all15/by_defect.csv). Of 11 misses, nine were contamination. Eight were in the ten lowest-scoring misses. | The [PDF builder](../models/vae/build_paper_pdf.py) now includes the common native-mask comparison in Table 5. Preserve the pilot separately. |
| Corrected locally | The report describes the 0.0298 mean absolute gap in normal score means and the low KL values. | Those summaries cannot rule out overfitting or establish posterior collapse. The experiment changes normalization and pooling together. |
| Verified 24 December | Both archived CAE runs match all 15 splits. The [shared check](../models/cae/split_manifest.py) handles uniform LF and CRLF. | Youssef ran `python -m unittest -v models.cae.test_split_manifest`. All 4 tests passed in 0.079 s, including rejection of irregular endings, content and order changes. |
| Published | GitHub `main` and the integration branch both reached [06aec6a](https://github.com/youssefbouzine20/the-invisible-defect/tree/06aec6a457547b7ed3ca7b4b3230003dcca4fadc). | The [report](synthesis/synthesis.pdf), LaTeX source, logo and figures are included. |
| Verified inputs | The [VAE loader](../models/vae/dataset.py) requires the shared splits. | The [CPU tests](../models/vae/test_handoff.py) cover missing or changed inputs and destination handling. They cannot establish GPU behavior or weight contents. |
| Verified 24 December | The revised [PatchCore handoff](../models/patchcore/handoff.py) reserves a fresh run directory and checks map identity and peak scores. | Youssef confirmed 8/8 [CPU tests](../models/patchcore/test_handoff.py) passed. The two archived runs agreed on all 125 Bottle scores and maps. The bank hashes matched the manifests. No GPU rerun was involved. |
| Medium | The Bottle and CAE–PatchCore analysis notebooks write figures and CSVs. [Audit](../data_tools/audit.py#L137) replaces its selected output. | Use new destinations for any repeats. For a read-only demonstration, open [all15_comparison](../notebooks/all15_comparison.ipynb). |
| Updated locally | The [VAE guide](../models/vae/README.md) identifies the tracked export and separate checkpoints. The [CAE guide](../models/cae/README.md) distinguishes earlier Bottle evaluation. | Use the [joint protocol](experiment_protocol.md) and [five-score evaluator](../data_tools/compare.py) for the comparison. |

**Bottle operating point.** At the 41st of 42 sorted normal validation scores the raw VAE detected 52 of 63 defective bottles. It missed nine contamination cases and two small breaks. The average absolute gap between validation and test normal-score means across categories was 0.0298. On Carpet the mean rose from 0.4680 to 0.6340 and on Leather from 0.2450 to 0.3328.

The [per-image rows](../outputs/comparison/all15/per_image.csv) identify the nine Bottle contamination IDs as `003, 008, 009, 011, 014, 015, 016, 019, 020`. The small breaks are `005, 015`. The earlier Bottle pilot uses a different VAE export. Retain both runs and identify the one used for each figure.

## 2. Evidence against the approved plan

### What the course actually publishes

The [student gallery](https://anassbelcaid.github.io/deeplearning-course/student-projects/) marks the project approved and lists the same four authors and research summary as the supplied `the-invisible-defect-proposal.yml`. Only the public summary can be checked against the gallery. The detailed commitments below come from the team’s YAML. The [course template](https://anassbelcaid.github.io/deeplearning-course/student-projects/project-proposal.yml) asks teams to name a design choice and predict its effect. The team chose CAE bottleneck size.

The [course logistics](https://anassbelcaid.github.io/deeplearning-course/logistics.html) describe implementation, experimental reasoning and communication for coursework. They mention individual understanding and contribution for a group assessment. The [schedule](https://anassbelcaid.github.io/deeplearning-course/schedule.html) places presentations in the final two weeks. The public pages reviewed do not settle the detailed final rubric, date, slide length, demonstration, submission format or AI-use disclosure. Check the instructor’s latest [ED announcements](https://edstem.org/us/courses/102787/) for these items. Private announcements were unavailable for this review. A separate homework rubric should not be applied to this project.

### Proposal checklist

| Team commitment | Evidence and follow-up | Assessment |
| --- | --- | --- |
| Question and scope | Detection, localization, small defects and time are covered in [the synthesis](synthesis/synthesis.pdf), pp. 2–8. All three methods cover Bottle, Tile and 13 additional categories. | Covered. Three methods, five scores, four map families. |
| Access and attribution | The [data guide](../data/README.md) gives the source, original license and authors. Page 7 credits the adapted examples and page 9 cites Bergmann et al. | Retain the credits in the report and slides. |
| Dataset checks and 80/20 split | The [audit](../outputs/audit/all.json) passed all 15 categories with 1,258 paired masks and no reported integrity issues. [Seed 42 and rounding per category](../data_tools/preparation.py) produced 2,903 fitting and 726 validation normals. The official test covers 467 normal and 1,258 defective images. | Covered. Exact duplicate checks within categories cannot rule out near duplicates or production shifts. |
| Normal-only fitting and comparable inputs | [CAE](../models/cae/train.py) and [VAE](../models/vae/vae_mvtec_all15_pipeline.ipynb) use normal fitting images. [PatchCore](../models/patchcore/patchcore.py) samples its bank from training patches. Models use the full 224 × 224 RGB frame. | Covered for MVTec fitting. Disclose ImageNet pretraining and method-specific processing. |
| Planned PatchCore software | The team implemented ResNet-18 features and nearest-neighbor distances directly in PyTorch. It uses random sampling, no local feature aggregation and a maximum interpolated map score. | Changed implementation. Use “custom PatchCore” throughout. No Anomalib result is available. |
| Holdout and calibration | Shared seed-42 splits and validation cutoffs are documented in the [protocol](experiment_protocol.md). The [CAE scoring notes](../models/cae/SCORING_TRANSFER.md) document that Bottle test errors motivated the adjusted rule. | Normal calibration is supported. The planned final-only use of the test set was not maintained for all choices. Treat results as exploratory. Replaying the same split cannot establish independent confirmation. |
| Quantitative evaluation and failure cases | [Image](../outputs/comparison/all15/image_metrics.csv) and [pixel](../outputs/comparison/all15/pixel_metrics.csv) AUROC, [defect types](../outputs/comparison/all15/by_defect.csv), [size bands](../outputs/comparison/all15/by_size.csv) and figure 5 show detection, misses and false alarms. | Covered. For masks below 0.1%, only 17 images across four categories contribute. PatchCore both alerted and hit the mask on 4/17. That joint count differs from recall. |
| Matched prediction time | The [T4 protocol](../outputs/benchmarks/t4-002/protocol.json) and [summary](../outputs/benchmarks/t4-002/overall.csv) cover all five configurations, 5,175 calls each, FP32 and batch one. | Covered. Three passes reuse the same 1,725 images. File loading and preprocessing are excluded. |
| Two CAE bottleneck sizes | [Bottle CAE width study](#bottle-cae-width-study) changed the number of latent values at fixed spatial dimensions. The earlier Carpet geometry pilot retained 3,136 values. | Completed on Bottle after the reviewed revision. Results are exploratory. |
| Feasibility and fallback | The proposal allowed a reduced Bottle-only scope and omission of the extra experiment under time or GPU constraints. The team in fact expanded to all categories. | The team also completed the paired Bottle experiment on CPU. |
| Roles and presentation | [Team responsibilities](../README.md) correspond to the four named members. The published PDF has nine pages, six figures and four tables. | Integrate the individual studies and record actual writing and speaking contributions. No shared slide deck was identified in the reviewed tree. |

**Which numbers to use.** The four exports have 2,451 predictions each. The five image scores yield 75 category rows and 8,625 test decisions. For the 60 category-map rows, the evaluator interpolates maps to native mask resolution and pools all pixels within category, including normals. The two VAE scores share the same map. Use pixel AUROC 85.29% and AP 26.45% in the main table. The VAE-only study at 224 × 224 gives 85.25% and 26.34%. Use the [joint benchmark](../outputs/benchmarks/t4-002/) with 10 warm-ups per job, transfers and scoring included. GPU figures are PyTorch peak allocation and host figures are process peak RSS.

**What can already be called an experiment.** In the [matched Carpet study](../models/cae/STRUCTURAL_LOSS_PILOT.md), training with L1 plus SSIM instead of L1 raised pixel AP from 0.01623 to 0.01873 while image AUROC fell from 0.30658 to 0.29535. The loss changed at fixed architecture. This is a separate loss comparison.

### Bottle CAE width study

Would stronger compression erase details of a normal rim and raise the false alarm rate? The [paired experiment](../notebooks/cae_bottleneck_bottle.ipynb) found two fewer false alarms with eight channels. Both networks raised 38 alerts across 83 bottles. The narrower one flagged two more defective bottles and two fewer healthy ones.

Both networks were trained from scratch on CPU using the same 167 normal images, seed 42, batch order, 224 × 224 RGB input, Adam at 0.001 and L1 loss. Halving the latent width at 14 × 14 reduced the latent count from 3,136 to 1,568 and the parameter count from 279,987 to 272,043. Only the projection and first decoder convolution changed. The [protocol](../outputs/bottle-width-demo/protocol.json) capped training at 100 epochs with patience 12.

Each model retained its lowest validation L1 checkpoint. The image score averaged the 502 largest channel-mean absolute errors. An alert required a score strictly above the 41st of 42 sorted normal validation scores. We used the same 42 images for checkpoint selection and calibration, then froze both cutoffs before scoring the test set.

| Width | Best epoch / total | Validation L1 | Cutoff | False alarms / 20 | Detected / 63 | Image AUROC | Pixel AUROC | Pixel AP |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| CAE-16 | 24 / 36 | 0.02572 | 0.24619 | 6 | 32 | 64.84% | 72.41% | 12.84% |
| CAE-8 | 37 / 49 | 0.02450 | 0.24441 | 4 | 34 | 68.49% | 74.64% | 13.88% |

The [paired decisions](../outputs/bottle-width-demo/paired_decisions.csv) agree on 79 images. CAE-8 avoided alerts on healthy bottles 013 and 019 and detected large break 013 and small break 009. Both missed 15 of 21 contamination cases. The [normal rim example](../outputs/bottle-width-demo/normal_rim.png) shows visible residuals along the rim even though both scores stayed below their cutoffs.

Each healthy bottle changes the observed false alarm rate by five percentage points. These [results](../outputs/bottle-width-demo/summary.csv) describe one seed on a previously inspected test category. They do not establish that narrowing a bottleneck generally improves detection. The retrained CAE-16 is the control for this pair. Keep the original five configurations and T4 timings unchanged.

The larger comparison needs no retraining to support its descriptive results. A new Anomalib run is warranted only if that particular implementation must be delivered or the team wants a separate replication. An independent confirmation would need unseen data or a genuinely untouched evaluation set. Neither running the existing code again nor changing thresholds after seeing test errors provides one.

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

- In the reviewed tree, Git tracks 17,199 paths including 33 notebooks. The four shared analysis notebooks, 11 CAE notebooks and VAE notebook have saved execution counts. No tracked notebook stores an error output. The 15 category notebooks and two Colab notebooks are source copies. Local visual outputs cover Bottle, Cable, Capsule, Carpet, Grid and Hazelnut. The saved dataset audit covers all 15.
- An ignored old copy of `data_preparation.ipynb` under `outputs/_local/local_notebook_runs` still points to the retired package. The [current notebook](../notebooks/data_preparation.ipynb) uses the shared loader and records all 15 splits. Use the tracked notebook.
- The four main exports contain 9,804 validation and test maps. The Bottle pilots add 250 maps and the subsequent width study adds another 250. The [comparison manifest](../outputs/comparison/all15/protocol.json) fingerprints the 15 split files, four prediction CSVs and four run descriptions. Those 23 hashes alone cannot certify every map or raw image.
- The original VAE handoff lacks some provenance fields requested in the protocol, including a Git revision. Preserve it unchanged. The separate checkpoint archive, training references and Drive paths are dependencies for inference replay. Reading the comparison requires none of those private assets.
- The [shared tests](../data_tools/test_compare.py) and [metric tests](../data_tools/test_evaluate.py) cover ranking, ties, native alignment, malformed rows, split coverage and protection of existing outputs. On 24 December 2026 Youssef ran both modules in the project environment. All nine tests passed in 0.354 s. Unit tests do not verify all model weights, full datasets or notebook execution.

### Before handoff

1. Completed on 24 December 2026. All nine shared unit tests passed.
2. Completed the VAE document correction, seven VAE checks and eight PatchCore checks. The published outputs remain unchanged.
3. Completed on 24 December 2026. The owner reran the evaluator from the frozen exports. All 23 input hashes and all six tables agreed.
4. Include the separate Bottle width study and its limitations. Finish the joint presentation, review the PDF and its attributions, then verify the exact GitHub link the instructor will receive.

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

The local repeat is in `outputs/_local/review-_gj3cj8v/comparison/`. The [original comparison](../outputs/comparison/all15/) remains the reporting source. This repeat predates the CAE split compatibility edits and does not exercise the legacy export tools.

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

The 20-page CAE report, 16-page VAE report and the original nine-page synthesis all rendered without blank pages. For the joint presentation, use the six figures from [the synthesis](synthesis/figures/). Keep the independent CAE and VAE experiments labeled with their original protocols.

On 25 December 2026 the [extended synthesis](synthesis/synthesis.pdf) grew to 35 pages with technical appendices for both autoencoders. We checked the frozen SSIM and coarse RGB results, all four laptop timing summaries, both VAE image AUROCs across 15 categories, paired Bottle decisions and pixel metrics by product group against the saved exports. The standalone LaTeX archive compiled independently with matching text on every page. Table 3 uses the same frozen decisions as Table 2.

## Training histories and cross-checks · 26 December 2026

Appendix D of the [report](synthesis/synthesis.pdf) shows the train and validation losses at the first minimum of validation loss. The [30 selections](synthesis/selected_losses.csv) match the saved CAE and VAE checkpoints. The [histories](synthesis/loss_history.csv) include 1,242 CAE epochs and 2,250 VAE epochs. Both CAE rules use identical checkpoint files for each category. The VAE scores share a fit. The PatchCore feature extractor is frozen.

- The main Bottle CAE reached validation L1 of 0.024478 at epoch 43 of 55. The independent CPU width experiment reached 0.025721 at epoch 24 for CAE-16 and 0.024500 at epoch 37 for CAE-8.
- On every VAE epoch, reconstruction plus weighted KL matched training loss within a relative error of 0.00000005. The largest first-epoch losses on Toothbrush and Leather include large KL contributions. Validation omits both KL and Sobel. A difference between the two curves alone cannot establish overfitting.
- Four precision fields are empty because no image triggered an alert. Both CAE rules on Carpet and CAE Reference on Grid and Toothbrush have zero recall and zero F1. Section 1.5 explains these cases.
- All 23 input hashes, 75 validation cutoffs, image rankings, 8,625 test decisions, 365 defect groups, 170 size groups and five macro rows agreed with the exports. The 60 saved pixel rows supplied the macro checks. The earlier full pixel recomputation remains the independent check on the maps.
- All 75 T4 records and their protocol passed digest checks. The 25,875 timed calls reproduced the five timing summaries. The standalone source archive rebuilt all 36 pages with matching text. No fitting, inference or threshold changes were needed.

## Revised report · 26 December 2026

The first review of the [72-page report](synthesis/revised/The-Invisible-Defect-Revised.pdf) produced two edits on 26 December. On PDF page 19, the pixel AP gap is 16.88 percentage points using the unrounded means. On page 69 the example joins the distance tensors with `torch.cat(distances)` before reshaping, as in [the implementation](../models/patchcore/patchcore.py). The original source PDF and the 36-page synthesis kept their previous hashes.

The original companion files were unavailable. The [independent implementation](synthesis/revised/study_analysis.py) reproduces Table 7 and redraws Figures 4 and 7 from the archived scores and mask fractions. Two executions produced the same [64-row CSV](synthesis/revised/paired-intervals.csv). The four macro differences and confidence limits match the report at two decimals. The intervals quantify sampling uncertainty for fixed scores within the 15 categories.

The review covered the rendered pages, 260 internal links and 45 project paths at their cited Git revisions. The 23 input hashes, split counts, 75 image AUROCs and cutoffs, 8,625 decisions, group summaries, paired counts, size groups, T4 table and all 365 detections by defect type agreed with the saved records. Appendix D matched the 30 selected losses and epochs at display precision. Pixel summaries use the saved category metrics. This review did not retrain models or rerun the GPU benchmark.

The 2,451 VAE and 2,451 PatchCore arrays were finite 224 × 224 float32 maps. All 15 bank digests matched. PatchCore scores agreed with the stored map maxima to within 0.0000001. The 125 Bottle pilot scores and arrays agreed with the main export. On Grid, Carpet and Tile the 312 maps reproduced Table 21 with 137 corner blocks, 60 edge strips and 115 interior maxima.

## Submission review · 27 December 2026

Figure 1 on PDF page 8 misplaced the test count under fitting. The corrected diagram shows 2,903 healthy fitting images, 726 healthy calibration images and 1,725 test images, consistent with Table 1. Page 22 now separates the 14-category image transfer check from the pixel changes across all 15 categories.

| Comparison | Gained detections | Lost detections | Net change |
| --- | ---: | ---: | ---: |
| Bottle, adjusted vs reference CAE | 24 | 1 | +23 |
| Hazelnut, adjusted vs raw VAE | 2 | 39 | −37 |
| Cable, adjusted vs raw VAE | 20 | 6 | +14 |

Pages 31–32 clarify input sampling and the dual scoring trade-off. Pages 44 and 49 distinguish a proposed explanation for Carpet from the measured peak criterion. Of 632 PatchCore detections, 529 had at least one native maximum inside the defect. Other tied maxima may fall outside. Pages 47, 65–66 and 71 distinguish refitting, replay, dependencies, training references and the separate checkpoint archive.

All 260 internal link destinations and 45 cited repository paths resolved in the final check. The supplement contains the script, intervals, two archived input tables, a README and dependency pins. Executing it from the extracted folder reproduced the CSV byte for byte and regenerated Figures 4 and 7. No live inference or training weights are bundled. The 72-page submission PDF including the epigraph on page 2 has SHA-256 `ccb4b259bd7a069c643e9d4d742ba81396e763a64ec9759a60cf32d1bd08c9f1`.

An anonymous Chrome session loaded the public repository, the demo, Bottle and Grid maps, and the results for 1,725 test images. Live browser inference reproduced the saved decisions for Bottle large break 013 (CAE-16 clear at 0.2360 and CAE-8 alert at 0.2542). Opening the normal Bottle 000 file produced two clear decisions at 0.2055 and 0.2084. These checks cover the browser workflow on two known samples. The [report guide](synthesis/README.md) includes alternative sources for three references that did not display in the private session.
