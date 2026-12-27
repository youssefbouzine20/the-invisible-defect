# The Invisible Defect project progress

Updated 27 December 2026

## Current status

### Delivery checklist · 27 December 2026

| Status | Evidence or remaining action |
| --- | --- |
| Public access | 27 December 2026 - Checked the [demo](https://youssefbzbz-invisible-defect-demo.static.hf.space/), the GitHub project and both Bottle inference paths in a private Chrome session. The [review](final_review.md) records the scores. The [report guide](synthesis/README.md) provides three alternate bibliography links. |
| Report epigraph | 27 December 2026 - Added Andrew Ng’s full sentence under the abstract on PDF page 2, with a link to the [IEEE Spectrum interview](https://spectrum.ieee.org/andrew-ng-data-centric-ai) (April 2022 issue, p. 50). Both 72-page copies match (SHA-256 prefix `ccb4b259`). The other 71 pages rendered identically. The previous copy is in `outputs/_local/report-council-20261227/epigraph/before-quote.pdf`. |
| Code package ready | 27 December 2026 - The submission folder also contains `The-Invisible-Defect-Project.zip` (8,162,483 bytes). Its 360 entries include 67 Python files, 34 notebooks, 41 CSV tables and a checksum manifest. Checked the Python and JavaScript syntax and parsed all 227 notebook code cells without executing them. The extracted project reproduced 75 image AUROCs, all 64 interval rows byte for byte and both study figures. The archive includes the analysis supplement. Large data, trained weights, maps and slides remain separate. |
| Ready for submission | 27 December 2026 - [Final review](final_review.md) confirmed the 72-page report and a standalone supplement in `outputs/_local/report-council-20261227/submission/`. Figure 1 now shows 2,903 fitting, 726 calibration and 1,725 test images. Paired gains and losses, pixel comparisons, tied peaks and replay instructions were clarified. The extracted ZIP reproduced all 64 intervals byte for byte. Delivery to the instructor remains pending. |
| Revised report | 26 December 2026 - The [72-page publication copy](synthesis/revised/The-Invisible-Defect-Revised.pdf) corrects rounding on PDF p. 19 and concatenates PatchCore distance chunks on p. 69. The original PDF and 36-page synthesis are unchanged. Rebuilt the [analysis script](synthesis/revised/study_analysis.py) and [64 paired intervals](synthesis/revised/paired-intervals.csv) referenced on p. 71. The [review](final_review.md) covers 75 cutoffs, 8,625 decisions, 365 defect counts and all four Table 7 intervals. |
| Complete | [Data inventory](../outputs/audit/all.json) passed all 15 categories with 1,258 mask pairs and zero integrity issues. The shared splits cover 2,903 training, 726 validation and 1,725 test images. |
| Complete | The four primary exports each contain 2,451 predictions and maps. The [comparison](../notebooks/all15_comparison.ipynb) covers five scores, four map families and 8,625 test decisions. Both VAE scores use the same map. |
| Verified previously | The owner reported 28 passing tests. The [comparison repeat](final_review.md) matched all 23 input hashes and six output tables. These checks predate the separate Bottle width study. |
| Complete | [T4 timing](../outputs/benchmarks/t4-002/overall.csv) covers 75 jobs and 25,875 calls. The validation replay agreed on 3,592 of 3,630 decisions. The 38 differences involved exact cutoff ties. |
| Published | The [Bottle width comparison](final_review.md#bottle-cae-width-study) used a fresh CPU pair. All 270 extracted files matched the ZIP. On 83 images, CAE-8 corrected four decisions. Keep this result separate from the main study. |
| Branch names | 26 December 2026 - Use `main` for the default branch, `integration` for the shared work and `mvtec-data` for the dataset branch. Before renaming, the two release branches matched at [cef3613](https://github.com/youssefbouzine20/the-invisible-defect/commit/cef361322367e6389a7063796b844846119a0e20). The local dataset tip `5cc8fc6` included four commits beyond the remote tip `1019bfc`, all already on `main`. A verified local Git bundle preserves the original branches and stash. |
| Final report | 26 December 2026 - The [36-page report](synthesis/synthesis.pdf) expands the [published nine-page version](https://github.com/youssefbouzine20/the-invisible-defect/blob/afb9ab4/docs/synthesis/synthesis.pdf). Sections 8-12 cover the CAE pilots, VAE thresholds, normal scores, PatchCore borders and Bottle widths. The 21 figures and 26 numbered tables include a new normal-score plot and an appendix of all 75 operating points. |
| Release check | 25 December 2026 - Both local branches and both GitHub heads matched at [afb9ab4](https://github.com/youssefbouzine20/the-invisible-defect/commit/afb9ab4) before the report update. The [source](synthesis/synthesis.tex), [generated tables](synthesis/category_rows.tex), logo and 21 figures support a standalone build. Git treats the report PDFs as binary to preserve byte offsets on Windows. The archived nine-page version remains available at that revision. |
| Technical appendices | 25 December 2026 - Appendix B (PDF pp. 28–31) traces the CAE pilots, paired intervals, dual-output checks and 60 laptop jobs. Structural scoring improved three textures but reduced mean pixel AP from 10.60% to 9.78% relative to adjustment. Appendix C (PDF pp. 32–34) pairs the VAE Bottle decisions, compares two mask grids and separates timing protocols. Adjustment gained nine detections and lost three. The full studies are linked in Appendix E. |
| Report review | 25 December 2026 - Reviewed the proposal, methods and readability. Section 4.1 compares fixed decisions on identical images. PatchCore alone found 303 and VAE Adjusted alone found 85 within that pair. All five rules missed 481 defects. Section 12 addresses the initial width hypothesis and Section 14 checks sensitivity to omitting one category. Reproduce with `python docs/synthesis/diagnostics.py`. |
| Training histories | 26 December 2026 - [Appendix D](synthesis/synthesis.pdf) on PDF page 35 plots 60 curves across 15 categories. All [30 best epochs](synthesis/selected_losses.csv) match the original checkpoints. The [3,492 records](synthesis/loss_history.csv) separate the main fits from the CPU Bottle study. Section 1.5 explains four cases of undefined precision. |
| Report checks | 26 December 2026 - Matched all 8,625 test decisions to the original thresholds and counts. The two VAE raw Bottle cutoffs give 53/63 and 52/63 detections. Grid has zero joint PatchCore alerts and peak hits among 57 defects. The 24-file source ZIP in `outputs/_local/The-Invisible-Defect-Extended-LaTeX.zip` compiled independently and matched the PDF text on all 36 pages. No model, split, score, cutoff or slide changed. |
| Available locally | 24 December 2026 — [Offline website](../app/README.md) via `python app/server.py`. Inspection loads 1,725 test images and five saved scores per image. Results uses the 15-category comparison and recorded T4 timings. Desktop and mobile previews covered Bottle, Grid, Metal nut and the Screw results view. |
| Verified on one image | On 2026-12-24, the owner ran Bottle lab on CPU with Python 3.13.7, PyTorch 2.16.0+cpu, NumPy 2.5.5 and Pillow 13.0.0. On `bottle/test/broken_large/013.png`, CAE-16 missed the defect (0.2360 below 0.2462) and CAE-8 flagged it (0.2542 above 0.2444). Both decisions and scores at four decimals matched the [saved pair](../outputs/bottle-width-demo/paired_decisions.csv). |
| Defense materials | The [speaker guide](presentation/README.md) pairs the 13 slides with a proposed ten-minute schedule and a five-minute alternative. Large break 013 shows a miss by CAE-16 and an alert by CAE-8. The release includes the local viewer and static site source. |
| Published | On 25 December 2026, the atomic push of [b83898e](https://github.com/youssefbouzine20/the-invisible-defect/commit/b83898e93b66f9443914019a34643036130e48ae) added the website and defense materials. Both local branches and both GitHub heads matched. The [hosted demo](https://youssefbzbz-invisible-defect-demo.static.hf.space/) returned HTTP 200. The separate VAE checkpoints and local archives remain outside Git. |
| Deferred | Confirm the submission format, time limit and any other instructor requirements when presentation work resumes. Rehearse the handoffs, projection and offline fallback with the team. |
| Published | On 24 December, `git ls-remote` confirmed [eaebaae](https://github.com/youssefbouzine20/the-invisible-defect/commit/eaebaae2a5f2a0a7088cba0b4d4e30e0f95490ea) on both `main` and the integration branch after the atomic push. After a local fast-forward, `git branch -vv` showed both local branches at the same commit. |

We evaluated all 15 categories of MVTec AD from the saved CAE, VAE and custom PatchCore exports. [Open the comparison](../notebooks/all15_comparison.ipynb) · [See the protocol](experiment_protocol.md)

| Date | Milestone | Evidence |
| --- | --- | --- |
| 20 December | Bottle pilot | [Four configurations](../notebooks/model_comparison.ipynb) on 83 test bottles |
| 21 December | CAE and PatchCore | [Calibration and localization](../notebooks/cae_vs_patchcore.ipynb) on 1,725 test images |
| 23 December | Full comparison | [Five scores](../outputs/comparison/all15/macro.csv), [four map families](../outputs/comparison/all15/pixel_metrics.csv) and [8,625 decisions](../outputs/comparison/all15/per_image.csv) |
| 23 December | Repository handoff | Included [2,451 VAE maps and two metadata files](../outputs/vae/run-all15/), [both audit reports](../outputs/audit/), the [evaluator](../data_tools/compare.py) and [checks](../data_tools/test_compare.py). The earlier pilots are preserved. |
| 24 December | Matched T4 benchmark | [75 category runs](../outputs/benchmarks/t4-002/by_category.csv) and [five pooled summaries](../outputs/benchmarks/t4-002/overall.csv) across 25,875 calls |

**23 December 2026 · Comparison coverage.** The [per-image table](../outputs/comparison/all15/per_image.csv) contains the same 1,725 distinct test IDs for each configuration. In the [category results](../outputs/comparison/all15/image_metrics.csv), custom PatchCore led image AUROC on 10 categories, VAE Adjusted on Cable, Grid, Toothbrush and Transistor, and CAE Adjusted on Screw. These are descriptive rankings. Both VAE scores use the same pixel map.

### Scientific synthesis - 24 December 2026

The [extended report](synthesis/synthesis.pdf), [LaTeX source](synthesis/synthesis.tex) and [supporting notes](synthesis/README.md) combine the five image scores, four map families and t4-002 timing study. Six [figure pairs](synthesis/figures/) are available in PDF and PNG. To recreate the figures from the repository root, run `python docs/synthesis/figures.py` in the project environment.

The report separates mean category recall (54.43% for custom PatchCore) from pooled recall (632/1,258, or 50.24%). Among the 632 detections, 529 had at least one maximum inside the annotation. Across 17 images with less than 0.1% mask area, four met both conditions. Treat these joint counts as descriptive. Five image configurations share four map families. The VAE-only report uses resized masks, while the joint results use native masks. The Carpet geometry pilot and coarse-map results remain supplementary.

### Final review — 24 December 2026

[Review findings and evidence](final_review.md) cover the proposal, saved results, model handoffs, reports, notebooks and GitHub. The five macro rows and timing summaries agree with the saved category results and 25,875 recorded durations. At the shared cutoff of 0.46558, VAE Raw missed 9 contamination cases and 2 small breaks on Bottle. The ten lowest-scoring misses include 8 contamination cases. The [revised VAE report](../models/vae/REPORT_VAE.pdf) now distinguishes those denominators.

The initial review identified unsafe repeat commands and a CAE split line-ending mismatch. Local changes are listed below. The original model weights, exported predictions, thresholds, timings and comparison tables remain unchanged. At review time GitHub integration was at abf55a8, 11 commits ahead of main. The new synthesis was local. The Bottle width study was still pending at that review.

**24 December 2026 — Saved prediction reconciliation.** All 75 validation cutoffs and 8,625 test decisions match the four exported prediction tables. Pairwise AUROC and precision at positive scores agree with the image metrics within 1e-15. The 365 defect rows and 170 size rows agree with the individual decisions. Five CAE test scores are close to their cutoff relative to the largest validation replay difference. No fresh GPU inference was performed. See [the review](final_review.md#independent-reading-of-the-saved-predictions). The shared evaluator, tests, splits, environment pins and comparison inputs have no tracked differences between 402f258 and abf55a8. The previous nine-test pass is historical evidence.

## Next steps

See the delivery checklist above for current priorities. The dated entries below record each step as it happened.

- [x] 26 December 2026 - Ran `python docs/synthesis/revised/study_analysis.py` twice with NumPy 2.3.3. Both CSVs matched byte for byte. PatchCore minus VAE Adjusted reached +8.23 image AUROC points [5.49, 11.07] across 5,000 paired resamples, seed 42.
- [x] 27 December 2026 - Checked the final PDF and analysis supplement together. No changes to training, thresholds, maps or reported test decisions.
- [x] 27 December 2026 - Checked 17,507 project entries by file type. Verified the project ZIP after extraction and retained the original notebook outputs in the workspace.
- [x] 27 December 2026 - Prepared both report editions, analysis code and supporting tables for the synchronized `main` and `integration` release. The submission PDF matches the revised report byte for byte.
- [ ] For code delivery, send `The-Invisible-Defect.pdf` and `The-Invisible-Defect-Project.zip` from the submission folder. The smaller supplement is an alternative for analysis alone. Only the shorter edition has a LaTeX source in this repository.

- [x] 26 December 2026 - Checked the [training appendix and result summaries](final_review.md#training-histories-and-cross-checks--26-december-2026) against the stored histories, 23 input hashes, 75 operating points and 75 T4 jobs. Rebuild Figure 21 with `python docs/synthesis/convergence.py`.
- [x] 24 December 2026 - The six shared dependency versions in the local .venv match requirements.txt.
- [x] 24 December 2026 — Youssef ran `python -m unittest -v data_tools.test_evaluate data_tools.test_compare` on the integration branch. All 9 tests passed in 0.354 s. This covers the evaluator on controlled inputs.
- [x] 24 December 2026 — Reconciled the [VAE report](../models/vae/REPORT_VAE.md) and its PDF builder. Reviewed all 16 rendered pages. The standalone pixel AUROC and AP at 224 × 224 are 85.25% and 26.34%. The shared native-mask results in Table 5 are 85.29% and 26.45%.
- [x] 24 December 2026 — Youssef ran `python -m data_tools.verify_comparison`. All 23 input hashes agreed. The new evaluation in `outputs/_local/review-_gj3cj8v/comparison/` read 9,804 maps. All six tables agreed, covering 75 image rows, 60 pixel rows, 5 macro rows, 8,625 decisions, 365 defect groups and 170 size groups. The original results remain unchanged.
- [x] 24 December 2026 — Youssef ran `python -m unittest -v models.cae.test_split_manifest`. All 4 tests passed in 0.079 s. Both archived CAE runs match all 15 shared manifests. The [checker](../models/cae/split_manifest.py) accepts uniform LF or CRLF and rejects changed contents, ordering and irregular endings.
- [x] 24 December 2026 — Updated the [VAE repeat guide](../models/vae/README.md), CLI and notebook sources. New runs use fresh destinations and require the shared inputs. All 124 cells retain original outputs and metadata. Python syntax was reviewed without running training, exports or notebook cells.
- [x] 24 December 2026 — Youssef confirmed 7/7 tests passed with `python -m unittest -v models.vae.test_handoff`. These CPU checks cover destinations, category names, required inputs and split coverage. The revised training and notebook sources have not been executed.
- [x] 24 December 2026 — Reviewed both [PatchCore runs](../models/patchcore/README.md). The manifests record the same Bottle bank digest, 130,928 fitting patches and 13,093 retained. The [fixed-threshold results](../outputs/comparison/all15/image_metrics.csv) show 60/63 detections on Bottle and 4/57 on Grid. Future exports reserve a fresh directory for the whole invocation. No original outputs, score functions, thresholds or benchmark records changed.
- [x] 24 December 2026 — Youssef confirmed all 8 tests passed with `python -m unittest -v models.patchcore.test_handoff`. Both archived runs passed the map, score and memory bank checks. The 125 Bottle pairs agreed. The write tests used temporary folders. This check used existing predictions and ran no new inference.
- [x] 24 December 2026 — Reviewed all 47 staged paths on the integration branch at `abf55a8`. There were 25 additions, 22 modifications and no deletions. Before this log entry, 38 files matched the local backup byte for byte and nine CAE text files differed only in line endings. `git diff --cached --check` reported no issues. No dataset, split or frozen export was staged.
- [x] 24 December 2026 — Confirmed the [reviewed version on GitHub](https://github.com/youssefbouzine20/the-invisible-defect/commit/0819edfed47904d0da08044f2c6e53ccb53155b5). The local and remote integration branches both pointed to `0819edf`. The default branch at `fc98789` was an ancestor, 12 commits behind. The comparison showed no deleted files and no changes to raw images or shared splits. The [report at this revision](https://github.com/youssefbouzine20/the-invisible-defect/blob/0819edfed47904d0da08044f2c6e53ccb53155b5/docs/synthesis/synthesis.pdf) remains available independently of the default branch.
- [x] 24 December 2026 — Verified the [published revision](https://github.com/youssefbouzine20/the-invisible-defect/tree/06aec6a457547b7ed3ca7b4b3230003dcca4fadc) on both GitHub branches. The local branches also reached `06aec6a`.
- [x] 24 December 2026 — Compared the approved public summary, team YAML, course pages and saved evidence in the [proposal review](final_review.md#2-evidence-against-the-approved-plan). The main comparison is ready for writing. State the custom PatchCore implementation and exploratory use of the test set. Both Carpet bottlenecks contain 3,136 values, so their shape comparison does not answer the planned capacity question.

- [x] Verify the full export, category splits, cutoffs, and saved figures. Review Grid, Leather and Hazelnut at fixed thresholds.
- [x] 23 December 2026 — Prepared the [common inference module](../data_tools/inference.py) and [Colab validation notebook](../notebooks/common_inference.ipynb) locally. Static checks are complete.
- [x] Replayed CAE and custom PatchCore on all validation images. Decision differences were confined to exact saved ties.
- [x] 23 December 2026 — Received 15 VAE checkpoints and their training histories. Verified the local copies and compared one normal validation sample per category with the original export.
- [x] Rebuilt VAE references from normal training IDs and replayed both scores on all validation images.
- [x] 23 December 2026 — Prepared the isolated benchmark and checked the local inputs.
- [x] Measure batch-one latency and memory on matched hardware using the [benchmark protocol](experiment_protocol.md#runtime-and-memory). Keep model loading and file access outside the timing window.
- [x] Verify the t4-002 summary export and review latency and memory across all five configurations.
- [x] Import and verify the t4-002 benchmark archive locally.
- [x] 24 December 2026 - Reviewed the 86 staged paths. All 78 benchmark files matched the ZIP byte for byte and the two Python modules matched the run protocol. Aligned the local benchmark notebook defaults with the completed run, `t4-002`.
- [x] 24 December 2026 - Verified [commit abf55a8](https://github.com/youssefbouzine20/the-invisible-defect/commit/abf55a8b86fddd45db4c7f7bcbc74b061c179eda) on the live integration branch. The commit includes the updated notebooks and all 78 benchmark files. At verification, the default branch `main` was 11 commits behind at `fc98789`.
- [x] Prepared and visually reviewed the joint results, figures, example decisions and limitations.
- [x] 24 December 2026 — Compiled and visually reviewed the A4 LaTeX report with the ENSA Tétouan logo, four authors and course instructor. The six original figures and underlying results are unchanged. Rebuild with `cd docs/synthesis && tectonic synthesis.tex`.
- [x] 24 December 2026 — Prepared the [Bottle width study](../notebooks/cae_bottleneck_bottle.ipynb) locally against revision `06aec6a`. Notebook schema and syntax of all 11 code cells checked. No training or evaluation has run. The notebook uses a fresh Drive folder and leaves the five published configurations unchanged.
- [x] 24 December 2026 — [Bottle width study](../notebooks/cae_bottleneck_bottle.ipynb) section 1 passed in Colab after enabling CPU fallback. Youssef reported PyTorch `2.14.1+cpu`, one PyTorch thread and 107.61 GiB free. Both fits are configured for CPU. Training has not started.
- [x] 24 December 2026 — Bottle section 2 passed in Colab. Revision `06aec6a457547b7ed3ca7b4b3230003dcca4fadc` supplied 209 normal images without test images or masks. The split matched `git show 06aec6a:splits/bottle.json | sha256sum` (`9cc92c5eb791fddad01f1f45fd462947992ea2d729c5407863cd42d2673041a3`).
- [x] 24 December 2026 — Bottle section 3 passed in Colab. The split contains 167 training and 42 validation normals with zero shared IDs. Drive mounted and a new run folder was reserved. Seed 42, 100 epochs maximum, batch size 16, learning rate 0.001 and patience 12 confirmed. No weights have been saved yet.
- [x] 24 December 2026 — Bottle section 4 passed in Colab. CAE-16 has 3,136 latent values and 279,987 parameters. CAE-8 has 1,568 latent values and 272,043 parameters. All shared initial tensors matched.
- [x] 24 December 2026 — The interrupted Bottle fit has no recoverable checkpoint in the owner’s check. The original Drive folder contained zero archives, the previous session was inactive and no matching local files were listed. No model completion or result is established.
- [x] 24 December 2026 — Updated the [Bottle notebook](../notebooks/cae_bottleneck_bottle.ipynb) locally. Sections 5A and 5B support two rotating recovery slots per width with model, Adam, batch order, RNG, best weights and losses. Schema and syntax checked only. Colab writes and restoration still need validation.
- [x] 24 December 2026 — After the interruption, section 1 again reported PyTorch `2.14.1+cpu`, one CPU thread and 107.61 GiB free. This output alone cannot identify the notebook version.
- [x] 24 December 2026 — Bottle restart section 2 matched the original revision `06aec6a` and split digest `9cc92c5eb791fddad01f1f45fd462947992ea2d729c5407863cd42d2673041a3`. Colab reported 209 normal images and no test images or masks.
- [x] 24 December 2026 — Bottle restart section 3 reported `Recovery enabled | new run` on Drive, 167 training normals and 42 validation normals with zero overlap. Confirmed seed 42, 100 epochs maximum, batch size 16, Adam learning rate 0.001 and patience 12. No epoch checkpoint has been verified yet.
- [x] 24 December 2026 — Bottle restart section 4 confirmed 3,136 latent values and 279,987 parameters for CAE-16, and 1,568 values and 272,043 parameters for CAE-8. Shared initial tensors matched.
- [x] 24 December 2026 — Section 5A reported zero verified epochs for each Bottle width on the fresh run. No checkpoint has been saved or restored yet.
- [x] 24 December 2026 — Bottle section 5B completed on CPU. The Colab log reports all 85 epochs and both frozen ZIPs verified on Drive before test access. CAE-16 selected epoch 24 of 36 (validation L1 0.02572, cutoff 0.24618904). CAE-8 selected epoch 37 of 49 (validation L1 0.02450, cutoff 0.24441138). Both stopped after 12 epochs without improvement. Printed epoch times total 1,022.2 and 1,383.4 seconds respectively, excluding transfers. Values are rounded for display. Use the saved cutoffs for evaluation.
- [x] 24 December 2026 — Bottle section 6 validation table and plots agreed with the two best epochs and rounded cutoffs from section 5B. CAE-16 vs CAE-8 on 42 normal bottles gave best L1 0.025721 vs 0.024500, median score 0.210384 vs 0.206628, P90 0.243326 vs 0.234509. The 4.75% lower validation L1 for CAE-8 does not establish fewer false alarms. The same images served for epoch selection and calibration.
- [x] 24 December 2026 — Bottle section 7 completed both reports on the same 83 test images (20 normal, 63 defective). Colab confirmed both thresholds matched their frozen validation values. The comparison of decisions is pending.
- [x] 24 December 2026 — Bottle section 8, paired raw-score follow-up. CAE-16 vs CAE-8 gave 6 vs 4 false alarms out of 20, 32 vs 34 detections out of 63 and F1 0.63366 vs 0.67327. Both flagged 38 images. They agreed on 79/83 decisions. CAE-8 corrected two normal alerts and detected one extra large and one extra small break. Both found 6/21 contaminations. Reported image AUROC 0.64841 vs 0.68492, image AP 0.88240 vs 0.89813, native pixel AUROC 0.72413 vs 0.74643 and pixel AP 0.12840 vs 0.13885. Counts and F1 agree with the paired table. One seed on a previously inspected test category limits generalization. Keep separate from the original five-score comparison.
- [x] 24 December 2026 — Bottle section 9 showed two correct no-alert decisions on `bottle/test/good/000.png`. CAE-16 scored 0.2055 below 0.2462 and CAE-8 scored 0.2084 below 0.2444 (rounded). Both maps showed residuals along the normal rim. Colab reported the final ZIP verified on Drive with SHA-256 `a1307e690a3a37f2e656fa051a2d468bc1b7c9151a65d8455dd02473b9f97fe4`.
- [x] 24 December 2026 — Local Bottle ZIP matched the Drive SHA-256. All 270 unique entries passed ZIP integrity checks. Both weight and metadata hashes matched. Each set of 125 prediction IDs and map paths matched the shared validation/test IDs. Rank-41 cutoffs reproduced all paired decisions. CAE-8 corrected false alarms on `good/013` and `good/019` and detected additional breaks on `broken_large/013` and `broken_small/009`. No model replay was performed.
- [x] 24 December 2026 — Extracted the [Bottle pair](../outputs/bottle-width-demo/) locally. All 270 paths and file contents matched the verified ZIP, with no missing or extra files. Updated the review and prepared the folder for Git with byte-preserving attributes.
- [x] 24 December 2026 — 275 staged paths were reviewed, including 270 Bottle files, the notebook, two guides and two Git rules. The staged whitespace check passed with CR at EOL. No indexed file was missing. After the guide and report updates, the final review covered 281 paths (273 added, 8 modified). All 270 staged Bottle files matched the ZIP.
- [x] 24 December 2026 — Grouped five local directories and one ZIP (27 files) under `outputs/_local/`. The local move log records the original paths. Seven project notebooks remain directly in `notebooks/` and 15 audits in `notebooks/categories/`. Contents and modification times matched for the archived files and five restored notebooks. The Git index was preserved.
- [x] 24 December 2026 — Added a [notebook guide](../README.md#notebook-guide), [demo instructions](../app/README.md) and [presentation outline](presentation/README.md). Rebuilt the LaTeX report with the Bottle findings in section 8.1. Visually reviewed all nine pages. Extracted text matched the previous PDF through page 8.
- [x] 24 December 2026 - Published the reviewed Bottle study, report and guides to both GitHub branches at `eaebaae`.
- [x] 24 December 2026 — Prepared the local viewer. The Grid broken 000 preview showed a PatchCore miss with its peak outside the mask. Normal images disable the mask control. No exports or cutoffs changed.
- [x] 2026-12-24 - Compared the local viewer response at `/study` with the saved CSVs. All 8,625 main decisions and 166 paired Bottle decisions matched their scores and cutoffs. All 720 quality and timing values matched across category and overall views. This checks the data sent to the browser. Visual alignment of every map and live inference remain unverified.
- **24 December 2026 - Experiments closed.** Keep the published results and cutoffs fixed. The optional normal Bottle 001 upload and further training or robustness tests are out of scope.
- [x] 24 December 2026 - The owner uploaded the [external amber bottle photo](https://i.ebayimg.com/images/g/~9oAAOSws3ph-g50/s-l1200.jpg) via **Open image**. CAE-16 scored 0.6424 (cutoff 0.2462) and CAE-8 scored 0.6368 (cutoff 0.2444). Both flagged it. Bright CAE-16 responses coincide with reflections on the sides and rim. The photo has no verified label or mask, so neither correctness nor the cause of the alerts is established. Excluded from MVTec metrics.
- **24 December 2026 - Set aside.** The owner declined the four synthetic Bottle variants as a robustness test. No scores were recorded for them.
- [x] 24 December 2026 - Reviewed the training pipelines. The [primary CAE](../models/cae/train.py) and Bottle width pair used deterministic preprocessing with shuffled batches. The [VAE loader](../models/vae/dataset.py) and [run metadata](../outputs/vae/run-all15/run.json) specify training-only affine and brightness/contrast jitter. [PatchCore](../models/patchcore/patchcore.py) used a frozen feature extractor and a random patch subset without image augmentation. Shared splits support comparison of complete pipelines. The study does not isolate the effect of augmentation or architecture.
- [x] 24 December 2026 - The owner created the public [Static Space](https://huggingface.co/spaces/YoussefBZBZ/the-invisible-defect). The screenshot showed the default welcome page. Prepared a separate [static build](../space/BUILD.md) under `outputs/_local/hf-space/` (1,916,317,515 bytes). It contains 1,725 original PNGs, 1,258 mask overlays, 15 thumbnails and 7,066 maps in 1,725 sheets. The local viewer's five file hashes are unchanged.
- [x] 24 December 2026 - Exported both frozen Bottle checkpoints with their top-502 residual scores and 224 x 224 maps to ONNX. The static preview at port 8766 displayed archived inspection and Bottle lab views. The working Python site remains separate at port 8765.
- [x] 24 December 2026 - The static preview screenshot shows the live result control and the paired table for 83 bottles. Both rows match [summary.csv](../outputs/bottle-width-demo/summary.csv) at display precision, including 6 vs 4 false alarms and 32 vs 34 detections for CAE-16 vs CAE-8. The table is independent of the live scores.
- [x] 24 December 2026 - The owner confirmed that live browser scores on Bottle large break 013 match [paired_decisions.csv](../outputs/bottle-width-demo/paired_decisions.csv) at four decimals. CAE-16 0.2360 (Clear), CAE-8 0.2542 (Alert). This checks one image in the local static preview.
- [x] 24 December 2026 - Owner confirmed the Space account with `hf auth whoami`. Prepared [the uploader](../space/publish.py) for the existing public Static Space. The local release has 4,737 files (1,916,317,515 bytes).
- [x] 24 December 2026 - The original upload stopped at batch 16/42 with HTTP 403 (Space storage limit 1 GB). The public API reported 997,471,031 bytes used and 1,057 originals present at `9272244`. The viewer had not been published.
- [x] 24 December 2026 - Adapted [publish.py](../space/publish.py) to send about 241 MB across 3,012 files. All 1,725 original paths were present in the public GitHub tree at `eaebaae`. A HEAD request for Bottle large break 013 returned HTTP 200 with image/png and cross-origin access. No change to the offline export or original Space.
- [x] 24 December 2026 - The public Hub API confirmed [invisible-defect-demo](https://huggingface.co/spaces/YoussefBZBZ/invisible-defect-demo) is a running Static Space. Revision `0064d8d` has four starter files and matches the target in `space/publish.py`. The demo is not published yet.
- [x] 24 December 2026 - Owner confirmed successful fine-grained CLI login and the expected account via `hf auth whoami`.
- [x] 24 December 2026 - Published the [public demo](https://youssefbzbz-invisible-defect-demo.static.hf.space/). The owner completed 16/16 batches and the uploader verified all 3,012 release files at `0111ce650085`. The Hugging Face API confirmed the same revision and RUNNING status. The homepage, site.js, study.json, both runtime modules and WebAssembly returned HTTP 200 with the expected content types.
- [x] 24 December 2026 - Verified the [hosted Bottle lab](https://youssefbzbz-invisible-defect-demo.static.hf.space/#lab) in an isolated Edge 159 browser. Run both on CPU on Large break 013 gave CAE-16 0.2360 (Clear, missed) and CAE-8 0.2542 (Alert, detected). Show saved sample restored the saved view. Replayed all 83 original test PNGs via the hosted file input. All 166 decisions and four-decimal scores matched paired_decisions.csv. Maximum absolute score differences were 3.58e-7 for CAE-16 and 2.38e-7 for CAE-8. No photo upload was observed. Local evidence: `outputs/_local/hosted-review-0111ce6/live-file-replay.csv` and screenshots.
- [x] 24 December 2026 - The hosted study.json matched the local export byte for byte. Compared 8,625 saved score/threshold/decision records, 720 results table values and four category matrices with evaluation and T4 CSVs. No differences at display precision. Loaded one defective image, mask and map per category, all 15 thumbnails, and checked map selection, overlays, zoom and split view. Inspected all three views at 390 px in Edge. This was a simulated mobile viewport. ONNX Runtime logged an unknown CPU vendor warning and completed inference.
- [ ] Before the presentation, open Bottle lab and run the first inference on the presentation device to cache the runtime and model downloads. Keep the local export as a fallback for network issues.
- [x] 24 December 2026 - Prepared the [defense slides](presentation/The-Invisible-Defect.pptx), [speaker guide](presentation/README.md) and [21 rehearsal questions](presentation/questions.md). Package and layout checks passed on all 13 slides. Each slide has speaker notes. The QR code decoded from slide 11 leads to [Bottle lab](https://youssefbzbz-invisible-defect-demo.static.hf.space/#lab).
- [ ] Rehearse the live and offline demo on the presentation computer and check the QR code on a phone from the back of the room.

### Proposal review after publication — 24 December 2026

The 15-category study covers detection, localization, defect size and matched inference time. In the report, distinguish the three methods from the five scoring configurations and four map families. Describe the custom ResNet-18 PatchCore implementation and its random 10% bank, since the proposal named Anomalib. The [Bottle width study](final_review.md#bottle-cae-width-study) is a separate exploratory experiment. The Carpet pilot changed geometry at a fixed latent count. Some score variants followed test inspection, so describe those results as exploratory.

The local joint report covers the speed and detection trade-off. Use Grid to separate ranking from threshold decisions. Limit claims about the smallest masks to the [17 observed images](../outputs/comparison/all15/by_size.csv) across four categories. Preserve the held-out test scores and thresholds.

### GPU benchmark preparation — 23 December 2026

Youssef reported a Tesla T4 with 14.56 GiB GPU memory, CUDA 13.0, 12.67 GiB system RAM and 92.6 GiB free disk. Python 3.13.18, PyTorch 2.14.1+cu130, torchvision 0.29.1+cu130 and NumPy 2.4.6 match the validation environment.

Prepared the [Colab notebook](../notebooks/gpu_benchmark.ipynb) and [isolated worker](../data_tools/benchmark.py). Static checks covered seven code cells, both local module digests, 23 protocol input hashes and the file inventory at `7f1aede` (3,629 normal training-pool images, 1,725 test inputs and no masks). The first GPU measurements are reported in section 5 below.

The planned study uses 75 fresh workers at batch one in FP32. Each checks ten validation scores before three timed passes over the category's test inputs. The latency window includes transfers and score and map computation. Peak worker RSS includes setup and prepared inputs. Peak GPU allocation uses PyTorch counters after warm-up. Frozen cutoffs remain unchanged. Each completed job has a separate Drive record. Keep measurements from different machines in separate runs.

**2026-12-23 · Benchmark section 1.** The reported Colab session confirmed a Tesla T4, CUDA 13.0, PyTorch 2.14.1+cu130 and 112.51 GiB free disk. Drive mounted and the reference arrays and validation tables passed checksum verification for all 15 categories. The VAE ZIP was present (844,221,337 bytes). Its full digest check is in section 4.

**2026-12-23 · Benchmark section 2.** The reported Colab checkout at `7f1aede` matched all six counts. It included 15 splits, 3,629 normal images for training and validation, 1,725 test images, 15 PatchCore banks, 15 CAE checkpoints and 15 CAE references. Both local Python modules match the section 3 checksums.

**2026-12-23 · Benchmark section 3.** Colab loaded both verified modules and reported CAE Reference, CAE Adjusted, VAE Raw, VAE Adjusted and PatchCore with 75 frozen cutoffs across 15 categories.

**2026-12-23 · Benchmark section 4.** Colab verified the checkpoint archive and the CAE weights, references, VAE weights and PatchCore banks for all 15 categories. The Drive run `benchmarks/t4-001` started with 0/75 completed jobs.

**2026-12-23 · Benchmark section 5, Bottle.** Colab reported five jobs saved in `t4-001`. Each worker passed its warm-up score checks and measured 83 images three times, for 1,245 calls in total. The maximum absolute warm-up score difference reported for CAE Adjusted was 0.00201.

| Configuration | Median ms | P95 ms | Images/s | Peak GPU MiB | Peak worker RSS MiB |
| --- | ---: | ---: | ---: | ---: | ---: |
| CAE Reference | 2.44445 | 2.64118 | 437.64 | 10.93 | 1298.19 |
| CAE Adjusted | 6.02806 | 7.27277 | 196.80 | 10.93 | 1304.89 |
| VAE Raw | 9.70086 | 12.77808 | 106.24 | 74.50 | 1508.87 |
| VAE Adjusted | 7.08706 | 10.37444 | 133.61 | 74.50 | 1496.54 |
| Custom PatchCore | 6.19113 | 8.49329 | 152.80 | 160.47 | 1406.15 |

Throughput uses mean latency. The VAE variants share reconstruction and differ in score computation. Their Bottle latency ordering alone cannot establish the cause or predict the full study ranking.

**2026-12-24 - Section 6 interrupted.** The reported Drive listing for `t4-001` contains the protocol and 65/75 job files covering all five configurations for 13 categories. Wood and Zipper are missing (10 jobs). The Colab recovery check verified 65 record hashes and their links to the saved protocol. The combined GPU and boot fingerprint changed. Preserve `t4-001` as a separate partial benchmark.

**2026-12-24 - Benchmark restart, section 1.** The new T4 session reported CUDA 13.0, PyTorch 2.14.1+cu130 and 112.5 GiB free disk. Drive was mounted, the VAE ZIP was present (844,221,337 bytes) and all 15 reference arrays and validation tables passed the checksum checks.

**2026-12-24 - Benchmark restart, section 2.** Colab reported `7f1aede` with all six expected counts (15 splits, 3,629 normal images, 1,725 test images and 15 each of the banks, CAE checkpoints and references). Local module digests match the notebook.

**2026-12-24 - Benchmark restart, section 3.** Youssef confirmed all five configurations and 75 frozen cutoffs.

**2026-12-24 - Benchmark restart, section 4.** Colab verified all 15 sets of CAE weights, reference arrays, VAE weights and PatchCore memory banks. Drive directory `benchmarks/t4-002` reported 0/75 completed jobs. Keep `t4-001` separate.

**2026-12-24 - Benchmark restart, section 5.** Colab reported five Bottle jobs saved in `t4-002` with 249 calls each (1,245 total). Warm-up checks passed.

| Configuration | Median ms | P95 ms | Images/s | Peak GPU MiB | Peak worker RSS MiB |
| --- | ---: | ---: | ---: | ---: | ---: |
| CAE Reference | 2.10028 | 2.88490 | 436.30 | 10.93 | 1299.25 |
| CAE Adjusted | 6.60479 | 7.65009 | 183.10 | 10.93 | 1302.46 |
| VAE Raw | 8.62569 | 14.04219 | 103.16 | 74.50 | 1509.15 |
| VAE Adjusted | 9.57564 | 11.95529 | 104.89 | 74.50 | 1495.50 |
| Custom PatchCore | 6.46554 | 8.73904 | 146.14 | 160.47 | 1405.57 |

The two sessions gave opposite median latency rankings for VAE Raw and Adjusted. In the second session Raw had a lower median and higher P95. Report the runs separately.

**2026-12-24 - Benchmark section 6.** The Colab log for `t4-002` shows 5 verified Bottle jobs and 70 newly saved jobs. All 75 unique category and configuration pairs match the test counts in [image_metrics.csv](../outputs/comparison/all15/image_metrics.csv) for three passes. Each configuration has 5,175 calls on 1,725 images, giving 25,875 timings. CAE Reference had the lowest median in each of the 15 categories (2.001 to 2.623 ms).

**2026-12-24 - Benchmark section 7.** Colab reported 75/75 records and 25,875 verified calls on a Tesla T4 with PyTorch 2.14.1+cu130. All 75 category medians in the displayed table agree with the section 6 log at three decimals. Colab confirmed the CSV write and read-back in t4-002/summaries/fb64870fd1fa. Values below are rounded from the Colab output.

| Configuration | Median ms | P95 ms | Images/s | Max GPU MiB | Max worker RSS MiB |
| --- | ---: | ---: | ---: | ---: | ---: |
| CAE Reference | 2.142 | 2.865 | 440.859 | 10.926 | 1351.445 |
| CAE Adjusted | 2.873 | 7.163 | 292.061 | 10.926 | 1351.781 |
| VAE Raw | 7.871 | 12.039 | 113.941 | 74.504 | 1542.152 |
| VAE Adjusted | 7.871 | 11.531 | 115.771 | 74.504 | 1543.809 |
| PatchCore | 7.463 | 10.296 | 127.562 | 278.473 | 1451.969 |

Each pooled median and P95 uses 5,175 calls (three passes over 1,725 images). Throughput uses mean latency. The VAE variants have the same median at displayed precision. GPU values are peak PyTorch allocations across categories. Process RSS includes setup and input buffers.

**2026-12-24 - Local benchmark import.** All 78 supplied files matched the downloaded ZIP byte for byte. The [run folder](../outputs/benchmarks/t4-002/) holds the protocol, 75 timing records and two CSVs at its root. Checked the Colab module hashes, revision, test IDs against the full comparison and 750 warm-up entries against the validation splits and saved scores. Recomputing from 25,875 nanosecond durations reproduced all 75 category rows and five pooled rows within numerical precision. The recheck used the recorded memory peaks. It did not repeat GPU inference. Archive SHA-256 `e44c97e5476cae025db2381c0dc85d26667d85c9fdf8c05b691be499a2b22b40`.

The [README](../README.md#inference-on-a-tesla-t4) gives the latency and memory results. Only this completed run is included. Publication on the integration branch is confirmed above.

### Shared inference preparation — 23 December 2026

**2026-12-23 · Colab cell 1.** Youssef reported Python 3.13.18, PyTorch 2.14.1+cu130, torchvision 0.29.1+cu130, NumPy 2.4.6 and Pillow 13.0.0. CUDA 13.0 was available on a Tesla T4 with 14.56 GiB GPU memory and 112.51 GiB free disk.

**2026-12-23 · Colab cell 2.** The reported checkout at `7f1aede` matched all six counts. It contains 15 splits, 3,629 normal images, 2,904 validation maps, 15 PatchCore banks, 15 CAE checkpoints and 15 CAE references.

**2026-12-23 · Colab cell 3.** The uploaded `inference.py` passed the notebook digest and import checks. The study identified 15 categories, 75 fixed cutoffs, 2,903 training images and 726 normal validation images.

**2026-12-23 · Colab cell 4.** Drive mounted and the notebook confirmed the archive checksum and all 15 sets of CAE weights, CAE references, VAE weights and PatchCore banks.

**2026-12-23 · Colab cell 5.** On `bottle/train/good/037.png`, all five scores remained strictly below the frozen cutoffs. No ties or decisions changed. The largest absolute score difference was 0.00014544 for CAE Adjusted (0.00433% relative). Its map MAE was 0.00033049 and the largest pixel difference was 0.015283. PatchCore reported zero map difference.

**2026-12-23 · Colab cell 6.** Bottle replay covered 42 normal validation images × five scores. Decisions agreed in 207/210 comparisons and 205/205 away from exact saved ties. All three changes were from equality to strictly above the frozen cutoff. Checked the IDs against the original exports. PatchCore 140 had identical maps and a peak of 4.347140312194824 versus 4.347140312 in the CSV. VAE Raw 047 differed by at most 3.28e-7 and CAE Adjusted 165 rose from 7.289284 to 7.289345 (display precision). CAE Adjusted had the largest overall absolute score difference (0.002009392), mean map error (0.000369877) and maximum pixel difference (0.032514). This is a validation replay, not an independent false-alarm estimate. Keep cutoffs unchanged.

**2026-12-23 · Colab cell 7.** The reported score counts match five configurations on the saved normal validation IDs for each of 15 categories. Of 3,630 comparisons on 726 images, 3,592 retained their alert decision (98.95%) and 38 changed. Tile had five changes and Toothbrush had zero. There is one exact saved cutoff tie in each of the 75 category–score pairs. The category totals alone cannot identify which decisions changed. Next, review the cell 8 errors and changed rows by saved tie status before timing. No test metrics were inferred from validation agreement.

**2026-12-23 · Validation replay recovered.** The standalone Colab reader reported successful integrity checks across 15 categories, 726 normal validation images and 3,630 comparisons. The frozen CSVs independently confirm 15 exact cutoff ties per configuration and all five reported maximum-error sample IDs and saved scores. Decisions agreed on 3,592/3,630 (98.9532%) including 3,555/3,555 away from ties. All 38 flips were saved ties. The strict comparison changed those from normal to alert. Preserve the frozen cutoffs. This measures agreement on calibration images, not test accuracy.

| Score | Maximum absolute score difference | Mean absolute map difference | Changed / saved ties |
| --- | ---: | ---: | ---: |
| CAE Reference | 0.0001475215 | 0.0000196118 | 8/15 |
| CAE Adjusted | 0.01796722 | 0.0005842679 | 10/15 |
| VAE Raw | 0.000001519918 | 0.0000003731604 | 6/15 |
| VAE Adjusted | 0.0007667542 | 0.0000003731604 | 6/15 |
| Custom PatchCore | 5e-10 | 0 | 8/15 |

Zipper 109 illustrates both outcomes. Its CAE Reference score was exactly at the cutoff and increased on replay. The adjusted score changed by 0.0903% relative to its saved value and remained above the cutoff. The completed matched benchmark is documented above.

**2026-12-23 · Session restart before cell 8.** The first run reported all 15 category saves. Remount Drive and check the existing run's completion markers and file hashes before restoring the cell 8 summary from the saved validation tables. No fresh inference is needed if the files are intact. The original cell 8 stopped with a missing study object after the restart. Use a self-contained Drive reader for the existing run. Recovery was completed as described above.

Use the eight code cells in order, beginning with the Colab GPU check. The notebook fetches revision `7f1aede`, requests the local `data_tools/inference.py` file and reads the original VAE checkpoint ZIP from My Drive. It checks artifact digests before loading. The new loader accepts the CAE split digest under equivalent LF and CRLF encodings without rewriting a split. Each configuration uses its existing cutoff from `outputs/comparison/all15/image_metrics.csv`.

Static inspection confirmed syntax, 23 source hashes, the paths for 3,629 normal images and 2,904 reference maps, and exclusion of test images and masks. Colab execution was subsequently completed as recorded above. Start with one Bottle validation image and then all 42. Review score and map errors and decision changes, including ties. If the pilot is consistent, the full replay covers 726 validation images and 3,630 scores. The two VAE scores share a raw map. Rebuild each VAE median and MAD from training IDs only. Cell 7 writes a new private Drive directory for validation differences and reconstructed references. This replay is separate from the latency benchmark.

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
- The two CAE exports use identical checkpoint bytes in each category. Their difference is scoring. The Carpet geometry pilot keeps 3,136 latent values and changes several architectural details. It does not isolate bottleneck size. Use the separately retrained Bottle pair to discuss bottleneck size. Identify the custom PatchCore variant, including ImageNet pretraining and random bank sampling.
- In [image_metrics.csv](../outputs/comparison/all15/image_metrics.csv), VAE Adjusted has Grid AUROC 97.83% with 20/57 detections and 0/21 false alarms. Both VAE scores flag 32/32 normal Leather images. Hazelnut AUROC drops from 94.82% to 63.75% after adjustment. These examples describe different outcomes at frozen scores and cutoffs. No causal interpretation is established.
- The area bands in [by_size.csv](../outputs/comparison/all15/by_size.csv) contain 17, 482 and 759 defective images. Below 0.1% of native area, Capsule and Pill each contribute seven images, Leather two and Screw one. PatchCore alerts on 10/17 and has a peak inside the mask on 6/17. VAE Raw alerts on 2/17 and has a peak inside on 10/17. Each count uses all 17 images. A peak hit only requires one maximum inside the mask. Composition and small counts limit generalization.
- Reproduction issue in [CAE export](../models/cae/export.py#L54). Both runs record split hashes matching the CRLF form of all 15 current LF manifests. A raw byte check can reject a fresh export. Verify line-ending equivalence and retain strict checks for any content change before replay. No manifests or checkpoints changed.
- 23 December 2026 — CAE and PatchCore handoff check. All 15 CAE checkpoint pairs and 15 bank hashes match the saved metadata. All 15 CAE reference files contain finite 224 × 224 median and scale arrays with positive scales. The saved model code supports reuse. Next, check parity on validation inputs in Colab with the original ResNet-18 weights before timing. Exclude disk reads from PatchCore timing. Runtime parity remains unverified.
- Next priority is the [matched latency protocol](experiment_protocol.md). Verify score parity first. Keep model loading outside timed intervals.

### VAE checkpoint handoff — 23 December 2026

The separate checkpoint archive (SHA-256 `80ee1d1ee41289cd405493747c9f32b10cae9b394cbd664096f94d4c2b8b95ec`) supplied 15 distinct weight files and 15 histories of 150 epochs. All 30 local files match the archive byte for byte. They reside under `checkpoints/vae/run-all15/<category>/`, outside Git. Each stored category, latent dimension (128), selected epoch and minimum validation loss match the architecture and history. The selected epochs and rounded losses agree with the executed training notebook. All 1,065 tensor records have expected shapes and finite values.

An independent in-memory NumPy/SciPy calculation decoded the latent mean for the first validation ID in each saved split. On these 15 of 726 normal validation images, the largest absolute difference from the exported raw 99.5th-percentile score was 4.38e-6. Mean absolute map error was 5.80e-6 and the largest pixel difference was 1.52e-4. This sample check covers raw inference only. No test image was used. No PyTorch replay, adjusted-score validation or latency measurement was performed.

The figures archive contains 19 higher-resolution exports with the same filenames as the existing study. The virtual document contains notebook source text. After excluding comments and blank lines, the only code difference was the representation of the GPU information command. Neither archive replaced a project file.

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
