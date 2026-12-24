# Presentation outline

**Opening question** — Can a model trained on normal products tell us both that something is wrong and where the defect is?

The speaking order below is a proposal. Confirm the time limit and submission format before building the slides.

| Topic | Suggested speaker | Evidence to show |
| --- | --- | --- |
| 1. What the team measured | Youssef | [Data split](../data_work.md). Explain which images informed fitting, calibration and testing. |
| 2. Why reconstruction can fail | Omar | [Normal bottle](../../outputs/bottle-width-demo/normal_rim.png). Ask why a healthy rim produces bright residuals. |
| 3. What changes when we adjust a score | Rime | [Scoring changes](../synthesis/figures/02_scoring_changes.png). The two VAE scores share one map. |
| 4. How patch matching works | Houssam | [Method](../../models/patchcore/README.md). Explain the pretrained ResNet-18 features, random 10% sampling and nearest neighbors. |
| 5. Detection and localization | Youssef | [Category results](../synthesis/figures/01_category_results.png). Custom PatchCore led image AUROC on 10 of 15 categories. |
| 6. Which errors remain | Rime and Houssam | [Cutoffs](../synthesis/figures/03_fixed_cutoffs.png) and [example maps](../synthesis/figures/05_case_maps.png). Discuss Grid and distinguish ranking from the actual alert decision. |
| 7. Does a smaller bottleneck help? | Omar | [Bottle experiment](../final_review.md#bottle-cae-width-study). Both models flagged 38 bottles. CAE-8 corrected four decisions. Show the [demo](../../app/README.md) if rehearsed. |
| 8. Cost and conclusion | Youssef | [T4 measurements](../synthesis/figures/06_inference_cost.png). The reference CAE was fastest. Custom PatchCore led the ranking metrics but missed 626 of 1,258 defects at the fixed cutoffs. |

## Rehearsal checklist

- [ ] Confirm the instructor's instructions and each speaker's contribution.
- [ ] Explain why five configurations produce four map families.
- [ ] Distinguish macro averages from counts pooled over images.
- [ ] Keep the single-seed Bottle follow-up separate from the main comparison and its timing study.
- [ ] Acknowledge earlier test inspection, the custom PatchCore implementation and differences in pretraining.
- [ ] Rehearse without Internet and keep the [report](../synthesis/synthesis.pdf) and figures available locally.
