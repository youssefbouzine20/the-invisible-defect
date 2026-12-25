# The Invisible Defect

[Presentation](The-Invisible-Defect.pptx) · [Bottle lab](https://youssefbzbz-invisible-defect-demo.static.hf.space/#lab) · [QR code](bottle-lab-qr.png) · [Scientific report](../synthesis/synthesis.pdf) · [Questions for rehearsal](questions.md)

## Ten-minute rehearsal

This is a suggested schedule. The PowerPoint speaker notes contain the sources and a prompt for each slide. Leave time for questions after the talk.

| Time | Slides | Speaker | What to say |
| --- | --- | --- | --- |
| 0:00–1:10 | 1–2 | Youssef | “Look at the inside edge of this bottle. Can we find a break if we have only trained on intact products?” Explain the three splits and keep the answer for slide 11. |
| 1:10–2:00 | 3 | Omar | “The rim is intact, yet it lights up. A reconstruction error can be a normal feature of the product.” Explain the average of the 502 largest errors. |
| 2:00–2:50 | 4 | Rime | “The same map produced two different decisions.” Explain the percentile and the adjusted score. Distinguish image ranking from pixel localization. |
| 2:50–3:40 | 5 | Houssam | “What does an unfamiliar patch look like?” Point to the stain and describe the normal patch bank. Mention ImageNet pretraining. |
| 3:40–5:15 | 6–7 | Youssef | “PatchCore ranked first on average. Would that be enough to let a factory rely on it?” Give the missed count, then explain why 50.24% and 54.43% are both valid recall figures. |
| 5:15–5:55 | 8 | Rime | Show where the VAE peak lands on Grid. Explain how the score can still fall below the cutoff. |
| 5:55–6:40 | 9 | Houssam | Distinguish ten detections from four detections with a peak hit among the seventeen smallest defects. |
| 6:40–8:30 | 10–11 | Omar | State the hypothesis, then show what changed with a narrower bottleneck. Spend at most one minute on the opening bottle in the live demo. |
| 8:30–10:00 | 12–13 | Youssef | “The reference CAE was fastest. PatchCore ranked defects best, but its fixed thresholds missed 626 defective images.” Finish with the need for product-specific error limits and an independent test. |

If the instructor allows only five minutes, use slides 1, 2, 6, 7, 11 and 13. Describe the three methods briefly before slide 6. Keep the remaining slides available for questions.

## Live demonstration

1. Before the audience arrives, open [Bottle lab](https://youssefbzbz-invisible-defect-demo.static.hf.space/#lab) on the presentation computer. Run both models once to download the runtime and weights. Select **Show saved sample** and keep this tab open.
2. On slide 11, select **Large break**, **Sample 013**. Turn off **Ground truth** and ask the audience to look at the inner rim.
3. Click **Run both on CPU**. Wait for **Live browser inference**. CAE-16 gives 0.2360 below 0.2462 and misses the break. CAE-8 gives 0.2542 above 0.2444 and flags it.
4. Switch the overlay on again. The mint outline comes from the annotation. Its presence does not affect the scores. Each heatmap uses its own color scale.
5. If time permits, select **Normal**, **Sample 013**. CAE-16 raises a false alarm at 0.2613. CAE-8 stays below its cutoff at 0.2419. Return to slide 12.

The inspection tab shows stored predictions from five configurations. Only Bottle lab performs live inference using the two separately trained CAEs. The T4 timings measure a different environment.

## If the room has no Internet

Use [the local viewer](../../app/README.md) with PyTorch and the two checkpoints. From the project root, start it before the talk.

```bash
python app/server.py
```

Open the printed local address and select Bottle lab. With no working Python environment, use the verified values on slide 11 and identify them as saved results. The [scientific report](../synthesis/synthesis.pdf) also works offline.

## Last rehearsal

- [ ] Confirm the instructor’s time limit and submission format.
- [ ] Read the speaker notes and practice each handoff once.
- [ ] Check the QR code on a phone from the back of the room.
- [ ] Run the demo on the actual presentation computer, then rehearse the fallback.
- [ ] Time the complete talk and reserve a minute for unexpected delays.
