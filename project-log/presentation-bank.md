# Presentation Bank

The strongest results, figures and "wow" points for the final presentation, collected as we go. Each item has a source.

## Story beats
1. **"We audited ourselves."** The semester-1 test set contained 60 training images (55 %). On those, the full-image classifier is 100 % correct; on the clean 50 it is 80 %. Source: `experiments/EXP-000-semester1-checkpoint-eval.md`. *Honest-evaluation slide; shows scientific maturity.*
2. **"Segmentation-guided classification failed in its naive form."** Predicted-ROI classifier: 0.46 on clean test, close to the majority-class rate (0.44); the full image gets 0.80. Motivates the semester-2 redesign. Source: EXP-000.

3. **Even the "clean" test set was not clean.** 43 of its 50 images came from patients already seen in training (verified with patient IDs). Reason for patient-wise evaluation. Source: `00-project-understanding.md §8.2`.

4. **"We are not alone: the field's benchmarks leak."** Slice-level splits inflate accuracy by 29–55 % (Yagis 2021). Kaggle merges: 28.8 % near-duplicates, 95.5 % patient overlap (Vangala 2026). Our patient-disjoint protocol is a strength. Source: `research/research-summary.md §1A`.
5. **"Even the dataset's authors knew context matters."** Cheng 2015: tight ROI 83.5 % → dilated ROI 88.2 %. This matches our ROI finding. Source: literature-matrix #1.
6. **Positioning slide:** grid of "common" vs "open" angles (`research-summary.md §1B–C`).
7. **"We even found the images were sideways."** Semester-1 conversion never transposed the MATLAB arrays: every image was mirrored across the diagonal. The new pipeline is checked against the hand-drawn tumor borders (median IoU 0.970, 3,064/3,064 slices ≥ 0.846). Source: EXP-001.

8. **"Same network, +0.25 Dice."** The semester-1 U-Net with only a new training recipe goes from Dice 0.508 to 0.759 on the same patient-disjoint folds (paired Δ +0.250 [0.228, 0.273]). A pretrained ResNet-34 encoder adds +0.027 and cuts boundary error from 25.0 to 14.4 px HD95. Source: EXP-002.
9. **Glioma is the hard case.** Dice 0.685 for glioma vs 0.893 for meningioma (EXP-002c). Sets up the router: hard cases should go to a radiologist.

10. **"Context is the missing ingredient."** Balanced accuracy climbs with crop margin: masked ROI 0.870 → crop 0 px 0.881 → 8 px 0.928 → 16 px 0.939 → 32 px 0.954 (GT masks). Semester 1's masked ROI is significantly worse than the full image (−0.079 with predicted masks). Source: EXP-003.
11. **"Segmentation helps only when it is good."** Crop 32 beats the full image with GT masks (+0.026, p 0.005) but not with predicted masks (+0.013, CI crosses 0). The bridge to R1, quality-aware routing. Source: EXP-003.
12. **Baseline → now:** classification 0.733 → 0.941 balanced accuracy (+0.207 [0.172, 0.244]); segmentation Dice 0.508 → 0.786. Same patients, same folds. Sources: EXP-002, EXP-003.

13. **"The crop forgives bad masks, except false positives."** Crop 32 keeps 0.933 balanced accuracy with masks eroded to Dice 0.3, but drops to 0.636 when a false-positive blob is added at Dice 0.9. Source: EXP-004.
14. **"The router never collapses."** Over 13 synthetic shifts, its worst balanced accuracy is 0.607, against 0.535 for the crop and 0.581 for the full image. At blur s3 it beats the crop by +0.145 [+0.103, +0.186]. With CIs: worst case − crop +0.072 [+0.051, +0.110], − full +0.025 [+0.001, +0.063]; mean referral risk (AURC) −0.018 vs both. Sources: EXP-008, EXP-006b.
15. **[UPDATED 2026-12-04, EXP-012] "A public 'external' test set is mostly our own training data."** 1,682 direct + 2,296 mirrored copies of Figshare slices (≈ 77 % of its 5,154 tumour images); external bal. acc on the 733 truly new images is 0.845 (crop), not 0.931. Original text: 1,682 BDNeuro-MRI images duplicate Figshare slices (215 of 233 patients), including 33 % of BDNeuro's own test split. On the 3,030 clean images the pipeline still scores 0.931. Source: EXP-009.
16. **Honest negative result:** segmentation uncertainty detects broken masks (AUROC 0.899) but does not predict classifier errors (≈ 0.5), and in-distribution routing ties the crop. The oracle head-room (0.974) shows what better routing could gain. Sources: EXP-005/006.
17. **Pre-registered honesty:** we wrote the τ1 stabilisation rule down and committed it before running; it failed (the val objective is flat), and we report that. Source: EXP-006b.
18. **"Why the crop works: it makes the network look at the lesion."** About 70 % of the crop classifier's Grad-CAM mass is on the tumour and its border, against about 22 % for the full-image classifier (still 4.3× chance). Figure: `experiments/EXP-010-xai-diagnostic/attribution_shares.png`. Source: EXP-010.
19. **Failure-mode story [I]:** a sellar meningioma whose crop is called pituitary, while the full image (with location context) gets it right. Figure: `gradcam_examples.png`, rows 620–622. Source: EXP-010.
20. **"A foundation model is not a better second opinion than a cheap ensemble."** MedSAM prompted with the U-Net's box segments worse (Dice 0.593 vs 0.785) and its disagreement flags broken masks less well (AUROC 0.717 vs 0.899). As a routing signal it ties in distribution and is worse in the worst shift case (−0.0125 [−0.022, −0.003]). Pre-specified negative result. Source: EXP-011.

## Figures to make
- **Done 2026-12-04** (`scripts/make_thesis_figures.py`, numbers read from EXP-002/003 results.json; PNG 300 dpi + PDF in `images/`): `fig_pipeline` (semester-2 system; orange = new routing, conformal shown as an established technique), `fig_leakage` (split by image vs by patient, schematic), `fig_sem1_vs_now` (Dice 0.508 / 0.759 / 0.786; bal. acc 0.733 / 0.849 / 0.928 / 0.941 with 95 % CIs).
- EXP-001 sample grid (`experiments/EXP-001-data-pipeline/samples.png`): 3 classes × 4 slices with mask contours.
- Bar chart: accuracy on contaminated vs clean test, for each of the 3 inputs (data in EXP-000 `results.json`).
- Diagram: image-level split vs patient-wise split (leakage illustration).
- Before/after repo hygiene: 225 MB → 210 KB (ADR-0001), as an optional engineering slide.
- EXP-002: bar chart of Dice/HD95 for arms a/b/c with patient CIs; per-class Dice bars (data in `experiments/EXP-002-segmentation/results.json`).
- EXP-003: balanced accuracy vs crop margin (masked, 0, 8, 16, 32, full) for GT and predicted masks, with CIs (data in `experiments/EXP-003-classification/results.json`).
- EXP-004: `experiments/EXP-004-mask-quality/accuracy_vs_mask_quality.png` (ready).
- EXP-006: `experiments/EXP-006-router/risk_coverage.png` (ready).
- EXP-008: `experiments/EXP-008-shift/accuracy_vs_severity.png` (ready).
- M2 demo: `images/demo_outputs.png` (mask / uncertainty / classifier input for an uncertain and a confident case; ready). App UI screenshots: `images/demo_ui_referred.png` (meningioma misclassified as pituitary at 0.54 → empty conformal set → REFER: the safety net catching an error) and `images/demo_ui_confident.png` (pituitary 0.99, crop view, no referral).
- EXP-010: `experiments/EXP-010-xai-diagnostic/attribution_shares.png`, `gradcam_examples.png` (ready).

## Demo moments (updated 2026-12-16; demo on `main`, default per-class referral at α 0.10)
- **Live "is this a fair test?" check.** Upload a mirrored or cropped copy of a training slice: the demo finds it (frozen Track A detector) and warns "Seen in training: not a fair test"; a held-out slice shows "a fair test". Ties the BDNeuro story (84 % copies) to the product. Source: `sessions/2026-12-11-demo-v2.md`.
- **Referral instead of a wrong answer.** Example "Meningioma (hard case)" (`fold3_row8`): classifiers say glioma 59 %, no class is plausible enough → "Refer to a radiologist"; the expert card shows the true type (meningioma) and the expert outline (Dice 0.76). At α 0.05 the same slice is a confident wrong answer, which is why the demo uses α 0.10 (EXP-020: referred 8.8 % vs 5.5 %, wrong answers 2.2 % vs 3.5 %).
- **Compare with the expert.** Every example shows the expert's outline (yellow) next to the model's (blue) and the Dice: row 9 0.96, row 954 0.90, row 739 0.77, row 8 0.76, row 185 0.00 (outline in the wrong place; the slice is referred at the default). Honest failures stay visible.
- **Per-class rule (α 0.05 only).** Row 185 (true meningioma): pituitary 72 % is the top probability, but at α 0.05 the per-class rule keeps only meningioma and answers it; at the default α 0.10 it is referred.
- **Stated limit.** Header pill and a note on every result: the system assumes a tumour is present; on an empty mask a stronger warning.
- Screenshot: `images/demo_app.png` (hard case, referred; = thesis Figure 4.4). Run: `.venv/Scripts/python app/demo_app.py` → http://127.0.0.1:7860; open with an example already analysed: `--preview app/examples/fold3_row8_meningioma_referred.png`.