# Presentation figures

Made by `scripts/make_presentation_figures.py` (run from the repo root with `.venv/Scripts/python`). Dark clinical style, 2400 × 1350 px at 200 dpi (fig_mri_examples is 2400 × 980). The slide holds the title; each image has a small grey source note.

| File | Message | Data source |
|---|---|---|
| `fig_external_reveal.png` | The 0.931 external score was mostly our own training data: crop32 0.931 (3,030) → 0.845 (733) → 0.756 (374); delivered system 0.721 on the 374 | EXP-012 `results_b.json` (fold means), EXP-022 `results_c1.json` (R374), EXP-014 `results.json` (in-distribution reference 0.941) |
| `fig_bdneuro_copies.png` | 84 % of BDNeuro's 5,154 tumour images are Figshare copies (1,682 direct + 2,296 mirrored + 359 hidden = 4,337); 443 unclear and excluded; 374 are not Figshare copies; traced to at least 229 of 233 patients (229 = mirrored-copy count, EXP-012 flagged_patients) | `data/processed/bdneuro_256/report.json` (EXP-009; fallback values from EXP-009.md lines 20, 23, 24), EXP-012 `results_b.json`, EXP-016 `thresholds_repair.json`, EXP-022 `results_c1.json` |
| `fig_seg_before_after.png` | Better segmentation on the same patients: Dice 0.519 → 0.795 [0.773, 0.816], slices without fold leakage (191 removed), 95 % CIs; footnote gives all slices 0.508 → 0.786 | EXP-022 `results_c2.json` |
| `fig_cls_before_after.png` | Classification 0.733 → 0.928 → 0.941 → delivered system 0.949 [0.926, 0.966] | EXP-003 `results.json`, EXP-014 `results.json` |
| `fig_context_margin.png` | Context is the missing ingredient: tumour only 0.870 → crop 0 px 0.881 → 8 px 0.928 → 16 px 0.939 → 32 px 0.954 (GT masks), full image 0.928 as reference | EXP-003 `results.json` |
| `fig_referral.png` | At α 0.10 the system refers more (8.8 % vs 5.5 %) and gives fewer wrong answers (2.2 % vs 3.5 %) | EXP-020 `results.json` (M1, averaged system, in distribution); wrong = (1 − referral) × (1 − acc_answered) |
| `fig_semester1_audit.png` | We audited ourselves: full-image classifier 100 % on test images seen in training vs 80 % on clean ones; tumour-region classifier 92 % vs 46 % | EXP-000 `results.json` (Wilson 95 % CI computed from n and accuracy, as in EXP-000.md) |
| `fig_mri_examples.png` | The task: glioma, meningioma and pituitary slices with the expert outline (teal) | `app/examples/fold3_row{739,9,954}_*.png` and `app/examples/masks/` |

## Deck v2 figures (made by `scripts/make_presentation_figures_v2.py`)
| File | Message | Data source |
|---|---|---|
| `fig_duplicate_ids_v2.png` | One slice pair per subject group whose IDs appear to be the same person (one rater; two-rater review pending). The weak pair MR040240B / MR040240D (group 5) is left out; group 4 shows its strongest pair. `fig_duplicate_ids.png` is unchanged. | `project-log/experiments/EXP-023-duplicate-id-review/figure_pairs.csv`; `data/processed/figshare_256/images.npy` |
| `fig_mirrored_pair.png` | A Figshare training slice (row 689) and the BDNeuro image (row 2970) that is the same slice mirrored left-right (correlation 0.99994; pHash distance 12, above the ≤ 6 screen threshold) | `project-log/experiments/EXP-012-review-checks/mirrored_flags.csv`; `data/processed/bdneuro_256/metadata.csv`; processed `images.npy` of both datasets |
