# EXP-023: Two-rater review of duplicate patient IDs, and the Li & Oluwadare suffix-group sensitivity

**Status:** PRE-SPECIFICATION, written 2026-12-22 and committed before any review label or metric below exists. Kareem's instructions of 2026-12-22 (step 1).
**Branch:** `exp/id-audit-split`. **Bootstrap:** seed 0, 2,000 resamples (as EXP-022).

## What was done before (answer to "did we compare all 233 IDs?")
- **Yes, all IDs were compared, in EXP-016 audit G2** (`scripts/audit_exp016_groundtruth.py`). Every one of the 3,064 Figshare slices was compared with its 10 nearest slices of *other* patient IDs (SSCD embeddings, whitened, 8 orientations). Each pair was then SIFT-verified with a similarity model and a full affine model.
- That search used the **audit method** (SSCD top-10 + SIFT), not the frozen repaired detector (DINOv2, `thresholds_repair.json`). The 20 hard-negative patients per half are a separate part of EXP-016 and were never the only comparison.
- Review set: 287 slice pairs passed the rule (≥ 12 inliers, NCC ≥ 0.85, overlap ≥ 0.40). That gives 26 ID pairs, together with every pair of `MR…` IDs that differ only in their **last** letter.
- **One rater** (Kareem) labelled the 26 pairs. Scores and IDs were hidden, but there were no control pairs. Result: 9 pairs "same subject", 1 unsure, 16 different → the 7 subject groups of EXP-022.
- Kareem's instruction makes a new detector search conditional on "if not". The condition is false, so **no new search is run**. Running the frozen detector over all IDs as a second method remains an option for Kareem.

## Part A: blinded two-rater review (needs Mudar and İbrahim)
**Items (ID pairs).**
- The 26 G2 pairs.
- The **11 pairs inside Li & Oluwadare's suffix groups** that G2 did not review. Their rule removes *all* trailing letters of `MR…` IDs, which gives 18 groups / 42 IDs, so it also pairs IDs like MR040240 | MR040240B.
- That makes 37 ID pairs.
- Added to them: **12 control pairs of known different patients**:
  - one glioma ID and one meningioma ID (each recorded ID has one class, so two classes = two people);
  - for each control, the most similar cross-class slice pair is chosen by 64 × 64 correlation over the 8 flips and rotations, among IDs drawn at random (seed 23);
  - pituitary is left out, because its location gives the answer away.
- **Limitation of the controls:** the tumour itself may still hint at "different". That is why the controls measure only whether a rater is careful, not their accuracy on the hard cases.

**Rendering.**
- Up to 3 slice pairs per item, shown with the same aligned-panel view as EXP-016.
- For pairs with G2 hits: the top 3 by (inliers, NCC). Otherwise: the top 3 by 64² dihedral correlation, then SIFT-aligned.
- No IDs, scores, folds or classes are shown. Item order is shuffled (seed 23). The key file (item → pair) stays in `outputs/exp023/` and is not opened by the raters.

**Procedure.**
- Each rater labels every item "same person / different people / unsure", alone and without discussion.
- Both label files are committed before the key is joined.
- If a rater took part in the EXP-016 review, they are not blind to those 26 pairs. This is reported.

**Analysis.**
- Per rater: the share of controls labelled "different".
- On the 37 pairs: raw agreement and Cohen's κ (3 categories), with a bootstrap CI over items. Kareem's EXP-016 labels are shown beside them.
- **A pair is confirmed "same" only if both raters say "same".** A pair is disputed if exactly one says "same", or if either says "unsure".
- Subject groups = connected components of the confirmed pairs. Disputed pairs give an upper bound.

**Recompute rule.** If the confirmed groups differ from EXP-022's 7 groups (a new group, or an EXP-022 group not confirmed):
- Repeat EXP-022 C2 with the confirmed groups (primary) and with confirmed + disputed (bound).
- C2 setup: leaky test slices, cluster bootstrap over subject groups.
- Metrics: Dice for EXP-002c and EXP-002a; balanced accuracy for SimpleCNN, ResNet-18 full, crop32 (GT and predicted masks) and the average policy.
- EXP-022's decision rule applies: if any |all − non-leaky| > 0.01, the non-leaky value becomes the main number for that metric.
- Saved predictions only; no retraining.

## Part B: Li & Oluwadare suffix-group sensitivity (runs now, no human input)
**Groups.**
- Rule: remove all trailing letters from `MR…` IDs. Reproduced from our `metadata.csv` before this plan was written (counts only, no metric): 209 stem groups; 18 groups merge 42 IDs (811 slices); **16 groups (734 slices) span cvind folds**. All of them are glioma.
- These groups are **hypothetical**. The dataset author advised treating the 233 IDs as different people (Li & Oluwadare 2026).

**Variants.**
- **B1, their definition:** drop all 734 slices of the 16 fold-crossing groups.
  - Glioma falls from 1,426 to 692 slices, so the class mix changes. Per-class recall is reported so the class-mix effect can be seen.
- **B2, our EXP-022 definition:** treat each stem group as one subject and drop only the test slices that are leaky for their own fold model.

**Metrics and statistics.**
- The same metrics as Part A, on all slices vs kept slices.
- Difference all − kept, with a cluster bootstrap over stem groups.

**Reading.** Descriptive only. The main numbers change only if Part A confirms the groups by the rule above.

## Wording rules (Kareem, 2026-12-22)
- Duplicate IDs "appear to be the same person". Tell the real order:
  1. the first detector validation failed (49 hard-negative matches);
  2. those 49 were reviewed, and 43 looked like the same subject;
  3. the ground truth was then corrected.
- "0 of 552" is not evidence for this finding.
- Li & Oluwadare screened for near-identical images (thumbnail NCC / pHash, full-resolution NCC/SSIM). They did not review same-person pairs by eye.

## Outputs
- Review kit (local): `outputs/exp023/review/` (`review.html`, `img/`, `key.csv`).
- Committed: `EXP-023-duplicate-id-review/review_items.csv` (item ids only), label files, `results_partA.json`, `results_partB.json`.
- Script: `scripts/exp023_id_review.py`.

## Results, Part B (run 2026-12-22 after the pre-spec commit `746802d`; `scripts/exp023_id_review.py partb`)
File: [results_partB.json](EXP-023-duplicate-id-review/results_partB.json). Cluster bootstrap over stem groups, 2,000 resamples.
- **Counts:** reproduced exactly: 209 stem groups; 18 merged groups / 42 IDs / 811 slices; 16 fold-spanning groups / 734 slices, all glioma.
- **B1 and B2 drop the same 734 slices.** With test fold k, validation k+1 and training the rest, every other fold is seen by the fold model. So every test slice of a fold-spanning group is "leaky".
- **Class mix after the drop:** glioma 1,426 → 692; meningioma 708 and pituitary 930 unchanged.

| Metric | All 3,064 | Without the 734 | All − without [95 % CI] |
|---|---|---|---|
| EXP-002c Dice | 0.786 | 0.819 | −0.034 [−0.052, −0.016] |
| EXP-002a Dice | 0.508 | 0.554 | −0.046 [−0.070, −0.022] |
| SimpleCNN bal. acc | 0.733 | 0.727 | +0.007 [−0.007, +0.023] |
| ResNet-18 full | 0.928 | 0.918 | +0.010 [+0.003, +0.020] |
| crop32 GT masks | 0.954 | 0.951 | +0.004 [−0.000, +0.008] |
| crop32 predicted masks | 0.941 | 0.935 | +0.006 [−0.000, +0.015] |
| average (delivered) | 0.949 | 0.944 | +0.005 [+0.001, +0.011] |

- Glioma recall drops only among the kept slices: ResNet-18 full 0.955 → 0.925, average 0.977 → 0.962. Meningioma and pituitary are unchanged, because no slice of theirs was dropped.
  - The 734 MR-stem glioma slices are therefore easier for the classifiers (derived recall about 0.98).
  - They are harder for segmentation, which is why Dice rises when they are dropped.
- **Reading [I].** This is consistent with patient overlap through suffix groups, but it cannot separate that from a sub-cohort effect: MR-prefixed IDs occur only in glioma and may come from another scanner or site.
  - The groups are hypothetical.
  - Per the plan, this is descriptive only, and the main numbers do not change.
  - The delivered system moves by at most 0.005 balanced accuracy.

## Status of Part A (2026-12-22)
- Review kit built: `outputs/exp023/review/review.html`, 49 items in total.
  - 37 ID pairs: 26 from G2 plus 11 from Li & Oluwadare's suffix groups.
  - 12 controls: 1 glioma ID × 1 meningioma ID each, the most similar of 60 random draws (seed 23).
- Item ids are in [review_items.csv](EXP-023-duplicate-id-review/review_items.csv). The key is local (`outputs/exp023/key.csv`).
- Rendering deviation from the plan: for pairs without G2 hits, the 12 most correlated slice pairs are re-ranked by SIFT verification, and the top 3 are kept. Correlation alone paired axial with coronal slices.
- **Waiting for:** Mudar's and İbrahim's label files.
- Image-pair figure for the 7 current groups (one rater): `presentation/figures/fig_duplicate_ids.png`; data in [figure_pairs.csv](EXP-023-duplicate-id-review/figure_pairs.csv).
  - 9 ID pairs: 2 unrelated-number pairs and 7 suffix pairs.
  - 5 groups span folds. Groups 2 (97607/97737) and 7 (MR053110B/E) are in one fold each.
  - Weak: MR040240B | MR040240D (16 inliers, NCC 0.86, 2 passing slice pairs).
