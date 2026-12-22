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
