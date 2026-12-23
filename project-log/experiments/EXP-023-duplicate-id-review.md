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

## Amendment 1 (2026-12-22, before any review label; Kareem's instructions "A")
**State at writing.** No label file exists. Whether Mudar or İbrahim has already opened `review.html`, `fig_duplicate_ids.png` or the EXP-016 labels is unknown. This has been asked; any exposure will be recorded here before the labels are joined. The 49-item kit is withdrawn and replaced by the set below.

**Second search (not independent).**
- The frozen EXP-016 detector (`thresholds_repair.json`, unchanged): DINOv2-S/14, whitened.
- Applied to Figshare against Figshare, only across different patient IDs.
  - Query: each slice as stored.
  - Database: every other-ID slice in all 8 orientations (`outputs/exp017/db8_dinov2_s14.npy`, the same embeddings as EXP-017).
- Candidate selection as in EXP-017:
  - rule (i): the top 5 database slices of a query, if its best cosine is ≥ tau1;
  - rule (ii): the top 10 queries of each database slice.
- Every candidate goes through the frozen stage-2 rule: (a) 64² dihedral correlation ≥ 0.96, or (b) ≥ 20 SIFT inliers, NCC ≥ 0.85 and overlap ≥ 0.40.
- An ID pair is a second-search hit if at least one of its slice pairs passes.
- **Why "second" and not "independent":** the detector's thresholds were repaired in EXP-016 against a ground truth that already used the G2 same-subject labels (`repair_exp016.py`, `same_subject_pairs`).

**New review set.**
1. Candidate ID pairs:
   - the union of the 26 G2 (audit) pairs;
   - every second-search hit;
   - every within-group ID pair of Li & Oluwadare's 18 letter-suffix groups (32 pairs; each group is covered by at least one pair).
2. 12 known-different controls: the 12 most similar-looking cross-class ID pairs.
   - Similarity: maximum 64² dihedral correlation over their slice pairs, over all ID pairs of different tumour classes.
   - Each ID is used at most once, and no pair is also a candidate.
3. 12 known-same controls: 12 IDs drawn with seed 23 from the IDs that have ≥ 6 slices and appear in no candidate pair.
   - Each is shown as two "records" of the same ID, using slice pairs at least 2 apart in file order (non-adjacent).
4. Rendering:
   - Up to 3 slice pairs per item, in the aligned-panel view.
   - Slice-pair choice: G2 hits first, then second-search passing pairs, else the 12 most correlated pairs re-ranked by SIFT.
   - Order shuffled with seed 23. No IDs, scores, folds, classes or item types are shown.
   - The key stays in `outputs/exp023/key.csv`.

**Fixed analysis (unchanged rule, now with both control types).**
- A pair is confirmed "same" only if **both** raters say "same". Groups are the connected components of confirmed pairs.
- Per rater:
  - accuracy on known-different controls (share labelled "different");
  - accuracy on known-same controls (share labelled "same").
- Cohen's κ (3 categories), with a bootstrap CI over items, on all items and on the candidate pairs alone.
- The recompute rule above is unchanged.

**Blinding.**
- Before both label files are committed, raters do not open `fig_duplicate_ids.png`, `figure_pairs.csv`, `key.csv`, the EXP-016 audit sheets or this log's group list.
- Any earlier exposure is reported per rater.

## Amendment 1: results (2026-12-22)
**Second search** (`scripts/exp023_second_search.py`, 430 s on CPU; [summary](EXP-023-duplicate-id-review/second_search_summary.json), [ID pairs](EXP-023-duplicate-id-review/second_search_id_pairs.csv)).
- Stage 1: 36,780 candidate slice pairs. Rule (i) gave 15,070, from 3,014 queries with best cosine ≥ tau1; rule (ii) gave 30,640.
- Stage 2: 162 slice pairs pass, in **15 ID pairs. All 15 are G2 pairs; there are no new ID pairs.** 12 of the 15 are within Li & Oluwadare suffix groups.
- Of the 9 G2 pairs labelled "same subject", it finds 8. The only one missed is MR040240B | MR040240D, the pair already marked weak.
- It also passes 7 G2 pairs that the single EXP-016 rater labelled "different" or "unsure":
  - MR024780B | D, D | E and B | E;
  - MR051644 | MR051644C;
  - MR037458B | MR037458C;
  - MR048294 | MR048294B;
  - 103257 | 103837.
- These 7 are in the review set like every candidate pair. Their final status depends on the two raters.

**Coverage of the suffix groups.** All 18 groups are in the review set: the 37 candidate pairs contain all 32 within-group ID pairs. None was missing from the earlier 11.

**Review kit v2** (`scripts/exp023_id_review.py kit`; items in [review_items.csv](EXP-023-duplicate-id-review/review_items.csv), key in `outputs/exp023/key.csv`).
- **61 items:** 37 candidate pairs, 12 known-different and 12 known-same.
- Rendering: 19 items from G2 hits, 30 by correlation then SIFT re-rank, 12 same-ID.
- Known-different controls:
  - the 12 cross-class ID pairs with the highest maximum 64² dihedral correlation;
  - each ID used once;
  - no pair is a candidate pair, but some IDs also appear in candidate pairs (raters see no IDs).
- Known-same controls: IDs with ≥ 6 slices that are in no candidate pair (seed 23).
  - Each ID's slices, in file order, are split into two disjoint "records" (alternate slices).
  - Only slice pairs ≥ 3 positions apart are shown (checked: 0 violations).
  - **Deviation:** the first build allowed the same pair twice in reverse order, a give-away. It was rebuilt before anyone was sent the kit.
- The page, `outputs/exp023/review/review.html`, is unchanged apart from the items. The old 49-item images were deleted and replaced.

## Amendment 2: rater-quality rule and exposure (2026-12-23, written before the labels were matched to the key)
**Labels received** 2026-12-23 from both raters: `exp023_labels_Mudar.csv`, `exp023_labels_Ibrahim.csv` (61 items each).

**Exposure record.**
- There is no "Kareem" in the project: the person working with the assistant (called "Kareem" in earlier logs) is Mudar.
- Mudar did the single-rater EXP-016 G2 review, and the assistant's chat replies of 2026-12-22 listed the suspected ID pairs. Mudar was therefore **not blind** to which pairs were suspected. Items had no IDs, so Mudar could only recognise them from the images.
- İbrahim: no known exposure to the figure, the key or the group list (not verified).

**Rater-quality rule (fixed now; the assistant had seen the raw label columns but not their match to the key).**
- A rater "passes" a control type with ≥ 10 of 12 correct (≥ 0.83).
- If both raters pass both control types: report confirmed groups as "confirmed by two raters".
- If a rater fails the known-different controls (labels > 2 of 12 different-patient pairs "same"), their "same" labels are not specific enough. Confirmed groups are still computed by the both-say-same rule, but the finding is reported as **provisional, not confirmed**, and the deck keeps its PROVISIONAL label.
- If a rater fails only the known-same controls, they are conservative; the both-say-same rule is unaffected and confirmed groups stand, with the note.
- No third rater is added before the defence.

## Part A results (2026-12-23)
Script `scripts/exp023_analyze_labels.py` → [results_partA.json](EXP-023-duplicate-id-review/results_partA.json). Recompute `scripts/exp023_recompute_c2.py` → [results_recompute_c2.json](EXP-023-duplicate-id-review/results_recompute_c2.json).

**Control accuracy (12 items each).**
| Rater | Known different: said "different" | said "same" | Known same: said "same" | said "different" |
|---|---|---|---|---|
| Mudar | 9 | 0 | 2 | 7 |
| İbrahim | 5 | **4** | 8 | 1 |

**Candidate pairs (37):** Mudar said same 19, different 16, unsure 2. İbrahim said same 35, unsure 2.

**Agreement.** Cohen's κ (3 categories): all 61 items 0.19 [0.08, 0.32]; candidate pairs only 0.05 [0.00, 0.13]. Raw agreement 46 %.

**Rule outcome (amendment 2).** İbrahim labelled 4 of 12 known different-patient pairs "same" (> 2), so his "same" labels are not specific enough. **The duplicate-ID finding stays PROVISIONAL; it is not confirmed by two raters.** Mudar also failed both control types (9/12 and 2/12), in the conservative direction, and was not blind (amendment 2).

**Groups by the both-say-same rule (for the record only).** 19 confirmed pairs → 14 groups, which contain 6 of EXP-022's 7 groups (not MR026175C | E, which is disputed). Adding the disputed pairs gives an upper bound of 21 groups.

**Recompute of EXP-022 C2 (saved predictions; cluster bootstrap, 2,000 resamples).**
| | Leaky test slices | Dice (EXP-002c) all → non-leaky | Bal. acc. full image | Bal. acc. average (final) |
|---|---|---|---|---|
| EXP-022 (7 groups) | 191 | 0.786 → 0.795 | — | — |
| 14 groups | 433 (371 glioma) | 0.786 → 0.804, Δ −0.018 [−0.034, −0.005] | 0.928 → 0.926 | 0.949 → 0.947 |
| Upper bound, 21 groups | 779 (717 glioma) | 0.786 → 0.818, Δ −0.032 | 0.928 → 0.918, Δ +0.011 | 0.949 → 0.944 |

**Reading.**
- Removing the suspected slices *raises* Dice: they are mostly glioma slices, which are harder to segment. The suspected leak does not flatter the segmentation score. Classification moves by ≤ 0.003 with the 14 groups, and by at most 0.011 (full-image model) in the upper bound.
- Decision rule: |Δ| for Dice exceeds 0.01. **Deviation, decided after seeing these results:** because the groups are provisional (amendment 2), the headline numbers are **not** switched; the EXP-022 headline (Dice 0.795) stays, with 0.786 (all slices) and 0.804 / 0.818 reported as a sensitivity range.

**Limitations of the review.** Both raters are students, not radiologists. The known-same controls used non-adjacent slices of one ID, which look less alike than the best-matching candidate slices, so the controls were harder than the candidates for "same". Mudar was not blind.
