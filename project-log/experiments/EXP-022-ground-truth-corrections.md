# EXP-022: Two re-analyses forced by the EXP-016/017 ground-truth findings (external set, fold leakage)

**Status:** PRE-SPECIFICATION, written 2026-12-06 after A2 and committed before any number below is computed. Kareem asked for "the two CPU checks" after A2 (HANDOFF) and delegated the reporting choice for C1 ("you choose the better"). CPU only, from stored outputs; no model is retrained.
**Branch:** `research/a-fm-exposure`. **Seed:** bootstrap seed 0, 2,000 resamples (as EXP-012/014).

## C1: external results on the 374 truly clean BDNeuro images
**Why.** EXP-012 reported the external test on 733 "clean" BDNeuro images (crop32 0.845, average 0.841, router 0.821, full 0.779). The EXP-016 G1 audit with Kareem's review showed that 359 of the 733 are Figshare copies (rotated, stretched or cropped). Those copies may come from the patients a fold model was trained on, so they can inflate the external numbers.
**Data.** Stored EXP-009 external logits (`runs/exp009_external/fold{k}.csv`), the same per-fold parameters as EXP-014 (temperatures and τ1 fitted on each fold's validation split), the same four policies: full, crop32, router, average (mean of the calibrated crop32 and full probabilities).
- **R374** (primary) = the 733 minus the 359 BDNeuro images that EXP-016 removed (`thresholds_repair.json` → `removed_db_ids` → `outputs/exp016/db.csv` `src_row` = BDNeuro metadata row = `ext_row`).
- **R359** (secondary): the removed copies alone, to show the size of the inflation.
- **R733** (check): must reproduce EXP-014 (average 0.841, crop32 0.845 fold mean) to within 0.001; otherwise stop and find the difference.
- **Provenance note** (from EXP-017 part 1, automatic, sample review in A3): 336 of the 374 are copies of non-Figshare Nickparvar (Kaggle) images, and only 5 are new with respect to Figshare, Nickparvar and BRISC. The 374 stay the external test (new to our Figshare-trained models); the 5 are reported as a count with their classes only (too few for a metric).
**Outcomes.** For each set and policy: balanced accuracy and AURC per fold (image bootstrap CI; BDNeuro has no patient IDs) and the fold mean; paired differences average − crop32, average − full, crop32 − full; per-class recall of the average policy; class counts.
**Reading.** R374 replaces R733 as the external result in README, results-summary and the thesis (final write-up). No threshold: the number is reported as it is.

## C2: sensitivity of EXP-002/003 to the cvind fold leakage
**Why.** Kareem's EXP-016 G2 labels found 9 same-subject PID pairs. They form 7 subject groups: {111710, 97793}, {97607, 97737}, {MR026175C, MR026175E}, {MR029209E, MR029209G, MR029209I}, {MR040240B, MR040240D}, {MR050687, MR050687C}, {MR053110B, MR053110E}. Where a group spans folds, a fold model was trained on the same subject it is tested on.
**Definition.** For fold model k (test fold k, validation fold k+1 mod 5, training the rest; `data/splits/figshare_fold{k}.json`), a test slice is **leaky** if its subject group contains a PID with any slice in that model's training or validation split. Primary analysis: drop the leaky slices from the pooled 5-fold out-of-fold test set. Bound: also treat the "unsure" pair MR024780B | MR024780D as one subject.
**Metrics** (pooled OOF, as reported):
- segmentation EXP-002c (ResNet-34 U-Net): mean Dice and HD95 (px) from `runs/exp002c_unet_r34/fold*/metrics_test.csv`; also EXP-002a (fair baseline);
- classification EXP-003: balanced accuracy of SimpleCNN (fair baseline, `exp003a`), ResNet-18 full, crop32 with GT masks, crop32 with predicted masks, and the average policy (EXP-014).
**Statistics.** Cluster bootstrap over subject groups (each group = one cluster; every other PID its own cluster): CI of the estimate on all slices, on the non-leaky slices, and of the difference (all − non-leaky), computed on the same resamples.
**Decision rule.** If every |difference| ≤ 0.01 (balanced accuracy or Dice), the reported numbers stand and the thesis adds a footnote with the leakage count and the difference. If any |difference| > 0.01, the non-leaky numbers become the main numbers for that metric (both reported).

## Outputs
`EXP-022-ground-truth-corrections/results_c1.json`, `results_c2.json`; script `scripts/eval_exp022.py`.

## Results (run 2026-12-06 after the pre-spec commit `3e5bbbb`; script `scripts/eval_exp022.py`; log `runs/eval_exp022.log`)
Files: [results_c1.json](EXP-022-ground-truth-corrections/results_c1.json), [results_c2.json](EXP-022-ground-truth-corrections/results_c2.json).

### C1: external test on the truly clean BDNeuro images
Check passed: R733 reproduces EXP-014 exactly (difference 0.000 for all four policies).

| Set (n) | full | crop32 | router | **average** | average − crop32 (fold mean) |
|---|---|---|---|---|---|
| R733 (old, 733) | 0.779 | 0.845 | 0.821 | 0.841 | −0.004 |
| **R374 (truly clean, 374)** | **0.607** | **0.756** | 0.692 | **0.721** | **−0.034** |
| R359 (the Figshare copies, 359) | 0.933 | 0.919 | 0.927 | 0.945 | +0.026 |

Balanced accuracy, fold mean of the 5 fold models. AURC on R374: crop32 0.136, average 0.140, router 0.192, full 0.258.
- Per fold on R374 (image bootstrap, 95 % CI): crop32 0.72–0.78; average 0.67–0.76; full 0.48–0.66. Average − crop32: fold 0 −0.052 [−0.084, −0.023], fold 4 −0.099 [−0.139, −0.059]; folds 1–3 not significant (−0.025 to +0.002).
- Average policy, recall on R374 (fold mean): meningioma 0.695, glioma 0.579, pituitary 0.890. Classes: 164 meningioma, 103 glioma, 107 pituitary.
- The 359 copies scored 0.92–0.95 under every policy, so they inflated the old external result by about 9 points (crop32) to 12 points (average).
- Provenance of the 374 (EXP-017 part 1, automatic): 338 copies of Nickparvar/BRISC images that are not Figshare, 31 borderline, **5 fully new** (4 pituitary, 1 glioma); no metric on 5 images.

**Reading.**
1. The honest external number for our system is **0.72 (average) / 0.76 (crop32)**, not 0.84. The drop from in-distribution (0.949) to external is about 23 points for the average policy.
2. On truly new images, **the crop beats the average** (−0.034 fold mean, significant in 2 of 5 folds), and the full-image model is weak (0.61). On the copies the order was the reverse. This **questions ADR-0011** ("the final system averages"), which was based partly on the 733 external set. Not decided here: Kareem decides (open question).

### C2: cvind fold leakage
- **191 test slices are leaky** (their subject also appears in that fold model's training or validation split). Counting the "unsure" pair as one subject changes nothing (191; both IDs are in the same fold).
- Pooled 5-fold OOF, all slices vs non-leaky slices (cluster bootstrap over subject groups):

| Metric | All | Non-leaky | All − non-leaky |
|---|---|---|---|
| EXP-002c Dice | 0.786 | 0.795 | −0.009 [−0.020, −0.001] |
| EXP-002a Dice (fair baseline) | 0.508 | 0.519 | **−0.011** [−0.026, −0.000] |
| SimpleCNN bal. acc | 0.733 | 0.729 | +0.005 [−0.000, +0.012] |
| ResNet-18 full | 0.928 | 0.927 | +0.002 |
| crop32 GT masks | 0.954 | 0.954 | +0.001 |
| crop32 predicted masks | 0.941 | 0.940 | +0.001 |
| average | 0.949 | 0.948 | +0.000 |

**Reading.** The leakage did not inflate the results. For classification, the changes are ≤ 0.005. For segmentation, the leaky slices are harder than average, so removing them *raises* Dice by about 0.01.
- Decision rule (pre-specified): one |difference| (EXP-002a Dice, 0.0107) is just above 0.01. So the non-leaky Dice is reported as the main number for segmentation (EXP-002c 0.795, EXP-002a 0.519), with the all-slice numbers next to it.
- All classification numbers stand, with a footnote giving the leakage count.
