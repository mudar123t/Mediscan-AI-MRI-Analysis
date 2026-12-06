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
