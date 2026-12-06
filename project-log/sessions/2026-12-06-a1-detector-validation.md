# Session 2026-12-06: A1, build and validate the copy detector (EXP-016)

## Goal
Session A1 of [plan-A-B.md](../plan-A-B.md): write the detector (`src/mediscan/dedup/`), the runner `scripts/run_exp016.py` and the tests, then run the frozen EXP-016 protocol. The session ends at the A1 STOP gate.

## Actions
- Wrote `src/mediscan/dedup/`:
  - `transforms`: dihedral group, renderings, families F1–F9;
  - `panels`: gutter and 2 × 2 regions;
  - `pmcoa`: remote zip index and range fetch;
  - `embed`: SSCD, DINOv2 ViT-S/14, ResNet-50, shape bucketing, whitening;
  - `search`: pooled cosine, rules (i) and (ii);
  - `verify`: 64² dihedral correlation, SIFT + RANSAC + NCC;
  - `baselines` (B1–B5) and `metrics`.
- Also wrote `configs/exp016_detector.yaml` and `tests/test_dedup.py` (25 tests, all pass).
- EXP-016 amendment 1 (implementation notes) was written and committed before any sampling or embedding (`10e5aed`).
- PMC-OA index: 1,848,719 entries, all deflate-compressed; the central directory was read in 98 s [V]. Cached in `outputs/exp016/pmcoa_index.npz`.
- Weights:
  - SSCD `sscd_disc_mixup` torchscript, SHA-256 `9f26bd4c…db56`;
  - DINOv2 timm `vit_small_patch14_dinov2.lvd142m`, licence apache-2.0 per its Hugging Face card [V] (resolves the [U] in the pre-spec);
  - ResNet-50 torchvision IMAGENET1K_V1.
- Fetch: first attempt failed with HTTP 429 (the Hub allows 3,000 resolver calls per 5 min) → fixed in `d5e8afc`; then 3 × 10,000 entries, 357 MiB, 5.7 min.
- Build: dev = 10,000 bg + 3,600 positives + 532 HN; test = 10,000 + 3,600 + 552. The copies were checked by eye on a contact sheet.
- Embed: about 34 min for 3 models; units are about 30k per half (V-split regions included).
- Evaluate: about 40 min. Results and gate are in [EXP-016](../experiments/EXP-016-detector-validation.md#results-run-2026-12-06-session-a1-code-10e5aed--fetch-fix-d5e8afc-thresholds-frozen-122132-before-the-test-half-was-scored).

## Outcome
- **Gate FAILED on condition 2** (HN false matches 49/552, upper bound 11.5 %). Conditions 1 (core recall 0.967 [0.960, 0.973]), 3 (0 test background flags) and 4 (2.5 h) pass.
- Diagnosis [I, by eye]: only 6/49 are true false matches. The other 43 are real copies that the trap counted as false:
  - 21 are hidden Figshare copies inside the "clean" BDNeuro set;
  - 22 are Figshare IDs that share an `MR…` base.
- Exploratory: 263 of the 733 "clean" BDNeuro images have a strong SIFT match to Figshare, which puts EXP-012's 0.845 in question.
- Two real-looking PMC-OA copies were found in the dev background.
- The repair round is not started (protocol decision for Kareem).

## Open questions for Kareem
1. Repair plan (amendment 2, before any repair). Options:
   - (A, recommended) correct the HN ground truth: remove from the DB every "clean" BDNeuro image that SIFT-matches Figshare, and treat Figshare IDs with the same `MR…` base as one patient; then do the one allowed repair round on dev (re-tune (m, ν)) and re-test once, reporting both runs;
   - (B) keep the protocol, accept the failure, and STOP A;
   - (C) as A, but also review the 6 + 2 dev true false matches by eye first.
2. Label the 2 dev background flags (`outputs/exp016/flags/dev_000.png`, `dev_001.png`): real copy / not a copy / unsure.
3. The finding about BDNeuro's "clean" set affects EXP-012 and the thesis (external result 0.845). Open a separate check (eye-review a sample of the 263) now, or after A2?
4. Figshare `MR…` suffixes across cvind folds: is it worth checking whether a base is one patient (possible fold leakage in all experiments since EXP-001)?
5. F8 panels (stress test): V-split works (0.998 on dev) but costs 2.32 > 2.0. Because PMC-OA is already split into sub-figures, leave it as is (recommended), or allow gutter-only splitting as part of the repair?

## Follow-up (same day): Kareem's answers and the ground-truth audits
- Answers: (1) A, with a review (C) if better; (2) Claude labels the dev flags (both "real copy"); (3) check BDNeuro before the repair; (4) check the Figshare IDs precisely; (5) "do the better" for panels → gutter-only V-split in the repair round.
- Amendment 2 committed before any repair work (`1dfedaf`); audit and repair scripts committed (`3026984`).
- Audit results: G1 330 strong / 30 borderline / 373 none of the 733 "clean" BDNeuro images; G2 26 PID pairs to review.
- **Waiting for Kareem's labels** (review page, 96 items); then the one repair round and the one re-test.

## Repair round and close (same day)
- Kareem labelled all 96 items. The ground truth removes 359 BDNeuro copies and merges 9 same-subject PID pairs.
- Repair (dev): m 20, ν 0.85, gutter-only V-split. Re-test: core recall 0.961, HN 0/552, 0 background flags, scan ≈ 3.0 h → **gate PASS** (details in EXP-016).
- 106 tests pass.

## Open questions for Kareem (A1 STOP)
1. Accept the repaired detector for A2 (the PMC-OA scan, about 3 h stage 1 plus download and verification; announced before the run)?
2. Order: do the two new checks first (EXP-012 external recompute on the 374 truly clean images; cvind fold-leakage sensitivity), or follow the plan (B1 next)? Both are CPU-only and short [I], and both change thesis numbers.
3. Note for EXP-017: BDNeuro joins the DB only as the 374 truly clean images; BRISC and Nickparvar need the same copy audit against Figshare before the scan (they contain Figshare copies according to Uddin & Ferdouse).

## Kareem's answers at the A1 STOP
- "Do what is better" for the three questions. Decided:
  - (1) the repaired detector is used for A2;
  - (2) A2 first, then the two checks, then B1;
  - (3) BRISC and Nickparvar are copy-audited automatically before the scan; borderline cases are excluded and reviewed in A3.
- He starts A2 in a new session with no more questions. The long run (3.5–4 h) is approved.
