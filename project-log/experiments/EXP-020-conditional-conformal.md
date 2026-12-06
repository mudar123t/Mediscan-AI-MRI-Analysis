# EXP-020: Does conformal referral keep its promised coverage for each class, each mask-quality level and each patient? (proposal B)

**Status:** PRE-SPECIFICATION (session B1, 2026-12-06), **APPROVED by Kareem 2026-12-06 ("Approve, run B2")** and frozen by the commit that records this line. Nothing below has been computed; only the input inventory was run (counts).
**Branch:** `research/b-conditional-conformal` (from `research/a-fm-exposure` at `5e0481b`, so it includes EXP-022). **Seed:** 20. CPU only, from stored outputs; no model is retrained.

## Background and question
- The system refers a slice to a human when its conformal prediction set is not a single class. Split-conformal LAC (Angelopoulos & Bates, `angelopoulos2021gentle`) guarantees only **marginal** coverage: on average over all slices, P(true class ∈ set) ≥ 1 − α.
- EXP-006 found marginal coverage ≈ 1 − α but **meningioma coverage only about 0.75 at α = 0.1** (router probabilities). Coverage also collapsed under shift (EXP-008).
- **Question (RQ-B):** can referral keep its coverage per class, per mask-quality level and per patient, using only stored outputs? What does that cost in set size and referral rate?
- **Prior work to position against:** Lu et al. 2022 (`lu2022fair`, group-conditional "fair" conformal in medical imaging); Nguyen et al. 2026 (seg-guided crop + conformal deferral on Figshare, slice-level conformal; our earlier novelty check). The B2 session also searches for cluster/hierarchical conformal methods before claiming anything about M4 [UNVERIFIED: no such paper has been opened yet].

## Inputs (inventory checked 2026-12-06: all present and aligned)
- Per fold k (5 folds): stored EXP-003 logits for crop32 (predicted masks) and full (GT views = the image), EXP-005 `ens:disagree` scores, for the validation split (calibration; 542–679 slices, 45–48 patients) and the test split (pooled 3,064 slices, 233 patients). No NaN scores.
- The 13 EXP-008 conditions (`clean_s0` + noise, blur, gamma, bias × severities 1–3), each fold model on its own test fold (`runs/exp008_shift/`).
- External: BDNeuro **R374** (EXP-022; 374 images, no patient IDs) from `runs/exp009_external/`.
- Temperatures: fitted per fold on the validation split, as in all earlier experiments (`policy_eval.fit_params`).

## Base classifiers (probabilities fed to every method)
- **average** (ADR-0011 delivered policy) and **crop32** (best external model in EXP-022). Both are reported; neither is preferred in advance (ADR-0011 is open after EXP-022). The router is dropped (negative in EXP-006/014).

## Methods (all use the LAC score s = 1 − p_y and the finite-sample quantile ⌈(n+1)(1−α)⌉/n)
- **M0, LAC marginal:** one threshold per fold model (current method).
- **M1, class-conditional (Mondrian by true class):** one threshold per class, from that class's calibration slices; a class k enters the set if 1 − p_k ≤ q_k.
- **M2, mask-quality conditional:** `ens:disagree` tertile cut-offs fitted on the fold's calibration split; one threshold per tertile. The tertile is known at test time, because no label is needed.
- **M3, class × quality** (exploratory): Mondrian over 9 cells (about 40–110 calibration slices per cell). Reported, not used for the decision.
- **M4, patient-clustered:** a weighted quantile in which each calibration patient has total weight 1, spread equally over its slices. This targets exchangeability at patient level, where slice-level LAC assumes it at slice level.
- **Sensitivity (all methods):** temperature and conformal thresholds fitted on disjoint patient halves of the validation split (seed 20). This checks the reuse of the validation data.

## Outcomes
For α ∈ {0.10, 0.05}, per base classifier and method:
- coverage: marginal; per class; per `ens:disagree` tertile (test slices binned with the calibration cut-offs); per patient (mean of per-patient coverage, and the share of patients with coverage < 1 − α);
- **worst-group coverage** = minimum over the 3 classes and the 3 tertiles (6 groups);
- efficiency: mean set size, singleton rate, **referral rate** = 1 − singleton rate, empty-set rate, accuracy on the answered (singleton) slices;
- **shift:** the same per condition; the worst-condition marginal coverage and worst-condition worst-class coverage;
- **external R374:** marginal and per-class coverage, set size, referral rate (fold mean and per fold).

## Statistics
- In distribution and under shift: pooled out-of-fold test, patient-bootstrap CIs (2,000 resamples, seed 20). The bootstrap is paired across methods.
- External: image bootstrap within each fold model, then the fold mean.

## Decision rule (primary analysis: in distribution, α = 0.10, both base classifiers)
- A conditional method (M1, M2 or M4) **succeeds** if both hold:
  1. its worst-group coverage has a lower 95 % bound ≥ 1 − α − 0.03 (= 0.87);
  2. its worst-group coverage is higher than M0's (the paired-difference CI excludes 0).
- **Recommendation:** among the successful methods, the one with the smallest mean set size. Ties within 0.05 in set size go to the simpler method (M1 < M2 < M4).
- If no method succeeds, B reports that conditional guarantees cannot be had at this calibration size. A power note: about 112–167 meningioma slices per fold.
- Shift and external results are descriptive. No method is expected to hold coverage under shift, because exchangeability is broken; the size of the gap is the result.

## Outputs (B2)
- `src/mediscan/conformal.py` (small pure functions: weighted and Mondrian quantiles, sets, metrics) with tests; `scripts/eval_exp020.py`;
- `EXP-020-conditional-conformal/results.json` and figures (coverage per group by method; coverage under shift);
- runtime: minutes on the CPU [I].

## Limits (stated in advance)
- The calibration split per fold is small (about 45 patients), so class × quality cells are thin (M3 exploratory only).
- R374 has no patient IDs (no patient-level outcome externally), and its provenance is the Kaggle composite (EXP-017).
- The temperatures come from the same validation data unless the split-half sensitivity is used.
