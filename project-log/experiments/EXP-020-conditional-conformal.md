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

## Implementation note (written before the full run; found by a unit test)
The older `router.conformal_threshold` takes `np.quantile(level, method="higher")`. That is one order statistic above the textbook ⌈(n+1)(1−α)⌉-th score, so it is slightly more conservative. EXP-020 uses the exact rule for **all** methods, M0 included (`mediscan.conformal.weighted_threshold`, tested). M0 here is therefore "current LAC, exact quantile"; earlier EXP-006/014 numbers are not changed.

## Results (session B2, 2026-12-06; pre-spec approved and frozen in `714c28c`; script `scripts/eval_exp020.py`; log `runs/eval_exp020.log`; 2,000 patient-bootstrap resamples; runtime 7 min)
File: [results.json](EXP-020-conditional-conformal/results.json) (in distribution, 13 shift conditions, external R374, all per-fold thresholds).

**In distribution, α = 0.10** (pooled OOF, 3,064 slices / 233 patients; worst group = meningioma in every row):

| Base | Method | Marginal cov. | Meningioma (worst) cov. [95 % low] | Mean set size | Referral | Patients < 0.9 |
|---|---|---|---|---|---|---|
| average | M0 LAC | 0.885 | 0.780 [0.706] | 0.90 | 0.101 | 0.33 |
| average | M1 class | 0.890 | 0.869 [0.793] | 0.91 | 0.088 | 0.29 |
| average | M2 quality | 0.885 | 0.778 [0.705] | 0.90 | 0.099 | 0.34 |
| average | M4 patient | 0.941 | 0.870 [0.799] | 0.97 | 0.033 | 0.21 |
| crop32 | M0 LAC | 0.899 | 0.804 [0.730] | 0.92 | 0.077 | 0.29 |
| crop32 | M1 class | 0.898 | 0.869 [0.799] | 0.93 | 0.066 | 0.29 |
| crop32 | M4 patient | 0.937 | 0.866 [0.800] | 0.98 | 0.023 | 0.21 |

- Paired differences in worst-class coverage vs M0:
  - average: M1 +0.089 [+0.015, +0.115], M4 +0.090 [+0.063, +0.120], M2 −0.001 (n.s.);
  - crop32: M1 +0.065 [+0.003, +0.089], M4 +0.062 [+0.043, +0.084].
  - Referral does not rise; it falls slightly (M4: −0.07 / −0.05).
- Mask-quality tertiles are not a problem: M0 coverage is 0.877 / 0.898 / 0.883 from low to high `ens:disagree`. M2 therefore changes nothing.
- Set sizes below 1 mean that **at α = 0.10 the referrals are mostly empty sets**: the classifier is about 95 % accurate, so a 90 % target lets the method return "no class" for the least confident slices.
- α = 0.05: M0 meningioma coverage is 0.870 (average) / 0.893 (crop32); M1 gives 0.919 / 0.924; M4 gives 0.919 / 0.929. M3 (exploratory) refers about 35 % of slices.
- Split-half sensitivity (temperature and thresholds on disjoint patient halves): the same picture. M0 meningioma 0.737 / 0.782; M1 0.867 / 0.863; M4 0.873 / 0.888.

**Decision rule (pre-specified): no method succeeds.** The lower 95 % bound of worst-group coverage is about 0.79–0.80 for M1 and M4, below 0.87. Condition 2 (better than M0) holds for M1 and M4 with both bases. Recommendation per the rule: **none**.
- Reading [I]: M1 and M4 move the point estimate of meningioma coverage from about 0.78–0.80 to about 0.87. It still stays below 0.90, because slices of one patient are correlated, so neither slice-level class conditioning nor patient weighting restores exchangeability.
- The CI is wide because only about 45 patients calibrate each fold.
- This is the "no method succeeds" branch of the pre-spec: per-class guarantees cannot be certified at this calibration size, although class conditioning measurably reduces the meningioma gap at no referral cost.

**Under shift (13 conditions, α = 0.10):** every method loses coverage.
- Worst condition (blur s3) for average M0: coverage 0.284, referral 0.666. Worst-condition coverage: M0 0.28 / 0.30, M1 0.27 / 0.25, M4 0.50 / 0.48 (average / crop32).
- Worst-condition worst-class coverage ≤ 0.05 for all methods.
- Referral rises under shift (mean over conditions 0.28 for M0 average), so the sets fail "safe" by referring more, but coverage of the answered slices is not guaranteed.

**External R374 (α = 0.10, fold mean):** coverage collapses as well.

| Base | Method | Coverage | Meningioma | Glioma | Pituitary | Referral | Acc. answered |
|---|---|---|---|---|---|---|---|
| average | M0 | 0.484 | 0.426 | 0.287 | 0.763 | 0.432 | 0.852 |
| average | M1 | 0.535 | 0.629 | 0.256 | 0.658 | 0.353 | 0.830 |
| crop32 | M0 | 0.621 | 0.643 | 0.470 | 0.733 | 0.254 | 0.832 |
| crop32 | M1 | 0.649 | 0.780 | 0.445 | 0.645 | 0.197 | 0.809 |
| crop32 | M4 | 0.737 | 0.766 | 0.610 | 0.817 | 0.074 | 0.789 |

**Conclusions (for B3 / the thesis).**
1. Marginal LAC hides a meningioma coverage gap of about 0.10–0.12 at α = 0.10 (confirms EXP-006).
2. Class-conditional (M1) and patient-weighted (M4) calibration close most of that gap, with no increase in referrals. M4 also has the fewest patients below target (0.21 vs 0.33).
3. With about 45 calibration patients per fold, no method can *certify* per-class coverage; the pre-specified success rule is not met.
4. Under synthetic shift and on truly external data, no calibration variant keeps its promise; conformal referral must not be presented as a guarantee outside the calibration distribution.
5. If one variant is chosen for the demo, the data favour M1 or M4, but the rule gives no winner. **Kareem decides** (open question).
