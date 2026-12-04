# EXP-014 — Averaging baseline and referral under shift

- **Status:** pre-specified 2026-12-04, **before any code or result**. This file is committed first.
- **Why:**
  - Review 3, point 3: if most of the robustness comes from combining the two inputs, the obvious competitor is to average the two classifiers' calibrated probabilities on every slice.
  - Review 3, point 8: referral and coverage under corruption were never reported.
- **Kareem:** "go with your recommendations … run the baseline, fix and push" (2026-12-04).
- **Status of the results:** post-hoc, CPU only, from stored outputs (EXP-006 clean, EXP-008 shift, EXP-009 external with the EXP-012 B filter). No retraining. No other variant is tried.

## (a) `average` policy
- p_avg = ½ (p_crop32 + p_full), using each view's temperature-scaled probabilities with the per-fold temperatures fitted on validation (as in `policy_eval.fit_params`). Prediction = argmax p_avg; confidence = max p_avg.
- Empty predicted mask: the crop view already falls back to the full image (EXP-003), so p_avg = p_full there.
- **Reported, with the same estimators as EXP-006b:**
  - **in distribution:** bal. acc and AURC of average, router, crop32, full; paired patient bootstrap (2,000); differences average − router, average − crop32, average − full;
  - **shift:** worst case and mean over the 13 EXP-008 conditions (same resample in every condition), with the same differences;
  - **external** (733 images): fold mean and per fold for average, router, crop32, full; image-level bootstrap per fold.
- **Pre-stated reading:**
  - If average ≥ router on worst-case and mean bal. acc (the CI of the difference includes or exceeds 0 in favour of average), the thesis states that a simple average is at least as robust, and that routing's advantage is interpretability and cost (one classifier per slice), not accuracy.
  - If the router is better with a CI above 0, routing is supported over averaging.

## (b) Referral and coverage under shift
- For each of the 13 conditions, at α = 0.1 and 0.05, for router, crop32 and full, from the stored EXP-008 outputs through `policy_eval.apply_params` (conformal q fitted on clean validation):
  - empirical coverage;
  - referral rate (set size ≠ 1);
  - accuracy on the answered slices;
  - base accuracy of the same policy (all slices).
- Pooled over the 5 folds; descriptive (no CIs).

## Run
- `scripts/eval_exp014.py` → [results.json](EXP-014-averaging-baseline/results.json); log `runs/eval_exp014.log`. CPU, minutes.

## Results (a) — averaging baseline [V]
**In distribution (3,064 slices):**

| Policy | Bal. acc [95 % CI] | AURC |
|---|---|---|
| full | 0.928 [0.903, 0.949] | 0.0203 |
| crop32 | 0.941 [0.916, 0.961] | 0.0097 |
| router | 0.935 [0.912, 0.953] | 0.0089 |
| **average** | **0.949 [0.926, 0.966]** | **0.0088** |

- average − router: bal. acc **+0.013 [+0.005, +0.022]**, AURC −0.0001 [−0.004, +0.007].
- average − crop32: +0.008 [−0.004, +0.020] (n.s.).
- average − full: +0.020 [+0.010, +0.031].

**Shift, 13 conditions:**

| Policy | Worst bal. acc | Mean bal. acc | Worst AURC | Mean AURC |
|---|---|---|---|---|
| full | 0.581 | 0.793 | 0.242 | 0.090 |
| crop32 | 0.535 | 0.801 | 0.324 | 0.090 |
| router | **0.607** | 0.813 | 0.192 | 0.072 |
| average | 0.594 | **0.818** | 0.194 | **0.062** |

- average − router: worst −0.0125 [−0.030, +0.004] (n.s.); mean +0.005 [−0.004, +0.015] (n.s.); mean AURC **−0.0098 [−0.019, −0.001]**.
- average − crop32: worst +0.060 [+0.043, +0.098]; mean +0.017 [+0.008, +0.027].
- average − full: worst +0.013 [−0.020, +0.052] (n.s.); mean +0.026 [+0.017, +0.034].

**External, 733 images:**
- Fold mean bal. acc: full 0.779, crop32 0.845, router 0.821, **average 0.841**. AURC: average **0.048** (crop32 0.063, router 0.071, full 0.097).
- average − router per fold: +0.048, +0.022, +0.068, −0.005, −0.033. The average is better in 3 of 5 folds (CIs above 0) and worse in fold 4.

**Pre-stated reading:**
- On the worst case the CI of average − router includes 0; on the mean bal. acc and the in-distribution accuracy the average is equal or better.
- → **"A simple average of the two classifiers is at least as accurate and as robust as the router. Routing's advantage is not accuracy; it lies in interpretability (one input, a stated reason) and cost (one classifier per slice)."**
- The router keeps the best point estimate of the worst case (0.607 vs 0.594, n.s.).

## Results (b) — referral under shift (α = 0.1) [V]
| Condition | Router coverage | Referred | Acc. answered | Acc. all |
|---|---|---|---|---|
| clean | 0.887 | 8.6 % | 0.971 | 0.944 |
| noise s1 / s2 / s3 | 0.735 / 0.588 / 0.402 | 20.9 / 32.7 / 51.3 % | 0.929 / 0.873 / 0.826 | 0.853 / 0.765 / 0.679 |
| blur s1 / s2 / s3 | 0.814 / 0.566 / 0.336 | 14.7 / 36.7 / 58.9 % | 0.955 / 0.895 / 0.818 | 0.905 / 0.792 / 0.699 |
| gamma s1 / s2 / s3 | 0.858 / 0.767 / 0.530 | 10.4 / 17.3 / 36.0 % | 0.958 / 0.927 / 0.829 | 0.924 / 0.871 / 0.720 |
| bias s1 / s2 / s3 | 0.885 / 0.881 / 0.877 | 8.9 / 9.6 / 9.5 % | 0.972 / 0.974 / 0.969 | 0.944 / 0.947 / 0.939 |

- **Coverage is not maintained under shift** (down to 0.34 at blur s3). The calibration assumes exchangeability, which corruption breaks.
- **The referral rate rises strongly with severity** (up to 59 %). Accuracy on the answered slices stays 8–14 points above the accuracy on all slices.
- The system therefore signals its own degradation, but it does not keep its coverage guarantee. This is consistent with Nguyen et al. 2026.

## Conclusions
1. **The averaging baseline is the strongest policy overall:** the best in-distribution accuracy (0.949), the best mean under shift and the best AURC; externally second only to the crop (0.841 vs 0.845). **The router does not beat it** except for an n.s. edge in the worst case.
2. The contribution must be reframed. Segmentation-quality-aware routing is a **negative result against a simple ensemble**. What holds:
   - combining the crop and full-image views is what makes the system robust;
   - the quality signal adds a little over random mixing (EXP-013);
   - but averaging uses both views on every slice and does better.
3. Referral does respond to shift (referral rises with severity), but the coverage guarantee breaks under shift.

## Follow-up (ADR-0011) — conformal referral of the delivered average [V results_conformal_average.json]
- Post-hoc reporting for the chosen policy. Same LAC procedure, q fitted on each fold's validation set (`policy_eval` now fits `average@α`).
- **Clean test:**
  - α = 0.1: coverage 0.886 (meningioma 0.781 / glioma 0.914 / pituitary 0.923), referred 10.0 % (all empty sets), accuracy on the answered slices **0.984** vs 0.958 on all slices.
  - α = 0.05: coverage 0.944 (0.871 / 0.964 / 0.968), referred 3.0 %, accuracy on answered 0.971 vs 0.958.
- **Shift (α = 0.1):**
  - coverage falls to 0.29 (blur s3) and 0.35 (noise s3);
  - the referral rate rises to 66 % / 59 %;
  - the accuracy on the answered slices stays 8–19 points above the accuracy on all slices;
  - bias field: coverage ≈ 0.88, referred ≈ 11 %.
- **Demo:** `src/mediscan/demo.py` and `app/demo_app.py` now show the averaged prediction and its conformal decision; u is shown as a mask-quality note. `tests/test_demo.py` was updated (80 tests pass). `app/params_fold3.json` was re-exported (τ unchanged 0.2540; it adds `average@α`). The new thesis figure `images/fig_demo_cases` comes from the real code path (`scripts/make_demo_case_figure.py`); the referred-meningioma example is still referred.
