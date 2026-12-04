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
