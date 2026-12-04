# EXP-013 — Controls requested by the second thesis review

- **Status:** pre-specified 2026-12-04, **before any code or result**. This file is committed first.
- **Why:** the second independent review ([thesis-review-full-draft.md](../thesis-review-full-draft.md)) asked:
  - **M2:** whether the router's robustness gain comes from the quality signal or merely from mixing crop and full-image predictions;
  - **M8:** for per-class results of the final system;
  - **M4:** whether the 32 px crop margin would also be chosen on validation data alone.
- **Kareem:** "go with a, b and c" (2026-12-04).
- **Status of the results:** post-hoc controls, CPU only, from stored outputs (EXP-006 clean, EXP-008 shift, EXP-009/012 external, EXP-003 run summaries). No retraining. No other variant is tried.

## (a) Random-router control
- **Control policy `random-router`:** for each fold k and each condition c (clean + 12 EXP-008 conditions), send to the crop a uniformly random subset of the test slices **of the same size** as the frozen router's crop set in (k, c); the rest get the full image. The crop share is therefore matched exactly per fold and per condition, and only *which* slices are routed differs.
- **Draws:** 1,000 random draws, seed 0 (`np.random.default_rng([13, draw])`).
- **Statistics per draw:**
  - balanced accuracy in every condition;
  - worst case and mean over the 13 conditions;
  - on the external set (733 images, EXP-012 B filter), the fold-mean balanced accuracy (crop share matched per fold).
- **Reported:**
  - the frozen router's values;
  - the random-router distribution (mean and 2.5–97.5 % range);
  - the one-sided fraction of draws ≥ the router (empirical p).
- **Also reported:** a per-fold table with τ, val crop share, clean test crop share, and the balanced accuracy of the router, crop and full image (clean test).
- **Pre-stated reading:**
  - If the router's worst case **and** mean exceed the 97.5th percentile of the random router, the quality signal contributes beyond mixing.
  - If they fall inside the random range, the gain is attributed to mixing, and the thesis says so.

## (b) Per-class results (clean test, pooled 5 folds)
- For crop32, full and router:
  - the confusion matrix (counts);
  - per-class recall with patient-bootstrap 95 % CIs (2,000 resamples, as before);
  - router − crop32 and router − full per-class recall differences (paired).

## (c) Validation-only choice of the crop margin
- From `runs/exp003_r18_{masked,crop0,crop8,crop16,crop32,full}/fold{k}/summary.json`, take `best_val_balanced_accuracy`: validation fold, GT-mask views, the model-selection metric.
- Average it over the 5 folds per view.
- **Pre-stated reading:**
  - If crop32 has the highest mean validation balanced accuracy among the crop margins, the margin choice is reproduced without test data.
  - Otherwise the thesis states that the 32 px choice relied on test-fold results.
