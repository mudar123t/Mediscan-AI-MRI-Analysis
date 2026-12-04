# EXP-013 — Controls requested by the second thesis review

- **Status:** pre-specified 2026-12-04, **before any code or result**, committed first (`c42bdc5`). **Run 2026-12-04: (a) passes its pre-stated test, but the effect beyond mixing is small; (c) reproduces crop32.**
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

## Run
- `scripts/eval_exp013.py` → [results.json](EXP-013-review2-controls/results.json); log `runs/eval_exp013.log`.
- CPU, a few minutes; 1,000 random draws; 2,000 patient-bootstrap resamples for (b).

## Results (a) — random router with matched crop share [V]
| Statistic | Router | Random router: mean [2.5 %, 97.5 %] | Fraction of draws ≥ router |
|---|---|---|---|
| Worst case over 13 conditions | **0.607** | 0.600 [0.594, 0.606] | 0.017 |
| Mean over 13 conditions | **0.813** | 0.804 [0.802, 0.805] | < 0.001 |
| Clean test | 0.935 | 0.932 [0.929, 0.935] | 0.017 |
| External, 733 images (fold mean) | 0.821 | 0.815 [0.811, 0.818] | < 0.001 |

- Fixed views for reference: worst case crop 0.535, full 0.581; mean crop 0.801, full 0.792.
- **Reading (pre-stated rule):** the router's worst case and mean both exceed the 97.5th percentile of the random router, so **the quality signal contributes beyond mixing**.
- **But the size matters:**
  - Most of the robustness gain over the fixed views comes from *mixing* the two views. The random mixture already reaches a worst case of 0.600 against 0.535 / 0.581.
  - The signal adds about **+0.007** (worst case) and **+0.009** (mean) beyond random mixing at the same crop share.
  - Caveat: the control matches the router's crop share *per condition*. That share itself drops under strong noise because u rises, so the signal's effect on *how much* to route is credited to the control. The control is therefore conservative.
  - The p-values reflect the randomness of the assignment only, not patient resampling.
- **Per fold (clean test):**

| Fold | τ | Val crop share | Test crop share | Router | Crop32 | Full |
|---|---|---|---|---|---|---|
| 0 | −∞ | 0.00 | 0.00 | 0.943 | 0.968 | 0.943 |
| 1 | 0.018 | 0.18 | 0.15 | 0.913 | 0.918 | 0.917 |
| 2 | 0.010 | 0.02 | 0.03 | 0.930 | 0.945 | 0.930 |
| 3 | 0.254 | 0.90 | 0.84 | 0.948 | 0.939 | 0.965 |
| 4 | 0.447 | 0.94 | 0.92 | 0.946 | 0.935 | 0.899 |

## Results (b) — per-class recall, clean test [V]
| Policy | Meningioma | Glioma | Pituitary |
|---|---|---|---|
| Crop32 | 0.897 [0.835, 0.945] | 0.966 [0.946, 0.984] | 0.960 [0.923, 0.987] |
| Full | 0.860 [0.794, 0.914] | 0.955 [0.934, 0.974] | 0.970 [0.942, 0.991] |
| Router | 0.871 [0.809, 0.921] | 0.962 [0.942, 0.979] | 0.972 [0.950, 0.990] |

- Router − crop32, meningioma: **−0.025 [−0.049, −0.002]**. All other per-class differences are n.s.
- Confusion matrices (rows = true meningioma / glioma / pituitary):
  - crop32: [[635, 30, 43], [29, 1377, 20], [20, 17, 893]];
  - full: [[609, 49, 50], [62, 1362, 2], [23, 5, 902]];
  - router: [[617, 46, 45], [49, 1372, 5], [19, 7, 904]].
- Meningioma is the weakest class for every policy. Its errors go to both other classes.

## Results (c) — validation-only margin choice [V]
- Mean validation bal. acc (GT views, selection metric): masked 0.883, crop0 0.907, crop8 0.936, crop16 0.952, **crop32 0.963**, full 0.951.
- **crop32 is chosen on validation data alone** → the margin choice does not depend on test folds.

## Conclusions
1. **The robustness gain is real but mostly comes from combining the two views.** The quality signal adds a small, consistent improvement on top: worst case +0.007, mean +0.009, external +0.006 over a matched random mixture. The thesis must state this split honestly.
2. Per class, the router trades a little meningioma recall against the crop. Meningioma remains the weakest class.
3. The 32 px margin is reproduced without test data.
