# EXP-012 — Post-review checks: router objective and mirrored external duplicates

- **Status:** pre-specified 2026-12-04, **before any code or result**. This file is committed first.
- **Why:** the independent review of thesis chapters 1–3 ([thesis-review-ch1-3.md](../thesis-review-ch1-3.md), points 4 and 7) asked:
  - whether the router result depends on choosing τ₁ by AURC rather than by accuracy;
  - whether the BDNeuro duplicate audit missed **mirrored or rotated** copies of Figshare slices (thumbnail correlation is not invariant to flips).
- **Kareem:** "for 3 do them no problem" (2026-12-04).
- **Status of the results:** both are **post-hoc sensitivity checks**. The frozen EXP-006/006b/008/009 results stay primary. No other variant is tried.
- **Compute:** CPU only, minutes. No retraining, no new GPU inference: the stored per-slice outputs of EXP-006 (clean), EXP-008 (shift) and EXP-009 (external) are reused.

## A. τ₁ chosen by validation balanced accuracy
- **Rule:**
  - Same candidates as the frozen rule: quantiles 0..1 of u (51 points) plus ±∞.
  - Same score (`ens:disagree`), same per-fold validation frame.
  - τ₁ is the candidate with the **highest validation balanced accuracy** of the routed prediction. Ties go to the larger τ₁ (more crop), as in the frozen rule.
  - Everything else is fitted exactly as before (`policy_eval.fit_params(va, score, tau1=…)`): temperatures, combined regression, conformal q.
- **Policy name:** `router(balacc)`.
- **Reported, with the same estimators as EXP-006b:**
  - **in distribution:** bal. acc and AURC of `router(balacc)` vs the frozen router, crop32 and full; paired patient bootstrap, 2,000 resamples;
  - **shift:** worst case and mean over the 13 EXP-008 conditions, with the same resample in every condition;
  - **external:** per fold model set, image-level bootstrap, plus the fold mean;
  - the per-fold τ₁ and crop shares.
- **Pre-stated reading:**
  - "The robustness conclusion does not depend on the objective" if `router(balacc)` worst-case bal. acc − crop32 has a 95 % CI above 0.
  - Otherwise the thesis reports that the robustness gain depends on the AURC objective.

## B. Mirrored / rotated duplicates in the BDNeuro clean set
- **Data:** the same 64 × 64 area-downsampled, mean-centred, L2-normalised thumbnails as `scripts/prepare_bdneuro.py`.
- **Method:**
  - For each of the 3,030 **clean** BDNeuro images (EXP-009 audit), compute the maximum Pearson correlation with all 3,064 Figshare slices **over the 8 dihedral transforms** of the BDNeuro image: identity, 3 rotations, 2 flips, transpose and anti-transpose.
  - The identity reproduces the original audit (check: every clean image stays < 0.90 under the identity).
- **Flags (same thresholds as EXP-009):**
  - **mirrored duplicate** = maximum over the non-identity transforms ≥ 0.96;
  - **mirrored ambiguous** = 0.90–0.96.
- **Report:** counts per class; the nearest Figshare patients and label agreement for the flagged images.
- **If any image is flagged:** re-report the EXP-009 external results (all policies, fold mean and per fold, image-level bootstrap) on the clean images that are not flagged, next to the original numbers.
- **Pre-stated reading:** if the change in fold-mean bal. acc is within ±0.005 for every policy, the external conclusions stand. Otherwise the thesis uses the re-filtered numbers as primary and reports both.

## Results
*(to be added after the run)*
