# EXP-012 — Post-review checks: router objective and mirrored external duplicates

- **Status:** pre-specified 2026-12-04, **before any code or result**, committed first (`a68f5aa`). **Run 2026-12-04: A passes its pre-stated test; B finds 2,296 mirrored duplicates in the external "clean" set → the external results change (see B).**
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

## Run
- **Code:**
  - `src/mediscan/router.py`: `fit_tau1(..., objective="balacc")`, with 2 new tests (full suite: 80 pass).
  - `scripts/eval_exp012a.py`, a copy of `eval_exp006b.py` with the τ₁ rule swapped.
  - `scripts/eval_exp012b.py` (dihedral audit + re-filtered fold means).
  - `scripts/eval_exp012b_ci.py` (bootstrap CIs on the remaining images).
- **Logs:** `runs/eval_exp012a.log`, `runs/eval_exp012b.log`, `runs/eval_exp012b_ci.log`.
- **Outputs:** `EXP-012-review-checks/results_a.json`, `results_b.json`, `results_b_ci.json`, `mirrored_flags.csv`.
- **Deviation:** a follow-up script (`eval_exp012b_ci.py`) adds bootstrap CIs and a threshold control. Both are reporting details that the pre-spec asked for ("re-report … image-level bootstrap"); no rule was changed.

## Results A — τ₁ by validation balanced accuracy [V results_a.json]
- **τ₁ per fold (frozen → balacc):**
  - fold 0: −∞ → 0.465 (val crop share 0.00 → 0.96);
  - fold 1: 0.018 → 0.027;
  - fold 2: 0.010 → 0.010;
  - fold 3: 0.254 → 0.051;
  - fold 4: 0.447 → 0.042.
- **In distribution:**
  - router(balacc) bal. acc 0.9356 [0.914, 0.954] vs frozen router 0.9352: Δ +0.0003 [−0.008, +0.009];
  - AURC 0.0102 vs 0.0089: Δ +0.0013 [−0.001, +0.004].
- **Shift, 13 conditions:**
  - worst-case bal. acc 0.599 [0.571, 0.619] (frozen 0.607, crop32 0.535, full 0.581);
  - **router(balacc) − crop32 worst case +0.064 [+0.038, +0.099]** → the pre-stated test passes;
  - − full worst case +0.017 [−0.008, +0.041] (n.s.; frozen +0.025 [+0.001, +0.063]);
  - mean bal. acc 0.805, which is −0.008 [−0.016, −0.0004] vs the frozen router;
  - mean AURC +0.010 [+0.005, +0.017] vs the frozen router.
- **External** (all 3,030 images, i.e. before the B filter): fold mean 0.920 (frozen 0.922, crop32 0.931, full 0.904).
- **Reading:**
  - **The robustness gain over the crop does not depend on the objective.**
  - The AURC rule is slightly better than the accuracy rule on mean shift performance and AURC. That supports the frozen choice; it does not mean the choice was tuned on test data.
  - The advantage over the full image in the worst case is small and objective-dependent.

## Results B — mirrored duplicates in the BDNeuro "clean" set [V results_b.json, results_b_ci.json]
- **Identity check:** the maximum correlation of the clean set under the identity is 0.8999 < 0.90. This reproduces the EXP-009 audit.
- **Flagged:**
  - **2,296 of the 3,030 "clean" images are mirrored duplicates** (correlation ≥ 0.96 under a non-identity transform); 1 more is ambiguous.
    - By class: glioma 1,089 (+1), meningioma 602, pituitary 605.
    - Transforms: left-right flip 1,928, up-down flip 368, transpose 1.
  - The flagged images match **229 of the 233 Figshare patients**, with **99.6 %** label agreement.
  - **2,296 of the 2,297 have correlation ≥ 0.99** (median 0.99994): they are exact mirrored copies, not look-alikes.
- **Threshold control:** a flipped Figshare slice vs *other* Figshare patients reaches at most 0.959 (left-right) and 0.923 (up-down); unflipped, 0.952. So 0.96 still separates copies from different patients.
- **What it means:** together with EXP-009, BDNeuro contains **≥ 3,978 copies of Figshare slices** (1,682 direct + 2,296 mirrored) among its 5,154 glioma/meningioma/pituitary images. Only **733** (290 glioma / 260 meningioma / 183 pituitary) are not copies under any of the 8 dihedral transforms.

**External results on the 733 images** (each fold model set; image-level bootstrap, 2,000 resamples):

| Fold models | Crop share | crop32 | router | full | router − crop32 | router − full |
|---|---|---|---|---|---|---|
| 0 | 0.00 | 0.845 [0.818, 0.872] | 0.783 | 0.783 | −0.062 [−0.090, −0.034] | 0 |
| 1 | 0.21 | 0.838 | 0.822 | 0.808 | −0.016 [−0.040, +0.009] | +0.014 [+0.003, +0.026] |
| 2 | 0.05 | 0.842 | 0.791 | 0.789 | −0.050 [−0.079, −0.023] | +0.003 [0.000, +0.007] |
| 3 | 0.85 | 0.852 | 0.860 | 0.799 | +0.008 [−0.005, +0.020] | +0.061 [+0.038, +0.084] |
| 4 | 0.92 | 0.850 | 0.850 | 0.719 | 0.000 [−0.012, +0.013] | +0.132 [+0.103, +0.160] |
| **Fold mean** | | **0.845** | **0.821** | **0.779** | −0.024 | +0.042 |

- On all 3,030 images the fold means were: crop32 0.931, router 0.922, full 0.904, oracle 0.960. On the 733: 0.845 / 0.821 / 0.779 / 0.896.
- AURC fold mean on the 733: crop32 0.063, router 0.071, full 0.097.
- **Pre-stated reading:** the change far exceeds ±0.005, so **the 733-image numbers become the primary external result**; the 3,030-image numbers are reported as contaminated.

## Conclusions
1. **The router's robustness claim survives the change of objective** (A).
2. **The external result was inflated by mirrored copies of our own training data** (B):
   - True external balanced accuracy is about **0.85 (crop)**, not 0.93; generalisation to a new hospital is weaker than reported.
   - The ranking crop > router > full is unchanged. The router never significantly beats the crop externally (it is significantly worse in 2 of 5 fold sets, where τ₁ sends most images to the full view). It is never worse than the full image and significantly better in 3 of 5 fold sets.
3. **The dataset finding is strengthened:** about 77 % of BDNeuro's tumour images (3,978 of 5,154) are direct or mirrored copies of Figshare slices.
4. **Documents to correct:** EXP-009, EXP-011 part D (its external numbers used the 3,030 set), results-summary, presentation-bank, README, thesis chapters 1/3 and the slides. The earlier "1,682 duplicates" statements become "1,682 direct + 2,296 mirrored".

