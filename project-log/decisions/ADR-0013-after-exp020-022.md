# ADR-0013: Keep averaging as the delivered system; recommend class-conditional conformal at α = 0.05; skip EXP-021

- **Date:** 2026-12-06
- **Status:** accepted (Kareem: "yes I agree", after Claude's recommendations on the three open questions)

## Context
- **EXP-022 (external test on the 374 truly clean BDNeuro images):** crop32 0.756, average 0.721, full 0.607 (balanced accuracy, fold mean). The crop beats the average by 0.034, significantly in 2 of 5 folds.
  - In distribution, the average is slightly better (0.949 vs 0.941).
  - Under synthetic shift, the average had the best mean (EXP-014).
  - ADR-0011 (deliver the average) was decided before the 374-image result existed.
- **EXP-020:** no conformal method met the pre-specified success rule.
  - M1 (class-conditional) raises meningioma coverage from 0.78 to 0.87 at α 0.10, at the same marginal coverage and with no extra referrals.
  - M4 (patient-weighted) reaches the same meningioma coverage, but mainly by being more conservative overall: at α 0.10 it gives marginal coverage 0.941, which matches M0 at α 0.05 (0.943, meningioma 0.870, referral 0.032). This reading came after the run, not from the pre-spec [I].
  - At α 0.10, most referrals are empty sets.
- **EXP-021 (optional new shift types):** EXP-020 already shows that coverage collapses under noise, blur, gamma and bias field, and on real external data.

## Decision
1. **Keep ADR-0011: the delivered system averages the crop32 and full-image models.**
   - Reason: choosing the model on the external test set would turn that set into a selection set and bias it. ADR-0011 was pre-committed.
   - The external advantage of the crop is reported as a finding: synthetic shift favours averaging, real external shift favours the crop, and the full-image path does not generalise.
2. **Recommended conformal variant: M1 (class-conditional), at α = 0.05** (marginal coverage 0.936, meningioma 0.919, referral 0.055, in distribution).
   - It is presented as a data-based recommendation, **not** a certified guarantee: the pre-specified rule found no winner.
   - Coverage is described as "marginal / per class, in distribution only".
   - The demo may switch from M0 to M1 at α 0.05 in a later implementation step; this ADR does not change any code.
3. **Skip EXP-021.** The GPU time goes to Track A (A3–A5). It is revisited only if the supervisor asks for motion artefacts.

## Consequences
- **Thesis (final write-up, thesis-plan §10):**
  - the external result is reported on 374 images, with the average as the main policy and the crop beside it;
  - the conformal section reports M0 vs M1 vs M4, the failed rule and the M1 recommendation;
  - "bias field" is already among the tested shifts.
- **Track B:** EXP-021 is dropped; B3 (thesis integration) is the only remaining B session.
- **Demo:** an optional later change (M1 at α 0.05) needs its own small code step, tests and a check of the demo outputs.
