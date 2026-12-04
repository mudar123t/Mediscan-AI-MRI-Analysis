# ADR-0011 — Deliver the averaging ensemble; routing becomes a studied question

- **Date:** 2026-12-04
- **Context:** [EXP-014](../experiments/EXP-014-averaging-baseline.md) shows that averaging the calibrated probabilities of the crop32 and full-image classifiers is at least as good as the segmentation-quality-aware router:
  - in distribution: 0.949 vs 0.935 (+0.013 [+0.005, +0.022]);
  - mean under shift: 0.818 vs 0.813 (n.s.);
  - mean AURC: lower (−0.010, CI < 0);
  - external fold mean: 0.841 vs 0.821.
  
  The router is ahead only on the worst case (0.607 vs 0.594, n.s.). [EXP-013](../experiments/EXP-013-review2-controls.md) had already shown that most of the router's robustness comes from combining the views.
- **Options:**
  - (A) deliver the average, routing as a studied question;
  - (B) keep the router;
  - (C) average + router as an explanation.
- **Decision (Kareem, 2026-12-04):** **(A).** The delivered system averages the two classifiers; the conformal referral uses the averaged probabilities. Quality-aware routing is reported as a pre-planned research question with an honest negative answer against the averaging baseline.
- **Consequences:**
  - `policy_eval` gains an `average` policy (calibrated mean of crop32 + full, its own conformal threshold). Existing policies are unchanged.
  - The demo shows the averaged prediction and its conformal decision; the mask-quality score is shown as information.
  - The demo parameters are re-exported (same released weights).
  - Thesis: title, summary, Ch. 1, 3–8 and the ÖZET are reframed. README updated.
