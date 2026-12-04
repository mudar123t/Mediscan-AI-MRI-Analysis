# Thesis review 2: full first draft (2026-12-04)

- **Reviewer:** an independent agent acting as supervisor and jury member. It saw only the draft (text + page images), the Writing Guideline, the evaluation form and the Scope document. No logs, no web.
- **Estimate:**
  - writing 82–88 → 90–94 after fixes;
  - project study 85–91 → 90–95;
  - overall about 84–90 now (BA/AA borderline), AA realistic after revision.

## Triage (Claude, checked against the logs)
| # | Point | Valid? | Action |
|---|---|---|---|
| M1 | The external headline 0.845 is the crop, not the delivered router (0.821); robustness holds only for synthetic shift | yes | Report the router 0.821 as the system's external result; restrict the robustness claim to synthetic corruptions; soften "direct answer" (6.1) |
| M2 | No control: τ varies by fold, so the gain may come from *any* crop/full mixture | **yes, important** | New CPU analysis: a random router with the same per-fold crop rate (many draws) + a per-fold table (τ, crop rate, bal. acc). Pre-specify first |
| M3 | Fragile stats: worst − full CI lower bound +0.001; no CI for the mean; no multiplicity correction; 8.1 overclaims | yes | Add mean CIs (they exist in EXP-006b for the differences: mean bal. acc router − crop32 +0.012 [−0.001, +0.025] n.s.; − full +0.020 [+0.011, +0.030]); label exploratory / Holm; soften the Summary and 8.1 |
| M4 | The 32 px margin, the crop branch and the criterion were informed by pooled test-fold analyses | partly | Limitation in 6.3; optional check that validation-only selection picks the same margin |
| M5 | Inconsistent numbers | yes: inflation 10.9–24.9 (not 6–25 vs clean50: 0.909−0.800=0.109, …); coverage gap 1.3–2.0 pts (log said 0.6–1.8: wrong); 733 = 3,030 − 2,296 − 1 ambiguous; 0.95–0.97; MedSAM vs U-Net Dice 0.785 (LCC) vs 0.786 (raw); GPU resets; VRAM; Dice target; pre-spec count | Fix every one in the text |
| M6 | "The semester-1 methods reach 0.733" is misleading (SimpleCNN on the full image, not the masked pipeline) | yes | Reword to "the semester-1 classifier (full image)"; optional short GPU run: SimpleCNN on the masked region from the semester-1 U-Net masks |
| M7 | SE design thin: no UML, no test plan/coverage, no requirement-outcome table; F4 not measurable | yes | Component + sequence diagrams, test-plan table (+ coverage % if pytest-cov is added), requirements-verification table; F4 criterion |
| M8 | No per-class results for the final system | yes | Per-class recall / confusion for crop and router from the stored outputs (CPU) |
| M9 | Grad-CAM "explains why the crop works" without area normalisation | yes | Drop the causal claim, or normalise by area share |
| M10 | "Different hospital" not shown for the 733 | yes | "Not copies of Figshare"; add per-fold CIs to Table 5.8 (in results_b_ci.json) |
| M11 | Guideline/scope: Fig 1.2 caption split; no appendices cover; App. B numbering 7–11; the schedule should cover both semesters | yes | Builder/text fixes; add semester-1 WPs to the grid |
| minor | Fig 5.4 "router+combined" unexplained; Fig 5.2 colour vs caption; print readability; "tumour" in Fig 5.6; p = 0.74 method; acc vs bal. acc in referral; abbreviations/symbols missing; preface date layout; 6.3 citation; uncited basics/tools; reference consistency; layout gaps; 5.8 wording; 6.2 argument; 1.5 multiplicity sentence | mostly yes | Fix in the revision |

## Follow-up 2026-12-04 — [EXP-013](experiments/EXP-013-review2-controls.md) (Kareem: "go with a, b and c, add pytest-cov")
- **(a) Random router with a matched crop share:** the router beats the 97.5th percentile for worst case and mean (pre-stated test passed). But a random mixture already reaches a worst case of 0.600, so **most of the robustness comes from combining the views**. The signal adds about +0.007 (worst case) and +0.009 (mean), and +0.006 externally. **The thesis claim must be reworded accordingly.**
- **(b) Per class:** router − crop32 meningioma recall −0.025 [−0.049, −0.002]; meningioma is the weakest class for every policy.
- **(c) Validation-only selection picks crop32** (0.963 vs full 0.951).
- **pytest-cov 6.0.0 added** (dev dependency, requirements, lock). Coverage of `mediscan` with data + GPU present: **66 %** (1,346 statements). Untested: `pipeline.py` (0 %), `policy_eval.py` (45 %), and the legacy-style modules `dataset_cls`, `dataset_seg`, `preprocessing`, `segmentation/losses`, `segmentation/metrics`, `utils/optim`, `classification/metrics` (0 %).

## Status 2026-12-04 (late)
All major and most minor points applied in thesis revision 2 (see CHANGELOG). Not done: re-rendering Fig. 5.6 with American spelling (EXP-010 script output); reference-list style harmonisation beyond the corrected entries; the citation of software libraries.
