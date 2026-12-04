# Thesis review 3: revision 2 (2026-12-04)

- **Reviewer:** a fresh blind agent (jury role). It saw only the draft, the guideline, the evaluation form and the Scope document.
- **Score:** writing 21/25, project 39/45 → 60/70 ≈ 86 %, "AA within reach if the major issues are fixed".

## Triage (Claude, checked against the logs)
| # | Point | Valid? | Action |
|---|---|---|---|
| 1 | "The system reaches 0.941" is the crop; the router (the delivered system) is 0.935 | yes | Report the router 0.935 as the system result, crop 0.941 as "best single input"; F2 accordingly |
| 2 | The crop is not significantly better than the full image with predicted masks (+0.013 [−0.005, +0.029]) | yes | Wording in §5.3, §6.1, Table 5.11 |
| 3 | **Missing baseline: average the crop + full probabilities on every slice** | yes, important | New CPU analysis (pre-specify): the ensemble in-distribution, under shift (worst/mean) and externally |
| 4 | Oracle 0.974 = "either classifier right", a loose upper bound | yes | Reword §5.6, §6.1, §8.2 |
| 5 | +0.007 tested only over assignment draws, not patients; the bracket is not a CI | yes | Label percentile ranges; "detectable on this sample"; caution on the F4 margin |
| 6 | F4 rewritten after the fact to include the post-hoc control; F5/F1 status labels | yes | Restore F4 (fixed inputs, CI); report the control separately; F5 "< 2 points"/per class; F1 "partly passed" |
| 7 | No pre-spec record for the main study | partly: the plan commit `5471d94` (19 Nov, ADR-0007) defines the EXP-006 policies/baselines and the EXP-008 shift types before the runs; the levels were fixed in code before results [I: log says so] | Add `5471d94` to Appendix A; soften "fixed before any result" where it is only [I] |
| 8 | Safety claims beyond evidence (referral under shift not reported; accuracy on answered slices vs base) | yes | Report referral/coverage under shift (CPU, from stored outputs) and the base accuracy; tone down §6.4 |
| 9 | Under-coverage cause asserted (validation reuse) | yes | Present validation reuse **and** within-patient correlation as hypotheses |
| 10 | The semester-1 masked pipeline is not re-evaluated patient-disjointly; 0.411 vs 0.508 explanation | yes | Reword; one sentence on the different protocol (EXP-002 conclusion 3); optional GPU run (SimpleCNN masked) — ask |
| 11 | Literature comparison: Deepak 98 % gap; Nguyen Dice 0.76 as the closest reference | yes | Rewrite §6.2 |
| 12 | External per-fold wording (3 folds route mostly to full; fold 0 = full); 5,154 − 1,682 ≠ 3,030 | yes | Per-fold external table; fix wording; mention the 442 in §5.8 |
| 13 | "Review 1/2" — who are the reviewers? Assistance tools | yes | **Kareem to decide**: the reviews were AI-agent reviews; either describe them truthfully or drop the "review" wording and call the checks "added during the final revision" |
| minor | Layout gaps; bold in body text; Fig 4.3/5.3 legibility; Fig 3.2 column labels; Fig 5.6 spelling; terminology of the masked view; "one exception" + 2 items; MedSAM VRAM; MS ambiguity; ADNI/LCC/README undefined; UML unused?; symbol s; HD95 note in Table 5.2; Table 7.2 responsible column; references; score-selection tie 0.625 vs 0.623; total GPU time; "if/otherwise" upright | mostly yes | Fix in revision 3 |

## Status 2026-12-04 (late)
Kareem: "go with your recommendations" (reviewer wording replaced by "added during revision"; the semester-1 masked pipeline is not re-run, only re-worded). EXP-014 run; ADR-0011 (deliver the average). All major points (1–13) applied in thesis revision 3. Minor points done: bold removed from body text, symbol s split, LCC defined, HD95/score-tie wording, MedSAM VRAM, the GPU-time wording, "one exception". **Minor points still open:** layout gaps; legibility of Fig 5.3; column labels in Fig 3.2; "tumour" in Fig 5.6; one term for the masked view; "MS" ambiguity (Table 2.2 vs Ch. 7); ADNI/README definitions; a "Responsible" column in Table 7.2; reference-list style; "if/otherwise" set upright in Eq. 3.4.
