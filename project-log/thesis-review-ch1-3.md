# Thesis review 1: chapters 1–3 (2026-12-04)

**Reviewer:** an independent agent acting as supervisor (Kareem asked for one, with little context so that it is not biased). It received only the draft (text + page images), the Writing Guideline and the evaluation form; no logs and no web.
**Verdict:** "BA/AA now; AA (90+) if fixed and chapters 4–8 match."

## Points and triage (Claude's assessment; facts checked against the logs)
| # | Reviewer point | Valid? | Action |
|---|---|---|---|
| 1 | Our numbers are not positioned against the cited ones (Dice 0.93 Avazov, 98 % Deepak) | yes | Table of Figshare results with split, metric and masks (GT vs predicted); explain the non-comparability; defend 0.786 in Ch. 6 |
| 2 | Eq. 3.3: M₁ = M, so Dice = 1 → u ≤ 2/3; empty-mask value undefined | **yes** (code: `uncertainty.py`, mean over the 3 seeds incl. the reference; empty → worst value) | Rewrite the definition exactly as implemented; state u ∈ [0, 2/3] in practice and the empty-mask rule. No re-run (it is a monotone rescaling) |
| 3 | The same val fold is used for epoch, T, τ₁, q̂ and score selection → the conformal guarantee is not formally valid | yes | Limitation + report the empirical coverage (EXP-007: marginal ≈ 1−α; crop32 exact, router/full 0.6–1.8 pp below; meningioma 0.75–0.81 at α = 0.1); say which probabilities are conformalised (routed output) |
| 4 | τ₁ chosen by AURC, not accuracy | partly | Justify in the text (pre-specified; AURC rewards a correct and well-ranked output). Optional post-hoc sensitivity: τ₁ by val bal. acc (CPU, minutes, labelled post-hoc) |
| 5 | Headline robustness numbers given without CIs | yes; the CIs exist (EXP-006b) | Add: worst case − crop32 +0.072 [+0.051, +0.110], − full +0.025 [+0.001, +0.063]; note multiple comparisons |
| 6 | The Nguyen comparison rests on the abstract | yes | Needs the full text (IEEE; Kareem's university access?) or state "full text not accessible" |
| 7 | "Independent" external set contradicted by the duplicates; T1-CE?; mirrored copies?; the 442 excluded images | yes | Wording fix; BDNeuro is T1-CE (T4 table); a mirrored-duplicate check was not done → optional CPU check or a limitation |
| 8 | 1.2 "barely better than majority" vs 1.5 baseline 0.733 | yes (different settings: 0.46 vs 0.44 = semester-1 predicted-ROI checkpoint on clean50; 0.733 = SimpleCNN full image, fair re-run) | Give both numbers with their settings |
| 9 | Requirements thin for SE (no actors, use cases, acceptance criteria, traceability) | yes | Add actors / use cases, measurable acceptance criteria, traceability to the tests (Ch. 3/4) |
| 10 | Format: table split without "(continued)"; chapters must start on right-hand pages; equations not built with the equation editor; no symbol list; front matter missing from the TOC; abbreviations not a list | yes | Builder fixes: odd-page chapter starts, keep small tables on one page, real Word equations (OMML), symbol list, front matter in the TOC, list-style abbreviations |
| minor | backticks in ".mat"; abbreviations used before definition; British spelling in figures; small labels in Fig 1.1; Fig 1.2 text size; Fig 3.1 placement; vague wording; GT-trained/pred-deployed mismatch; reference consistency ([45] DOI, arXiv vs venue, et al. style, [49], [22] translation, [23] grey literature); student numbers under names; τ₁ subscript; commit-hash appendix for pre-registration | mostly yes | Fix all in the next draft (verify any DOI before adding) |
| Q10 | "Which parts did each of you do individually?" | open | **Kareem must decide how to answer**; the thesis may need a contributions statement |

## Status 2026-12-04 (evening)
All content and format points above were applied in the full draft (thesis-plan.md §7). Contribution split confirmed by Kareem.

## Follow-up (2026-12-04, Kareem: "lets go through 1, 2 and 3")
1. **[DONE 2026-12-04: full text read, see novelty-recheck §3]** **Nguyen 2026 full text:** the article is gold open access (CC BY, per the Semantic Scholar and OpenAlex APIs), but IEEE Xplore refuses automated fetches (HTTP 418/202, empty body). Kareem to download the PDF in a browser. New facts from the abstract [V, S2 API]:
   - **Patient-level conformal calibration:** slice-level calibration met the intended per-patient coverage in only 27 % of resampled splits, against 84 % with patient-level calibration.
   - Under bias-field, blur and gamma corruption, coverage degraded and was restored by recalibration.
   - Relevant to our limitation (our conformal calibration is slice-level).
2. **Contribution statement:** a draft division of work is in `docs/thesis/src/contributions_draft.md` (local, not built). **Both students must confirm it reflects what each actually did** before it goes into the report (Ch. 7 work-package table + preface).
3. **Checks done → [EXP-012](experiments/EXP-012-review-checks.md):**
   - A (τ₁ by balanced accuracy): the robustness claim holds.
   - B (mirrored duplicates): **2,296 of the 3,030 external images are flipped copies of Figshare slices**, so the external result drops to 0.845 (crop) on the 733 truly new images.
   - README, results-summary, presentation-bank and thesis Ch. 1/3 were corrected; EXP-009 and EXP-011 carry correction notes.
