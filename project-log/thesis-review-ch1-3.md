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
