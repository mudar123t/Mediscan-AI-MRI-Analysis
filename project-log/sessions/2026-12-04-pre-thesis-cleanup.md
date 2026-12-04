# Session 2026-12-04 — Pre-thesis cleanup (README, tag, references, novelty)

## Goals
Kareem asked for a plain-language summary of the project, then chose items 1–4 of the pre-thesis list: README, tag, reference checks, novelty re-search. He added a `thesis requirement/` folder: keep it for later.

## Actions
- README: semester-2 results table (0.508 → 0.786 Dice, 0.733 → 0.941 bal. acc, external 0.931), router contribution and robustness, negative extras, corrected overview and roadmap. Commit `e10deaa`, tag `v2.0-semester2`. Pushed after Kareem's OK.
- Reference checks and novelty re-search: see [novelty-recheck-2026-12-04](../research/novelty-recheck-2026-12-04.md).

## Findings
- **Nguyen et al. 2026 (IEEE Access)** overlaps strongly with our pipeline (Figshare, patient CV, seg-guided crop, conformal deferral, shift), but its abstract shows no routing. Our novelty is the routing step and its evaluation.
- Janouskova et al. (arXiv 2411.15933): full-image fallback on segmentation failure in natural images.
- Cheng correction: funding only. Badža subject-wise accuracy: not verified.

## Later the same day
- Item 5 figures: `images/fig_pipeline`, `fig_leakage`, `fig_sem1_vs_now` (`scripts/make_thesis_figures.py`).
- Read the official Design II documents and the semester-1 thesis → `thesis-plan.md`. Decisions → ADR-0010.

- Thesis: chapters 1–3 drafted with a Word builder (`docs/thesis/`); see thesis-plan.md §6.

- Thesis: EXP-012 checks; Nguyen full text; review fixes; full draft of all chapters (thesis-plan.md §7).

## Outcome
Logged on `research/refs-novelty-recheck`. Push waits for Kareem.
