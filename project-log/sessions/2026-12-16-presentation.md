# 2026-12-16 — Presentation planning

## Goal
Plan the 20-minute Design II jury presentation (with live demo) and split the work across focused agents.

## Actions
- Read HANDOFF, presentation-bank, thesis-plan §1, semester-1 slides (`docs/Final project presentation.pdf`: 19 bullet slides, borrowed images, no results).
- Decisions (Kareem): pptx (pptx skill; theme-factory, dataviz, canvas-design as add-ons), two speakers, detective-story outline, dark clinical style. Plan: `presentation/PLAN.md`.
- Correction during planning: 0.931 → 0.845 → 0.756 is the BDNeuro external result as copies are removed (EXP-009/012/022), not the semester-1 leak (EXP-000).
- Branch `docs/presentation` created; Round 1 agents launched: Storyteller, Figure maker, Demo director.

## Round 1 outcomes
- Storyboard: 13 slides + 6 backups, 18:00; every number sourced. Hook softened ("copies of our dataset"); slide 7 credits Asare and Uddin & Ferdouse 2026 for the 84 % finding.
- Figures: 8 dark PNGs from results JSON. The 374 BDNeuro images are "not copies of Figshare" (338 copy other Kaggle sets, 5 fully new): never call them "truly new".
- Demo: all 4 beats verified live on GPU and CPU (identical results), offline OK with `HF_HUB_OFFLINE=1`; backup screenshots + GIF.
- Open: Dice pair (0.519 → 0.795 vs 0.508 → 0.786), speaker assignment, GPU vs CPU for the demo, go for Round 2.

## Next
STOP for Kareem's review of storyboard + figures + demo script; then Round 2 (deck builder), Round 3 (fact checker, jury simulator).
