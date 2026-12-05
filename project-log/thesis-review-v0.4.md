# Thesis v0.4: per-chapter revision with coordinated agents (2026-12-05)

**Request (Kareem):**
- The v0.3 text was "a bit too advanced for bachelor".
- One agent per chapter, to give academic, clear writing without AI-style wording.
- Diagrams that are clear, explanatory and correctly named.
- One communication agent between the chapter agents.
- A final agent that approves or corrects every chapter.
- The corrected version saved as a new, versioned docx.

## Process
| Step | Who | Output (in `docs/thesis/review_v0.4/`, local, git-ignored) |
|---|---|---|
| 0 | Project lead (Claude) | `BRIEF.md`: rules (bachelor level; no AI-style words; keep every number and citation key; figure rules; stay inside your chapter) |
| 1 | 8 chapter agents, one per chapter, each seeing only its own chapter | `chN_review.md`, `chN_proposed.md` |
| 2 | Project lead | `FACT_CHECK.md`: 23 flags checked against the stored result files |
| 3 | Communication agent (reads all proposals, edits nothing) | `CONSISTENCY_REPORT.md`: terms, numbers and cross-references across chapters; 10 open questions |
| 4 | Project lead | `LEAD_ANSWERS.md` |
| 5 | Final approver | `APPROVAL.md`: every chapter "approved with corrections"; global decisions G1–G10; approved image changes (§9) |
| 6 | The same 8 chapter agents | `chN_final.md` with the corrections applied |
| 7 | Project lead | Figures redrawn, chapters moved into `src/`, checks, build |

## Real error found
- **EXP-006 log copy error.** Full-image meningioma coverage at α = 0.1 was logged as 0.849, the value at α = 0.05. The correct value is **0.753** (results.json 0.7528).
- Fixed in `experiments/EXP-006-router.md` and in Table 5.8.
- With the fix, the thesis statement "75–81 % of meningiomas covered at α = 0.1" holds for all four classifiers.

## Content additions (all from stored results, approved)
- MC-dropout row in Table 5.4: 0.846 / 0.468 / 0.457.
- Accuracy at 90 % coverage of the final system: 0.984.
- External drop: 10.8 points for the final system, 9.6–14.9 points across policies.
- 0.786 raw Dice vs 0.785 after the largest-component step.

## Figures (scripts tracked; PNG + PDF in `images/`)
All diagrams are now drawn about 7–9 in wide. At the printed 14–16 cm the text is about 7.5–9 pt; before, it was about 5 pt.

| Fig. | Change |
|---|---|
| 1.2 pipeline | New layout. Preprocessing → Classifier B arrow added; both classifiers grey. Average → conformal set → outcomes with short arrows. "Calibrated" probability vectors. |
| 3.1 use cases | UC2 is now "Inspect mask, uncertainty and decision". |
| 3.2 | New `fig_router_examples` from the real fold-3 code path. Column titles; row labels "u > τ: full image" (u = 0.667) and "u ≤ τ: 32-px crop" (u = 0.020), with τ = 0.254. The script asserts that each label matches the computed decision. |
| 4.1 components | UML: «component» stereotypes and icons, a «artifact» configs/*.yaml, a «library» mediscan package, dashed open-head "uses" arrows checked against the imports, and a legend. **Deviation:** scripts → library is drawn as one package-level arrow, not four separate arrows, to avoid crossing lines. |
| 4.2 sequence | UML: actor, lifelines, activation bars, returns. **Deviation from APPROVAL §9, to match the code:** the classifiers return logits; calibration, averaging, the conformal set and the decision happen in `demo.decide()` (lifeline ": demo"), not in `policy_eval` or the Demo app. The Ch. 4 text and caption are changed to match. |
| 4.3 demo cases | Text at about 9 pt printed; less white space; "empty set" wording. |
| 5.1 / 5.2 | American spelling; "tumor region only (semester-1 input)"; one x-label style. |
| 5.3–5.6 | New `make_thesis_result_figures.py`. 5.3 is a 2 × 3 grid with a legend panel. 5.4 adds the average curve and the renamed legend. 5.5 has four panels (2 × 2) including the average and "bias field". 5.6 uses "tumor" and shows all value labels. |

## Checks
- **Numbers and citations, v0.4 vs `versions/src_v0.3`:**
  - No number was removed from any chapter.
  - The new numbers are only the approved ones (0.753; 0.846/0.468/0.457; 10.8; 14.9; 0.594 in Ch. 1; "0.01 = 1 point"; section numbers).
  - All 51 cited keys exist in `research/references.bib`.
- **Front matter (G10):**
  - "Dice score" and "risk level" are used in the Summary.
  - ADNI and p_crop/p_full are added.
  - LCC and ViT are removed (no longer used anywhere).
  - ROC is not added, because it never appears alone (AUROC is listed).
- **Captions:** the Fig 5.5 caption no longer mentions shaded bands (the redraw has none); the Fig 5.3 caption explains the grey band.
- **Render:** Word → PDF gives 101 pages, with chapters on odd pages and all figures readable.

## Output
- `docs/thesis/versions/Mediscan_AI_Thesis_v0.4.docx` and `versions/src_v0.4/`. The v0.3 snapshot is kept for comparison. `Mediscan_AI_Thesis_DRAFT.docx` = v0.4.

## Still open (students)
- Cover month, CVs, the months in Table 7.2, the native check and extension of the ÖZET, and the lists of tables and figures in Word.
- The poster.
- Optional: a Gradio screenshot.
