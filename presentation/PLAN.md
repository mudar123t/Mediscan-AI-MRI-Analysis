# Final presentation plan (Design II jury, 20 min)

Decided 2026-12-16 by Kareem. Branch `docs/presentation`.

## Decisions
- Format: **PowerPoint .pptx**, built with the Anthropic `pptx` skill. Styling with `theme-factory-skill`; charts follow the `dataviz` skill; `canvas-design-art` only for a hero visual if needed. No XLSX (charts come from the results JSON files). Brand Guidelines: not installed, not needed.
- Speakers: **split between both students** (Mudar Shawakh, İbrahim Gökdemir). Default split: Speaker A = slides 1–6 (hook, audit, rebuilt system); Speaker B = slides 7–13 (discovery, safety, demo, close). Names per part to be confirmed by Kareem.
- Storyline: **detective story** (approved): "Our model scored 93 %. It was wrong." → audit → rebuilt system → dataset discovery → safe referral → live demo → contributions.
- Look: **dark, clinical** (MRI-viewer dark background, one accent colour for highlights, large type).
- Grading context: presentation + oral exam = 20 % (thesis-plan §1). The jury does not want deep algorithms: one message per slide, clear numbers, what we added and why.

## Decisions after Round 1 (Kareem, 2026-12-16)
- Segmentation numbers on slides: **0.519 → 0.795** (both without the 191 fold-leaky slices, EXP-022).
- Speakers: **İbrahim** = slides 1–4 and 7–8 (hook, task, audit, copies discovery); **Mudar** = slides 5–6 and 9–13 (models, referral, demo, close).
- Demo runs on **CPU** (`--device cpu`, `HF_HUB_OFFLINE=1`).
- Wording: the 374 BDNeuro images are "not copies of Figshare", never "truly new" (338 copy other Kaggle sets; 5 fully new).
- Round 2 approved.

## Decisions after Round 3 (Kareem, 2026-12-16)
- Wording/accuracy fixes from `fact-check.md` and `jury-review.md`: Kareem then said "do your reco" → **apply all** (revision 2).
- Add one **software-engineering slide** (architecture, 150 tests / 71 %, decision records, saved configs + seeds, plans committed before runs); pay for it by cutting slide 8 to about 1 min.
- Slide 7 main number: **0.756 labelled "crop model"**; 0.721 = "delivered system" (also on slide 16).
- Polish: **closing take-home line** on slide 16. No QR code, no animation guide, no new crop thumbnails.
- All deck changes are applied in ONE revision after Kareem's review, then the fact checker re-checks the changed slides.

## Slide outline (≈ 14 min slides + 4 min demo + 2 min spare)
| # | Act | Slide | Key number (source) | Time |
|---|---|---|---|---|
| 1 | Hook | Title + "We scored 93 % on an external test. It was mostly our own training data." | crop32 on BDNeuro 0.931 (EXP-009) — payoff on slide 7 | 1:00 |
| 2 | Task | One picture: MRI → outline → tumour type | own figure | 1:00 |
| 3 | Audit | We audited ourselves: the semester-1 test set contained training images | 55 % of test images were training images; full-image 100 % on those vs 80 % on clean ones (EXP-000) | 1:30 |
| 4 | Audit | The fix: split by patient, 233 patients, 5 folds, 150 tests, 71 % coverage | EXP-001, thesis Ch. 4 | 1:00 |
| 5 | Rebuilt | Segmentation before → after | Dice 0.508 → 0.795 (EXP-002, EXP-022) | 1:00 |
| 6 | Rebuilt | Classification: context matters | 0.733 → 0.949 [0.926, 0.966] (EXP-003, EXP-014) | 1:30 |
| 7 | Discovery | A public "external" test set is mostly our training data | 84 % copies, 229/233 patients; crop32 0.931 → 0.845 → 0.756 as copies are removed; delivered system 0.721 on the 374 truly new images (EXP-009, EXP-012, EXP-016, EXP-022) | 2:00 |
| 8 | Discovery | Copy detector + search of 1.85 M medical-paper images | recall 96 % (EXP-016, EXP-017) | 1:30 |
| 9 | Safety | Knows when to say "ask a radiologist" | referred 8.8 %, wrong 2.2 % (EXP-020) | 1:30 |
| 10 | Demo | Fair-test check → correct case → referred hard case → expert comparison | live | 4:00 |
| 11 | Close | Three contributions | | 1:00 |
| 12 | Close | Honest limits + future work | | 0:45 |
| 13 | Close | Thank you + backup slides for Q&A | | 0:15 |

## Agents (3 rounds, STOP for Kareem after rounds 1 and 3)
- Round 1 (parallel): **Storyteller** → `presentation/storyboard.md`; **Figure maker** → `presentation/figures/` + `scripts/make_presentation_figures.py`; **Demo director** → `presentation/demo-script.md` + backup screenshots/recording in `presentation/media/` (git-ignored).
- Round 2: **Deck builder** → `presentation/build/Mediscan_AI_final.pptx` (git-ignored until Kareem decides).
- Round 3 (parallel): **Fact checker** → `presentation/fact-check.md`; **Jury simulator** → `presentation/jury-review.md` (timing, density, 15 hardest questions + answers).

## Rules for every agent
- Numbers only from project files (EXP files, results.json, presentation-bank, thesis-plan); each with its source. No invented numbers, papers or claims.
- English. No AI attribution in slides or commits.
- Do not touch models, training code, demo logic, `main`, or git history.
