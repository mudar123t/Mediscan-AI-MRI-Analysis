# CHANGELOG

Newest first. Each entry: date, what changed, why, commits.

## 2026-12-23 (night) - slide 4 to backup; Mudar's edit of the report
- Deck v2: suspected same-person IDs moved from slide 4 to backup B13 (slide 30), approved by Mudar. The talk is now slides 1-9 and 14-16 (demo backups 10-13), 14:35 spoken. Storyboard, demo script and fact check renumbered; date December 2026.
- Storyboard structure line: backup divider is slide 17, B1-B13 are slides 18-30.
- Report: Mudar edited the covers, removed the separate approval page and set December 2026 (78 pages). **`docs/thesis/Mediscan_AI_Thesis_DRAFT.docx` is now the master and is edited by hand.** Backup: `versions/Mediscan_AI_Thesis_v1.2_Mudar_edit.docx`. The build scripts now write `Mediscan_AI_Thesis_BUILD.docx`, so they cannot overwrite it.

## 2026-12-23 (late) - deck v2 aligned with thesis v1.1
- `Mediscan_AI_v2.pptx` rebuilt, validated, all 30 slides rendered and viewed. Fixed: slide 16 and B4 said the ID review was pending; notes called it blind; "Farhan et al." -> "Shahriar et al.". Demo script slide numbers updated to deck v2.
- Demo script: hidden backup slides are 11-14, live demo is slide 10. HANDOFF updated.
- Open: slide 4 in the talk or in backup (Mudar decides); slide 1 says 2026 while the thesis says January 2027.

## 2026-12-23 (evening) - thesis v1.1: 126 -> 79 pages, fact-checked
- Local only (docs/ is not in git): `docs/thesis/Mediscan_AI_Thesis_DRAFT.docx` + `.pdf`; backups v0.8 (126 p), v1.0 (79 p, before the fact check), v1.1 (current) in `docs/thesis/versions/`.
- Results chapter: question -> answer with number -> table next to it; internal method codes replaced by names; experiment IDs only in Appendix A. Li & Oluwadare comparison: 2.6.1 + Table 2.3. Lists of tables/figures generated; CV page left out.
- Fact check (~240 values): 8 wrong numbers/statements fixed. Thesis states that Dice 0.795 was kept although the 14-group recompute exceeded the 0.01 rule (decided after seeing the results), and that the two-rater review was not fully blind.
- Table 7.2: invented month grid replaced by the order of work from the logs (it contradicted the dates in Appendix A). WP7/WP9 roles corrected. The remaining division of work is still a proposal: Mudar and Ibrahim must confirm it.
- Removed an unsourced claim about Li & Oluwadare ("doctoral research group").
- Table column widths fixed in `build.js`. Rebuild: `bash docs/thesis/build/tools/m.sh` (~30 s, docx + pdf).

## 2026-12-23 — EXP-023 two-rater review, push, thesis cut started
- Labels from Mudar and İbrahim received and committed (`aded3ad`), with amendment 2 (rater-quality rule fixed before matching labels to the key; exposure: "Kareem" in earlier logs is Mudar, who was not blind).
- Result (`cb78a27`): κ 0.19 [0.08, 0.32] on all 61 items, 0.05 on candidates. İbrahim called 4/12 known-different pairs "same"; Mudar recognised 2/12 known-same. **Duplicate-ID finding stays PROVISIONAL.** Both-said-same: 19 pairs, 14 groups (upper bound 21). Recompute of EXP-022 C2: 433 leaky slices; balanced accuracy moves ≤ 0.003; Dice 0.786 → 0.804 without them (harder glioma slices). Headline numbers not switched (deviation logged in EXP-023).
- EXP-024 split folders committed (`aa5635b`). Deck v2 slide 4 and the 43-of-49 account corrected in storyboard_v2 and build_deck_v2.js (`15aa44a`); deck rebuilt, validated, rendered.
- Pushed `exp/id-audit-split` to GitHub (approved by Mudar).
- Thesis (local, not in git): backup `docs/thesis/versions/src_v0.8_before_cut/` (126 pages). Four agents cutting it to 75–80 pages with a shared brief (no internal codes in the body, numbers next to claims, Li & Oluwadare comparison, date January 2027, contributions in §7.2, no résumé).

## 2026-12-22 (night, end) — deck v2 built
- `presentation/build/Mediscan_AI_v2.pptx` (30 slides; 17 in the talk incl. hidden demo backups, then B1–B12), built by `build_deck_v2.js`, rendered to `render_v2/` (git-ignored). Spoken 15:42 (İbrahim 8:15, Mudar 7:27). `validate.py` passed; 3 rounds of render fixes. The old deck is unchanged.
- Committed: `presentation/storyboard_v2.md`, `presentation/fact-check_v2.md`, `scripts/make_presentation_figures_v2.py`, `fig_duplicate_ids_v2.png` (weak pair left out), `fig_mirrored_pair.png` (BDNeuro 2970 = Figshare 689 flipped; pHash distance 12 > 6), figures README.
- Found during the fact check: the "43 of 49 looked like the same subject" wording does not match the EXP-016 record. CHANGELOG 2026-12-06 says 43/49 HN matches were real copies: hidden Figshare copies in BDNeuro and shared MR IDs. The same-person finding comes from the later G2 audit (26 ID pairs → 9 same → 7 groups). The thesis 3.3.1 and the deck notes use the 43 wording. Correction waiting for Kareem.
- Blinding: slide 4, storyboard_v2 and fact-check_v2 show the one-rater groups. Do not send them to Mudar or İbrahim before both label files exist.

## 2026-12-22 (night, later) — deck v2 in progress
- The deck v2 agent is building `presentation/build/Mediscan_AI_v2.pptx`. New files so far (uncommitted): `scripts/make_presentation_figures_v2.py`, `presentation/figures/fig_duplicate_ids_v2.png` (without the weak pair), `presentation/figures/fig_mirrored_pair.png`. The old deck is unchanged.
- `data/splits_image_s1–s3/` (432 KB) are still uncommitted, waiting for Kareem's OK.

## 2026-12-22 (night) — EXP-023 amendment 1, second search, review kit v2; small fixes
- `3f8d9d3` amendment 1 (plan, committed before running): second search with the frozen EXP-016 detector over all Figshare slices across IDs; new review set with 12 known-different and 12 known-same controls; fixed confirmation rule.
- `e71fda1` second search (`scripts/exp023_second_search.py`, 430 s): 36,780 candidates → 162 verified slice pairs → 15 ID pairs, all already in G2; no new ID pairs. It finds 8 of the 9 G2 "same" pairs (misses the weak MR040240B | D) and passes 7 pairs that the single rater called different or unsure. All 18 suffix groups are covered (32 within-group pairs). Kit v2: 61 items (37 candidates, 12 known-different, 12 known-same); same-ID controls use two disjoint records with slices ≥ 3 apart.
- EXP-024 wording: +0.050 is "slightly above" Li & Oluwadare's range; lower ECE means "looks better calibrated" (leak), not a better model.
- Thesis (local, docs/ not in git): standard vs per-class comparisons now use EXP-020 for both (10.1 %, 98.4 %, about 1.4 wrong per 100) in the summary, ÖZET, 4.5, 6.3 and 8.1. Table 5.8 keeps EXP-014 (10.0 %), with a note on the quantile rule. EXP-024 added to 3.3.1, 5.3 and Appendix A (commit 746802d).
- The deck v2 rebuild is running (`presentation/build/Mediscan_AI_v2.pptx`; the old deck is kept).

## 2026-12-22 (late) — EXP-024 results
- EXP-024 trained (15 folds, 21:17–22:38, no retries) and evaluated with `scripts/eval_exp024.py`. Image-level split: balanced accuracy 0.981 / 0.976 / 0.978 (seeds 1–3) vs patient split 0.928. Mean Δ +0.050 [0.033, 0.069], paired patient bootstrap. Meningioma recall 0.86 → about 0.96; ECE 0.022 → about 0.008; about 99 % of image-split test slices share a patient with training. Replicates Badža & Barjaktarović and Li & Oluwadare; not novel.
- Logged in EXP-024.md, results.json and results-summary.md.

## 2026-12-22 — EXP-023 Part B, review kit, figure, thesis fixes; EXP-024 training
- `746802d` pre-specs; `b409566` image-split option (`load_split(check_patients=)`, `scripts/make_image_splits.py`, 3 configs, test); `2171fc0` EXP-023 script + Part B results + review kit item list + `presentation/figures/fig_duplicate_ids.png` + `li2026leakage` in references.bib.
- EXP-023 Part B: dropping Li & Oluwadare's 734 suffix-group slices changes the delivered system by +0.005 balanced accuracy, ResNet-18 full by +0.010, and raises Dice 0.786 → 0.819 (glioma removed; class mix changes). Descriptive only.
- Thesis (docs/, local, not in git; backup `docs/thesis/src_backup_2026-12-22/`): referral headline = per-class α 0.10 (8.8 %, 97.6 %) beside standard (10.0 %, 98.4 %), trade-off and post-hoc choice stated (summary, ÖZET, 3.8, 4.5, 5.6.3–5.6.4, 5.7, 6.3, 8.1); Li & Oluwadare added to ch2; duplicate-ID wording "appear to be the same person" with the true discovery order. "Farhan" was not in the thesis.
- EXP-024 training started 21:17 (3 split seeds × 5 folds, ~5 min/fold).

## 2026-12-22 — EXP-023 / EXP-024 pre-specified (Kareem's steps 1–4)
- Branch `exp/id-audit-split` (from `docs/presentation`).
- EXP-023: answer to "did we compare all 233 IDs?" = yes, EXP-016 G2 (all slices vs top-10 other-ID neighbours, SSCD + SIFT, single rater). No new detector search (Kareem's rule was conditional). Part A = blinded two-rater review (Mudar, İbrahim) of 37 ID pairs (26 G2 + 11 Li & Oluwadare suffix pairs) + 12 known-different controls. Part B = suffix-group sensitivity (734 slices; reproduced 209/18/42/811/16/734 exactly).
- EXP-024: image vs patient split, ResNet-18 full, EXP-003 recipe, 3 split seeds, paired patient bootstrap (~75 min GPU).
- literature-matrix row 32 reworded to Kareem's wording rules.

## 2026-12-22 — Li & Oluwadare 2026 verified (presentation prep)
- Full PDF of arXiv 2611.28161 read (Kareem uploaded it). Added as row 32 in `research/literature-matrix.md`. Their Table 1 confirms 0.9386 (patient) vs 0.9816 (image) for ResNet50; the 0.982 / 0.939 numbers are now verified. Not yet in `references.bib` or the thesis.

## 2026-12-17 — Presentation committed and pushed
- Branch `docs/presentation` pushed to origin (new branch): `4706352` chore (ignore build/media), `441e7dc` feat (figure script + 8 figures), `154a888` docs (plan, storyboard, demo script, fact check, jury review), `f6c64c4` docs (logs). 19 files, +1458 lines. Not merged to `main`.
- The deck (`presentation/build/Mediscan_AI_final.pptx`) and `presentation/media/` stay local (git-ignored); Kareem shares the pptx with İbrahim directly.

## 2026-12-17 — Presentation deck revision 2
- Deck builder applied all fact-check FIX/REMOVE items and the round-3 decisions: novelty narrowed (credits Asare, Uddin & Ferdouse, Farhan); no "our own data"/"new hospital"; "at least 229 of 233"; referral as a safety net; slide 4 "no patient ID in two folds" + the 7 two-ID subjects; backup fixes B1/B2/B3/B6/B9; new engineering slide 7 (150 tests, 71 % of 2,475 statements, 14 ADRs); slide 9 cut to ~0:51; take-home line on slide 17; hidden beat-3 slide leads with "Refer to a radiologist". 28 slides; spoken 16:53. `storyboard.md`, `demo-script.md` synced. Not done (out of scope): animations, slide-6 thumbnails, QR. Re-check by fact checker started (appends to `presentation/fact-check.md`); `fig_bdneuro_copies.png` subline now "traced to at least 229 of the 233 Figshare patients" (figure script one line + README row; done). Deck B7 still uses a cropped version; to be refreshed together with any re-check fixes.
- Fact checker re-check of revision 2: all 39 earlier fixes applied correctly; 20/22 new texts OK; 5 small wording items left (slide 7 notes "40 scripts", B9 notes "of slices", B5 GPU timing, slide 4 "(Figshare)", demo-script source pointers) + re-render for B7. Sent to the deck builder as revision 2.1.
- Revision 2.1 done: the 5 items fixed (notes on slides 7, 24, 28; slide 4 "(Figshare)"; demo-script source pointers), B7 uses the full regenerated figure (crop removed from `prepare_assets.py`); validate passed; 28 slides re-rendered; storyboard synced. No numbers changed.

## 2026-12-16 — Presentation decisions after round 3
- Kareem: review each fact-check fix before applying; add an SE slide (cut slide 8); slide 7 shows 0.756 labelled crop model; closing take-home line. Recorded in `presentation/PLAN.md`. Then Kareem: "do your reco" → all fact-check/jury fixes approved; deck revision 2 started.

## 2026-12-16 — Presentation round 2: deck built; round 3 started
- Deck builder agent: `presentation/build/Mediscan_AI_final.pptx` (pptx skill + theme-factory "Clinical Night", Segoe UI; 27 slides, speaker notes with İbrahim/Mudar, hand-offs; validated and rendered via PowerPoint). Deviations listed in `presentation/build/BUILD_NOTES.md` (e.g. 4 hidden demo slides, copies breakdown moved to backup B7, missing thumbnails left out rather than invented). Build folder git-ignored.
- Jury simulator done (`presentation/jury-review.md`): spoken 16:54 (≈ 18:40 in the room); top issues: one external number (0.756 crop vs 0.72 system; "new hospital" wording), SE side nearly missing in the main talk, state novelty vs Asare/Uddin, slide 8 title, contradictions in B1/B2/B3/B9 (B9 "stricter refers more" is wrong), referral does not hold externally, reveals + closing line.
- Fact checker done (`presentation/fact-check.md`): 131 items, 92 OK / 37 FIX / 2 REMOVE; all numbers match sources; fixes are wording/scope: narrow novelty vs Asare, Uddin & Ferdouse, Farhan 2026; drop "our own data"/"new hospital"; "at least 229 of 233 patients"; referral not a per-class guarantee (meningioma 0.869); "no patient ID in two folds" (7 subjects under two IDs); "expert outline" not "doctor"; demo-script wording.
- Round 3 agents started: fact checker, jury simulator (read-only, write `presentation/fact-check.md`, `presentation/jury-review.md`).

## 2026-12-16 — Presentation decisions after round 1; round 2 started
- Kareem: Dice 0.519 → 0.795 (non-leaky, EXP-022); İbrahim slides 1–4, 7–8 / Mudar 5–6, 9–13; demo on CPU; build the deck. Recorded in `presentation/PLAN.md`. Seg figure redrawn: 0.519 [0.485, 0.552] → 0.795 [0.773, 0.816] from EXP-022 `results_c2.json` (footnote: all slices 0.508 → 0.786); deck builder agent started (pptx skill + theme-factory).

## 2026-12-16 — Presentation round 1 outputs (branch `docs/presentation`, not committed)
- `presentation/storyboard.md` (Storyteller agent): 13 slides + 6 backups, per-slide sources; hook softened to "copies of our dataset"; 84 % finding credited as confirming Asare / Uddin & Ferdouse 2026; "2.2 % wrong" derived from EXP-020 results.json.
- `scripts/make_presentation_figures.py` + 8 dark figures in `presentation/figures/` (+ README with sources); all numbers read from results JSON. Notes: seg bars use all-slice values 0.508/0.759/0.786 (non-leaky 0.519 → 0.795 in a footnote); the 374 are "not copies of Figshare" (338 are copies of other Kaggle sets, 5 fully new); BDNeuro 5,154 = 1,682 + 2,296 + 359 + 443 unclear + 374; no no-referral error rate stored, so the referral figure compares α 0.05 vs 0.10.
- `presentation/demo-script.md` (Demo director agent): 4 beats verified live (mirrored Figshare row 60 → "Seen in training: not a fair test", correlation 1.000; row 954 pituitary confident 100 %, Dice 0.90; row 8 referred, expert meningioma, Dice 0.76; expert outline + tumour-assumption note). Measured: start 26–32 s, clicks 0.6–3.7 s GPU / 1.3–2.1 s CPU, identical results; runs offline with `HF_HUB_OFFLINE=1`. Backups in git-ignored `presentation/media/` (10 ordered screenshots, 45 s GIF slideshow; no screen recorder available).
- HANDOFF key-numbers line corrected: 0.931 → 0.845 → 0.756 is BDNeuro crop32 as copies are removed, not the semester-1 leak.

## 2026-12-16 — Presentation plan (branch `docs/presentation`)
- Kareem decided: pptx, split speakers, detective-story outline, dark clinical style. Plan in `presentation/PLAN.md`; `.gitignore` adds `/presentation/media/`, `/presentation/build/`. Round 1 agents started (storyboard, figures, demo script). Why: Design II oral presentation (20 % of the grade); semester-1 deck had no results or story.

## 2026-12-16 — Thesis v0.7 (demo text) and figure updates
- Thesis v0.7 built locally (`docs/thesis/versions/`, git-ignored): Ch. 4 demo section rewritten for the current demo, Figure 4.4 new, test/coverage numbers 150 / 71 % (thesis-plan §13). Session log `sessions/2026-12-16-thesis-v07.md`.
- Figures: `fig_sequence` (copy checker, expert outline), `fig_components` (demo box, scripts 40), `fig_demo_cases` (rule explicit, same content), `images/demo_app.png` (with the tumour-assumption pill). `scripts/make_demo_case_figure.py` passes `rule="M1"` explicitly.
- presentation-bank: demo moments updated to the α 0.10 default.

## 2026-12-16 — `main` updated with the no-tumour notes
- `main` fast-forwarded `c594fbb` → `69e1b94` (2 commits of `feature/demo-tumour-assumption`) and pushed (Kareem: "merge it into main and push"). HANDOFF lists what is left.

## 2026-12-16 — Demo states that it assumes a tumour is present (Kareem chose option C)
- Kareem: "I want the simple one: we just write that we assume the pictures have a tumour." Options A (measure on Nickparvar/BRISC no-tumour images) and B (fourth class) not done.
- feat (branch `feature/demo-tumour-assumption`): header pill "Assumes a tumour is present · cannot say 'no tumour'"; a note under every result; a stronger note when the segmenter finds no tumour region (checked on a plain grey image: mask 0 px → note shown); start text and About tab say the models were trained only on tumour slices and give no "no tumour" answer. README demo section. No model or decision logic changed. Suite 150 passed.

## 2026-12-12 — `main` updated (Kareem: "merge it into main and push")
- `main` fast-forwarded `98f7a02` → `ba1ebda` (68 commits: the 58 of `research/a-fm-exposure` — Track A/B, EXP-016…022, thesis-plan, logs — and the 10 of `feature/demo-v2`). No merge commit; no data, weights, `docs/` or `thesis requirement/` in the diff. Pushed. Release notes of `demo-weights-fold3-v2` now point to `main`.

## 2026-12-12 — Example expert masks released (demo-weights-fold3-v2); `feature/demo-v2` pushed
- feat: `ExpertLookup.from_examples` (example PNGs + masks of the same name in `app/examples/masks/`; Figshare row and class from the file name); `ExpertLookup.maybe` uses the full dataset when present, else this fallback. `scripts/export_demo_params.py` now also writes the example masks; `configs/demo.yaml` `expert.examples_dir/example_masks`. New test (suite 150).
- Release `demo-weights-fold3-v2`: `mediscan-demo-weights-fold3-v2.zip`, 355,595,136 bytes, 18 files, SHA-256 `30edb5626e56175a16b4c941067946003936b7c8a33a0a0dec9e8bbe8853b117`. Built from the v1 zip (downloaded, SHA-256 matched `da2c6928…`) with an updated WEIGHTS_README.txt and the 5 masks added. [V] unzip check: all 17 data files byte-identical to the local ones; fallback lookup finds rows 185, 739, 8, 954, 9. v1 left unchanged. README points to v2 (ADR-0009 still describes v1).

## 2026-12-12 — Demo default: per-class referral at α 0.10 (Kareem chose option 1)
- feat: `configs/demo.yaml` `alpha_default: 0.1` (rule M1 unchanged); α 0.10 listed first; About table adds per-class α 0.10 (coverage 0.890 · meningioma 0.869 · referred 8.8 %) and wrong answers 2.2 % vs 3.5 % (EXP-020); README demo text; expert card wording for an empty set; new screenshot (row 8 now referred). Thesis-plan §12: one Ch. 4 sentence needed. Suite 149 passed.

## 2026-12-12 — Demo: α labels corrected; "refer more" options for Kareem
- fix: the α radio said "α = 0.05 (stricter, refers more)", which is wrong for these models. EXP-020 `results.json` (in-distribution, averaged system): referral M0 α 0.05 3.2 %, α 0.10 10.1 %; M1 α 0.05 5.5 %, α 0.10 8.8 % (referrals are mostly empty sets, which are more frequent at α 0.10). Wrong answers = (1 − referral) × (1 − acc_answered): M0 2.7 % / 1.4 %, M1 3.5 % / 2.2 %. Labels now "α = 0.05 (answers more often)" and "α = 0.10 (refers more, fewer wrong answers)". Default unchanged (M1, α 0.05) until Kareem chooses.
- Kareem: "it is giving confident answers too much; it is better to refer more". Examples at α 0.10 [V]: M1 refers rows 8 and 185, answers the other three correctly; M0 refers row 8 but answers row 185 wrong (pituitary).

## 2026-12-11 — Demo: comparison with the expert (Kareem chose "part 2")
- feat: new `mediscan.expert` (`ExpertLookup`, `dice`, `dihedral`, `ncc`): finds the Figshare expert mask and label of a slice by exact pixel match, or, after a copy-check match, by lining up the upload with that row in one of 8 flip/rotation orientations (NCC ≥ 0.95, `configs/demo.yaml` `expert`). App: new "Compare with the expert" card (correct / referred / wrong, Dice on the slice, source row, "not a fair test" for training slices) and a "Model vs expert" image (blue model, yellow expert); Images tab now 2 × 2. Off when `data/processed/figshare_256/` is missing. Tests: new `test_expert` (5); suite 149 passed. README demo section + new `images/demo_app.png`.
- Checked [V] with the fold-3 models (M1, α 0.05): rows 9, 739, 954 correct (Dice 0.96, 0.77, 0.90); row 185 correct type but Dice 0.00 (outline in the wrong place); row 8 wrong (glioma, not referred; it is referred at α 0.10). A fold-0 training slice mirrored / rotated 90° → mask found and turned (Dice 0.98 / 0.97, "not a fair test"); cropped to 80 % → no outline (stated in the card).

## 2026-12-11 — Demo update: per-class referral, training-data check, new interface
- `2a73fb8` feat: demo referral uses per-class conformal calibration (M1, α 0.05; ADR-0013) by default, standard rule optional; thresholds from EXP-020, verified by refitting (`scripts/export_demo_params.py`, `app/params_fold3.json` + `q_m1`); the answer of a one-class set is that class (EXP-020 scoring). New `mediscan.dedup.lookup`: the frozen EXP-016/017 copy detector checks the uploaded slice against the 3,064 Figshare slices and reports test / calibration / training role for the demo fold. Tests: `test_demo` 9, `test_lookup` 2; suite 144 passed.
- `7b6d1ae` feat: redesigned Gradio interface (theme, verdict and check cards, tabs, About panel with verified numbers, settings, labelled examples, `--preview`); README demo section + `images/demo_app.png`.
- Session log `sessions/2026-12-11-demo-v2.md`; thesis-plan §12 (Ch. 4 demo text to update). Branch `feature/demo-v2`.

## 2026-12-07 — B3 + A6 accepted; tree cleaned
- Kareem accepted B3 + A6 and the 9 choices made without asking (session log `sessions/2026-12-07-b3-a6-writeup.md`). HANDOFF set for the next session.
- `.gitignore`: `/thesis requirement/` (university rules, forms and cover templates; kept local).

## 2026-12-07 — B3 + A6 (+ T): thesis v0.6, paper outline, release plan
- Thesis sources (local, `docs/`) updated per thesis-plan §10 items 1–6, 8–12; built and saved as `docs/thesis/versions/Mediscan_AI_Thesis_v0.6.docx` + `src_v0.6/` (120 pages, 60 references). New §3.11, §5.6.4, §5.11 (Tables 5.9, 5.13–5.15, Figure 5.7); external results on 374 images; Uddin/Asare as confirmed audits; Shahriar and Xu positioned; non-leaky Dice main; objective 7; WP9; Appendix A rows.
- `references.bib`: + `shahriar2026shortcut`, `lin2023pmcclip`, `oquab2023dinov2`, `xu2026contamination`. `images/fig_exp018_forest.png` (copy of the EXP-018 figure).
- New `research/paper-outline-A.md` (supervisor STOP), `research/release-plan-A.md`; session log `sessions/2026-12-07-b3-a6-writeup.md`; plan-A-B B3/A6 marked done; thesis-plan §11; thesis-map rows.
- Test suite: 139 passed; coverage 72 % of 2,286 statements.

## 2026-12-07 — Share bundle for a second computer
- `SHARING.md`, `scripts/make_share_bundle.py` (packs only git-ignored files, per-file SHA-256 manifest), `scripts/unpack_share_bundle.py` (stdlib only; zip-slip guard; verifies every file), `project-log/claude-memory.md`. Bundle built to `C:/Users/shawa/Downloads/mediscan_share` (outside the repo) at `ad83585`: 01 datasets 1.42 GiB, 02 data 0.34, 03 runs 3.43, 04 outputs 0.23, 05 docs 0.06; fresh-clone unpack test: all 20,358 files verified (SHA-256).

## 2026-12-07 — A5 accepted; branches pushed
- Kareem accepted the EXP-018 results and limitations. Pushed `research/a-fm-exposure` (A0–A5, B1–B2) and the local-only branches it contains (`chore/license`, `docs/thesis-full-draft`, `exp/m1-r3-seg-helps`, `research/b-conditional-conformal`); `main` unchanged.

## 2026-12-07 — A5 done: EXP-018 results (no detectable exposure effect)
- Run 11:08–12:18 (MedSAM 33.4 + SAM 35.3 min, no retry). E1 +0.001 [−0.039, +0.041], E2 +0.015 [−0.003, +0.031], P flip +0.001 [−0.038, +0.036]; Holm 1.00 / 0.28 / 1.00. E2 class pattern and MedSAM level gap reported.
- New `figure` step in `scripts/run_exp018.py`; results.json + forest figure tracked; EXP-018 results, results-summary row, thesis-plan §10 item 12, plan-A-B A5 done.

## 2026-12-07 — A5: amendment 1 approved, GPU run started
- Kareem: mirrored copies (mirrored back) in E2 and X; G0 overlays "Registration OK"; go. Config `sets.allow_mirrored` true; G0 re-run on 2,857 pairs (median mask Dice 0.875 → E2 runs). Committed `859b139` before the run.
- `bash scripts/run_exp018.sh` started 11:08 (≈ 65 min; 7,637 embeddings per model); HANDOFF marks the run as in progress.

## 2026-12-07 — A5 part 1: EXP-018 code, sets, gate G0, timing probe (no outcome run)
- Code: `src/mediscan/exposure/` (geometry, stats), `scripts/run_exp018.py`, `scripts/run_exp018.sh`, `configs/exp018.yaml`, `tests/test_exposure.py` (19 tests); `MedSAM(model_id=...)` so SAM ViT-B uses the same path. SAM ViT-B downloaded (commit `70c1a07f`).
- Sets: U 242 meningioma; 2,017/2,857 BRISC copies are mirrors → X 340 / F 840 under the frozen rule (698 / 2,857 with mirrors undone). G0: NCC min 0.9935; mask agreement median Dice 0.900 → E2 runs. Probe ≈ 35 min GPU (≈ 63 min with mirrors).
- EXP-018 amendment 1 DRAFT (facts, interpretations, mirror choice) awaiting Kareem; session log `sessions/2026-12-07-a5-exp018-setup.md`.

## 2026-12-06 — A4 closed: EXP-018 approved and frozen
- Kareem: "approved" (all four recommended options). Status line and decided choice points recorded in EXP-018; HANDOFF points to A5; plan-A-B A4 marked done. Draft commit `7d1d4e7`.

## 2026-12-06 — A4: EXP-018 draft pre-spec (no runs)
- New `experiments/EXP-018-medsam-exposure-effect.md` (DRAFT, awaiting approval): MedSAM vs SAM ViT-B; E1 image exposure (BRISC Figshare copies vs 241 non-Figshare BRISC meningioma), E2 annotation exposure (Figshare vs BRISC re-annotation, gate G0), P flip probe; Holm over three DiDs; A5 ≈ 1.5–2.5 h GPU [I].
- Verified: MedSAM Suppl. Table 2 lists Figshare, not Nickparvar/SARTAJ/Br35H/BRISC; MedSAM Methods: case-level 80/10/10, no augmentation; SAM ViT-B Apache-2.0, not gated; BDNeuro has no masks.
- Session log `sessions/2026-12-06-a4-effect-prespec.md`; HANDOFF updated.

## 2026-12-06 — A3 closed: κ, exploratory variant, direction of copying
- Intra-rater κ 0.959 (106 items; re-label same evening, logged as a deviation from amendment 2).
- Amendment 6 (`a37da1d`, exploratory affine stage-2 variant): gate failed on labelled pairs (1/6 misses) → not run; miss estimate stands.
- Direction of copying: the 2012 Figshare match is the dataset creators' own paper (origin); later republications = 16 Figshare slices / 14 patients in 7 articles; Nickparvar contains figures from 2014–2017 case reports.
- EXP-017 part 5; thesis-plan §10 item 11; plan-A-B A3 marked done; HANDOFF rewritten for A4.

## 2026-12-06 — A3 review done: EXP-017 part 4, ADR-0014
- Single-rater review (529 items): 44 confirmed PMC copies / 20 articles; Figshare 20 slices, 18/233 patients; stage-2 PPV 0.957, miss rate 2.0 % (≈ 286 missed copies) → lower bound.
- ADR-0014: strong within-set merge; stricter decoys; A4 = MedSAM documented-exposure arm + perturbation probe (MDE 0.209 ≫ 0.05).
- Review page CSV quoting fixed; `relabel` step added (106-item intra-rater sheet, pending ≥ 1 day).

## 2026-12-06 — A3 first half: provisional EXP-017 results
- EXP-017 part 3 (provisional): 46 verified PMC images, 21 articles; Figshare 20 slices / 18 patients; MDE 0.21/0.16. counts_provisional.json, matches_provisional.csv; session log 2026-12-06-a3-verify-trace.md.
- Deviations logged: decoy subjects by MR base; amendment-5 merge flaw (three modes reported, decision pending). STOP for the human review.

## 2026-12-06 — A3: stage 2 done, review sheet built (code 1ff0e02)
- Stage 2: 200 verified main pairs = 46 PMC images (rule b only); review page with 529 blinded items; Europe PMC trace 21/21 articles.
- Amendment-5 within-set merge found to link neighbouring slices; recount with three merge modes, choice left to Kareem.

## 2026-12-06 — A3 started: EXP-017 amendment 5, stage-2 code
- Amendment 5 committed before any stage-2 result (`6a7905b`): frozen stage-2 rule, review-sheet composition, within-set duplicate merge, MDE rule, Europe PMC tracing.
- New `src/mediscan/dedup/stage2.py` + `tests/test_dedup_stage2.py` (5 pass), `scripts/run_exp017_verify.py`. DB rendered for stage 2; verification of 142,960 pairs running (≈ 57 min CPU, longer than the 16 min estimate).
- Decoys: same-MR-base Figshare PIDs treated as one subject (conservative).

## 2026-12-06 — ADR-0013: decisions after EXP-020/022
- Keep averaging as the delivered system (choosing on the external set would bias it); report the crop's external advantage (0.756 vs 0.721) as a finding.
- Recommend M1 class-conditional conformal at α 0.05 (data-based, not certified); M4's gain is mostly extra conservatism.
- EXP-021 skipped; Track B continues only with B3.

## 2026-12-06 — EXP-022 (two CPU checks), B1 + B2 (EXP-020)
- EXP-022 (pre-spec `3e5bbbb`, results `5e0481b`): external on the 374 truly clean BDNeuro images average 0.721 / crop32 0.756 / full 0.607 (replaces 0.841/0.845/0.779); cvind leakage 191 slices, classification Δ ≤ 0.005, non-leaky Dice main (0.795 / 0.519). results-summary and thesis-plan §10 updated.
- B1: inventory OK; EXP-020 pre-spec approved by Kareem at the gate (`714c28c`). B2: `src/mediscan/conformal.py`, tests, `scripts/eval_exp020.py`; results `8acc42b`: no method meets the rule; M1/M4 close most of the meningioma coverage gap at no referral cost; coverage collapses under shift and externally. 116 tests pass.
- `research/a-fm-exposure` fast-forwarded to the B branch head so A3 starts with all logs.

## 2026-12-06 — A2 follow-up: candidate images extracted; EXP-012 reporting decided
- All 22,130 PMC-OA images referenced in `candidates.csv.gz` extracted to `outputs/exp017/candidate_images.npz/.csv` (306 MiB, read-back verified), so `images.zip` is no longer needed for A3; **deleted with Kareem's OK** (`pmc_oa.jsonl` kept). A full re-scan or A7 would need the zip again (or HTTP-range streaming).
- Kareem: "you choose the better" → EXP-012 recompute reports the 374 images (noting 336 are non-Figshare Nickparvar images); the 5 fully new images as a count only.

## 2026-12-06 — A2 done: PMC-OA stage-1 scan (EXP-017)
- Full scan 15:13–18:29 (3.24 h, all 1,848,719 entries, 0 undecodable, no retry). Stage-1 output: 9,183 images ≥ τ1; 14,333 candidate images / 94,753 pairs for stage 2 (A3). Corpus: 238,548 PMC articles, PMC212319–PMC9436625.
- EXP-017 results parts 1–2, `scan_summary.json`, session log `sessions/2026-12-06-a2-pmcoa-scan.md`. STOP before A3.

## 2026-12-06 — A2: attribution audit done, scan started (commit b4ae695)
- Query-set audit: Nickparvar 4,992/7,200 Figshare copies (covers 98.6 % of Figshare), BRISC 5,197/6,000 copies (Figshare coverage 93.2 %), matching Uddin & Ferdouse 2026 within 0.6 points. Scan DB 6,023 images. 336/374 "truly clean" BDNeuro images are copies of non-Figshare Nickparvar images (automatic, to be sample-checked in A3).
- DB embedded (151 s); one-chunk smoke test 52 s/chunk; full scan started 15:14 (≈ 2.7 h).

## 2026-12-06 — A2 started: EXP-017 amendment 4, audit and scan code (commit 4043e6d)
- EXP-017 amendment 4 committed before any audit or scan result: frozen repaired EXP-016 detector (DINOv2, τ1 0.5615, τ_rec 0.5115, gutter-only V-split); query DB = all Figshare + 374 truly clean BDNeuro + Nickparvar/BRISC images that are not copies of an earlier set (G1 rule: strong → attributed, borderline → excluded and reviewed in A3, none → kept); A3 adds 20 random strong pairs per set to the review.
- C: had 101 GB free → `images.zip` downloaded (not streamed); `pmc_oa.jsonl` downloaded, SHA-256 OK. Nickparvar download holds 7,200 JPEGs [V] (not 7,023).
- New: `src/mediscan/dedup/querysets.py`, `scripts/audit_exp017_querysets.py`, `scripts/run_exp017_scan.py` (steps db/index/scan/merge, resumable 10k chunks), `scripts/run_exp017_scan.sh` (auto-retry, pipefail), `configs/exp017_scan.yaml`, `tests/test_exp017.py` (5 tests pass).

## 2026-12-06 — Decisions for A2 (Kareem)
- A2 next (before B1), and the long run is approved in advance. The three A1 questions were delegated ("do what is better"): use the repaired detector; copy-audit BRISC and Nickparvar automatically before the scan (borderline cases excluded and reviewed in A3); the two thesis-number checks after A2. plan-A-B.md order updated.

## 2026-12-06 — A1 closed: EXP-016 gate passes after the one repair round
- Kareem's review (96/96 items): G1 strong 20/20 and none 20/20 confirmed, borderline 29/30 copies → 359/733 "clean" BDNeuro images removed as Figshare copies; G2: 9 same-subject PID pairs (5 groups span cvind folds).
- Original detector under the corrected ground truth: HN 6/552 (still fails). Repair (dev): m 20, ν 0.85, gutter-only V-split adopted. One re-test: core recall 0.961 [0.953, 0.967], HN 0/552, 0 background flags, scan ≈ 3.0 h → **all 4 gate conditions pass**.
- `family_table(keep=...)` fix (dropped positives had been counted as misses); the deterministic re-run gives identical thresholds and outcomes.
- Consequences flagged: EXP-012's external set must be recomputed on the 374 truly clean images; cvind fold leakage needs a sensitivity check.

## 2026-12-06 — A1 follow-up: Kareem's answers; amendment 2; ground-truth audits
- Kareem chose A with a human review (C), the BDNeuro check before the repair, a precise check of the Figshare IDs, and "do the better" for panels. EXP-016 amendment 2 was committed before any repair work (`1dfedaf`).
- `verify.local_verify(affine=True)` (stretched copies) now also returns the transform; 26 tests pass. New `scripts/audit_exp016_groundtruth.py` (G1, G2 and an HTML review page) and `scripts/repair_exp016.py` (corrected ground truth, the one repair round, gutter-only V-split); the repair is not run yet.
- G1 automatic classes for the 733 "clean" BDNeuro images: 330 strong Figshare matches, 30 borderline, 373 none (before Kareem's review). G2: 287 cross-PID slice pairs pass the review rule → 26 PID pairs to review (18 `MR…`, 8 others incl. numeric IDs). Review page with 96 items ready for Kareem.
- The two dev background flags were labelled "real copy" by Claude at Kareem's request (dev only).

## 2026-12-06 — Session A1: EXP-016 run; gate FAILED (condition 2), STOP
- Results: bake-off winner DINOv2 (speed tie-break); test core recall 0.967 [0.960, 0.973]; HN false matches 49/552 (FAIL); 0/10k test background flags; 2.5 h projected scan; all baselines B1–B5 far below the detector (McNemar p < 1e-100).
- Diagnosis: 43/49 HN matches are real copies that the trap counted as false (hidden Figshare copies in the "clean" BDNeuro set; shared `MR…` IDs). Exploratory: 263/733 "clean" BDNeuro images match Figshare. Repair round not started; protocol decision for Kareem.

## 2026-12-06 — Session A1 (part 1): detector code and EXP-016 runner
- New `src/mediscan/dedup/` (transforms F1–F9, panels, remote PMC-OA zip access, embedders SSCD/DINOv2/ResNet-50 with whitening, cosine search with rules (i)+(ii), SIFT/RANSAC/NCC verification, baselines B1–B5, Wilson and McNemar), `scripts/run_exp016.py`, `configs/exp016_detector.yaml`, `tests/test_dedup.py` (25 tests pass).
- EXP-016 amendment 1 (implementation notes) committed before any sampling or embedding. Commit `10e5aed`.
- PMC-OA index cached (1,848,719 entries). DINOv2 weights licence verified as apache-2.0 (HF card). The fetch of 30k PMC-OA entries is running; no results yet.
- Fix (`pmcoa.py`): the first fetch failed with HTTP 429. The Hub allows 3,000 resolver calls per 5 min (`ratelimit-policy` header) [V]. The reader now resolves the storage URL once, re-resolves when the signed link expires, and honours Retry-After. Fetch restarted; the sample is unchanged (seed 16).

## 2026-12-06 — A0 closed: EXP-016/017 approved; BRISC downloaded
- Kareem approved both pre-specs. EXP-017 amendments (before any data): (1) the A3→A4 cut-off of 20 patients is replaced by a power rule (MDE ≤ 5 points at 80 % power, from our own EXP-003 predictions); (2) single-rater fallback with intra-rater κ; (3) BRISC facts verified.
- BRISC 2025 v3 downloaded from Mendeley (CC BY 4.0, 6,000 images, SHA-256 matches). Nickparvar: Kareem downloads it from Kaggle.

## 2026-12-06 — Session A0: pre-specs for EXP-016 and EXP-017
- Branch `research/a-fm-exposure`. [EXP-016](experiments/EXP-016-detector-validation.md): validation of a transformation- and panel-aware detector on injected copies (dev/test patient halves, hard-negative patients, baselines B1–B5, go/no-go gate for the scan). [EXP-017](experiments/EXP-017-pmcoa-scan.md): PMC-OA prevalence scan (pinned HF revision, canonical-source attribution, blinded two-rater adjudication, Europe PMC tracing).
- Embedder: an expert-review agent (Kareem's request) recommended a dev-half bake-off of SSCD, DINOv2 ViT-S/14 and ResNet-50, with SSCD as the favourite. Storage: download if >= 35 GB free, else stream. Queries: Figshare, BDNeuro, BRISC, Nickparvar (Kareem).
- `pizzi2022sscd` added to references.bib. Session log: sessions/2026-12-06-a0-fm-exposure-prespec.md. Awaiting Kareem's approval (STOP).

## 2026-12-06 — Plan A/B approved (ADR-0012); thesis writing deferred
- Kareem approved plan-A-B.md. The thesis corrections are logged in thesis-plan §10 and applied only in the final write-up. The next session is A0. Branch `docs/thesis-v0.4` pushed on Kareem's go.

## 2026-12-06 — Session plan for proposals A and B (draft)
- [plan-A-B.md](plan-A-B.md): session T (thesis v0.6 correction), Track A sessions A0–A7 (EXP-016 to EXP-019), and Track B sessions B1–B3 (EXP-020/021). Each session is self-contained with inputs, outputs and a STOP gate; the plan also says which parts can run on another computer. Awaiting Kareem's approval (it will become ADR-0012).

## 2026-12-05 — MedSAM trained on Figshare (verified); Parampottupadam not relevant
- MedSAM supplementary Table 2 lists the Figshare brain tumour dataset (233 patients) as internal development data. EXP-011 gets an exposure note; the thesis should mention it.
- Parampottupadam et al. 2026 covers fine-tuning privacy memorization, not benchmark contamination, so it does not affect A.
- Xu et al. full text: no brain/tumour benchmarks and no flip or panel matching. Its code is released. All A novelty checks are done.

## 2026-12-05 — Gemini Deep Research report for A received and checked
- Gemini's verdict is "NOT DONE (high)". We rate it medium: only 24 searches and 7 sources opened, and it missed the Farhan repository.
- Our checks found:
  - the "MedSAM dataset list" is a general public-dataset list, not MedSAM's training list, so Figshare in MedSAM training is UNKNOWN;
  - the Xu et al. title in the report is wrong;
  - Parampottupadam et al. 2026 could not be verified (OpenReview bot check).
- Details: [research/2026-12-05-gemini-report-A-check.md](research/2026-12-05-gemini-report-A-check.md).

## 2026-12-05 — Advanced competitors logged; Gemini Deep Research prompt for A
- literature-matrix: added row 30 (Farhan et al. 2026) and row 31 (Uddin & Ferdouse 2026), updated the row 12 note (Asare), and added an "Advanced competitors to track" section (Kareem's request).
- [research/2026-12-05-gemini-deep-research-prompt-A.md](research/2026-12-05-gemini-deep-research-prompt-A.md): prompt for an independent novelty check of proposal A. Kareem runs it in Gemini; the result goes to research/.

## 2026-12-05 — Uddin & Ferdouse 2026 full text read
- The paper uses flip/rotation-aware matching (8 orientations) and already reports that 79.0 % of Figshare images are in BDNeuro. Our mirrored-copy finding is therefore not new. What remains ours: tracing to 229/233 patients, the 0.931 → 0.845 effect, and EXP-015 (hash-only screens miss mirrored copies). No foundation-model corpora are covered, so proposal A is unaffected.
- `uddin2026leakage` added to references.bib. The thesis wording needs correcting (v0.6, pending Kareem).

## 2026-12-05 — Proposal A cheap checks
- Uddin & Ferdouse 2026 (J Imaging Inform Med; doi 10.1007/s10278-026-02489-8; abstract only) audits 7 brain-tumour datasets for leakage and cross-dataset overlap. FM pretraining corpora are not mentioned in the abstract. The thesis should cite it.
- PMC-OA is public: 1.85 M sub-figures, 22.75 GB. It does not fit on C: (21 GB free), but it streams at 10.4 MB/s. The probe measured ViT-B embedding at 251 img/s, so a full scan takes about 3 h [I].
- Details: [research/2026-12-05-proposal-A-cheap-checks.md](research/2026-12-05-proposal-A-cheap-checks.md).

## 2026-12-05 — Open brainstorm (option c) received
- Agent report: [ideas/2026-12-05-open-brainstorm.md](ideas/2026-12-05-open-brainstorm.md). It has 27 ideas and 5 proposals. The ranking is A upstream leakage into foundation-model pretraining corpora, B clustered/segmentation-aware conformal referral, C a provenance-certified clinical cohort, D a cross-modality mirror test, and E where vs what.
- Side finding, verified by opening the README: the Farhan et al. 2026 repository (manuscript submitted, not peer-reviewed) overlaps crop32 (an ROI with a context margin), the shortcut analysis and the BDNeuro duplicates. It does not mention mirrored copies. The thesis should cite it; this is pending Kareem's decision.
- No decision has been taken; Kareem chooses.

## 2026-12-05 — EXP-015 (flip-blind duplicate screens) and thesis v0.5
- **EXP-015** (pre-spec `20d0958`): the published two-stage screen (pHash ≤ 6, then NCC ≥ 0.95) finds 97.6 % of the direct BDNeuro→Figshare copies but **0 of the 2,296 mirrored copies** (95 % CI 0–0.2 %). Made flip-aware, it finds 100 %, with no false alarms on the 733 clean images.
- **Thesis v0.5** (local, `docs/thesis/versions/Mediscan_AI_Thesis_v0.5.docx`):
  - Asare 2026 is credited as the earlier BDNeuro duplication report (Ch. 1, 3, 5, 6, 8, Summary, ÖZET). The paper was already in our references and literature matrix since 19 Nov, but its BDNeuro finding had been missed.
  - The EXP-015 result is added to §5.8 and §8.1, and its row to Appendix A.

## 2026-12-05 — Novelty check for a data-integrity audit (Kareem: "go for 1", no nnU-Net)
- Result: mostly done already. Asare (arXiv 2611.11793, 9 Nov 2026) reports that about 72 % of BDNeuro duplicates the Kaggle composite; several Kaggle-composite audits exist (Vangala 2610.00421 and others).
- Still ours [I]: the mirrored copies (2,296) and the traceability to Figshare patients.
- The thesis must cite Asare for the BDNeuro finding.
- Details: [research/2026-12-05-data-integrity-novelty-check.md](research/2026-12-05-data-integrity-novelty-check.md).

## 2026-12-05 — Thesis v0.4 (one agent per chapter + communication agent + final approver)
- Text simplified to bachelor level, chapter by chapter. All numbers and citation keys are kept; this was checked automatically against `versions/src_v0.3`.
- EXP-006 log copy error fixed: full-image meningioma coverage at α = 0.1 is 0.753, not 0.849.
- All thesis figures redrawn for print readability. New `scripts/make_thesis_result_figures.py`; new `fig_router_examples` (real code path); proper UML component and sequence diagrams (sequence matches `demo.decide()`).
- Output: `docs/thesis/versions/Mediscan_AI_Thesis_v0.4.docx` (local, 101 pages).
- Details: [thesis-review-v0.4.md](thesis-review-v0.4.md).

## 2026-12-04 — Third review; EXP-014 averaging baseline; ADR-0011 (deliver the average); thesis revision 3
- Third blind review: about 86 % (`9373077` triage). EXP-014 pre-spec `3ff8b97`; results `73365c0`: averaging the crop and full classifiers ≥ the router (clean 0.949 vs 0.935, +0.013 [+0.005, +0.022]; best mean under shift and mean AURC; external 0.841 vs 0.821). Referral rises under shift but coverage is lost.
- ADR-0011 (Kareem): deliver the average. `546f148`: `policy_eval` average policy and conformal threshold; the demo shows the averaged prediction (u as a note); tests updated (80 pass); `app/params_fold3.json` re-exported; `fig_demo_cases` from the real code path.
- Thesis revision 3 (local, 90 pages): routing reframed as a research question with a negative answer against averaging; the final system is the average; all review-3 points applied (oracle as a loose bound, the random-router range labelled, F4 restored, F1 partly passed, plan commit `5471d94` in Appendix A, coverage hypotheses, Deepak/Nguyen comparison, per-fold external table, bold removed from body text, "review" wording replaced by "added during revision"). New title. Pipeline and sequence diagrams redrawn. README updated.

## 2026-12-04 — Thesis revision 2 (second-review fixes)
- All second-review points applied in `docs/thesis/` (local; 84 pages):
  - the router's external result (0.821) is headlined; robustness is limited to synthetic shift and split into mixing vs signal (EXP-013);
  - the inconsistent numbers are fixed (11–25 points; coverage 1.3–2.0; 733 = 3,030 − 2,296 − 1; Dice target 0.85 throughout; GPU resets; VRAM; pre-spec list);
  - "first-semester U-Net / classifier" wording;
  - Ch. 4 adds a component diagram, a sequence diagram, the test plan and 66 % coverage;
  - Ch. 5 adds per-class recall, the random-router control, the per-fold table and a requirements-outcome table; F4 is now measurable;
  - the Grad-CAM claim is softened; "not copies of Figshare" instead of "different hospital";
  - design choices informed by test folds are listed as a limitation;
  - the schedule grid covers both semesters; abbreviations and symbols are completed; the preface date line, the appendices cover page and the list-numbering restart are fixed.
- Figures: `fig_components`, `fig_sequence`.

## 2026-12-04 — Second review triage; EXP-013 controls; pytest-cov
- Second blind review of the full draft: about 84–90 now, AA realistic after fixes; triage in `thesis-review-full-draft.md` (`16d4b1f`).
- EXP-013 pre-spec `c42bdc5`, then `scripts/eval_exp013.py`:
  - (a) the random router with a matched crop share reaches worst 0.600 / mean 0.804 vs the router's 0.607 / 0.813 (p 0.017 / < 0.001). The signal helps beyond mixing, but most of the robustness comes from combining the views.
  - (b) per-class recall; router meningioma −0.025 vs crop.
  - (c) validation-only selection picks crop32.
- pytest-cov 6.0.0 added (pyproject dev, requirements, lock); coverage 66 %. `.coverage` git-ignored.

## 2026-12-04 — Thesis: AI statement removed; schedule grid; second review
- §7.4 AI statement removed (Kareem). Git-derived dates removed from Table 7.1; month grid Table 7.2 added for the authors to fill in with the actual months (no invented dates). Second blind supervisor review of the full draft started. Commit `a75a5e7`.

## 2026-12-04 — Thesis full first draft
- Review fixes applied to Ch. 1–3; Ch. 4–8, appendices A/B, preface, abbreviations, symbols, SUMMARY, ÖZET draft written (local `docs/thesis/`, 75 pages). Builder: odd-page chapter sections, OMML equations, front matter in the TOC, tables kept together. Figures: `fig_examples`, `fig_usecases`; American spelling in the figures. Contribution split confirmed by Kareem.

## 2026-12-04 — Nguyen 2026 full text read
- PDF supplied by Kareem (CC BY). Confirmed: always crop (whole image only on an empty mask), no quality-based routing; patient-level metrics; separate calibration set; their localisation-quality referral signals failed; slice- vs patient-level conformal (27 % vs 84 %). Notes in novelty-recheck §3; bib author fixed; thesis §2.6 rewritten from the full text.

## 2026-12-04 — EXP-012 review checks; external result corrected
- Pre-spec `a68f5aa`. A: τ₁ by val bal. acc → worst case − crop32 +0.064 [+0.038, +0.099] (robustness holds). B: 2,296 of 3,030 "clean" BDNeuro images are mirrored Figshare copies (median corr 0.9999, 229/233 patients); on the 733 left: crop32 0.845, router 0.821, full 0.779. `router.fit_tau1(objective=)` + 2 tests (80 pass); scripts `eval_exp012a.py`, `eval_exp012b.py`, `eval_exp012b_ci.py`. README, results-summary, presentation-bank, EXP-009/011 notes and thesis Ch. 1/3 corrected. Contribution statement drafted (local).

## 2026-12-04 — Independent review of chapters 1–3
- A supervisor agent (blind: draft + guideline + evaluation form only) reviewed Ch. 1–3; triage in `thesis-review-ch1-3.md`. Pushed `docs/thesis-ch1-3`, `main` = `c802a05`; thesis kept out of the repo (Kareem).

## 2026-12-04 — Thesis chapters 1–3 drafted
- `docs/thesis/` (local, git-ignored): Markdown sources + `build/build.js` (docx-js) → guideline-formatted Word draft (35 pages, 50 numbered references from references.bib). Semester-1 text reused with corrections; figures replaced. Bib: Preetha 2025 authors corrected. Poster language English (Kareem).

## 2026-12-04 — Thesis outline and poster template
- thesis-plan.md §4 outline (Scope & Requirements doc + Writing Guideline), §5 poster rules (70×100 cm colour, template analysed; source is the Computer Engineering announcement of spring 2025). Pushed `chore/thesis-figures`, `main` = `86b5c78`.

## 2026-12-04 — Thesis decisions (ADR-0010)
- Official requirements analysed in `thesis-plan.md`, `university-requirements.md` R4–R6. Kareem: both authors, Word on the semester-1 docx, Claude drafts the Turkish ÖZET, dates unknown.

## 2026-12-04 — Thesis figures
- `scripts/make_thesis_figures.py` → `images/fig_pipeline`, `fig_leakage`, `fig_sem1_vs_now` (.png/.pdf). Numbers read from EXP-002/003 results.json. Branch `chore/thesis-figures`, not pushed.

## 2026-12-04 — README novelty claim narrowed; pushed
- README: novelty sentence now "for brain-tumour MRI", cites Nguyen et al. 2026 and Janouskova et al. Branch `research/refs-novelty-recheck` pushed, `main` fast-forwarded (Kareem: "yes do both").

## 2026-12-04 — Reference checks and novelty re-check
- `research/novelty-recheck-2026-12-04.md`. Closest prior work: Nguyen et al. 2026 IEEE Access (Figshare, seg-guided crop, conformal deferral, shift; no routing in the abstract) and Janouskova et al. arXiv 2411.15933 (full-image fallback, natural images) → novelty narrowed to the routing step. Cheng correction = funding only. Badža verified from the full PDF (Kareem): subject-wise 84.45 / 88.48 % acc, 82.72 / 87.82 % avg recall; record-wise 96.56 %. Abdusalomov 2023 confirmed. 4 bib entries and 2 matrix rows added. Branch `research/refs-novelty-recheck`.

## 2026-12-04 — README for semester 2 + release tag (pushed)
- `chore/readme-semester2`: README "Results (Pilot Study)" replaced with semester-2 results (fair baselines vs now, router contribution, robustness, external test, negative extras; all numbers from results-summary), overview corrected (masked ROI hurt, −0.079), roadmap marks semester 2 completed. Annotated tag `v2.0-semester2` on the result. Not pushed until Kareem confirms.

## 2026-11-21 — R2 pushed
- Kareem approved: pushed `research/m3-r2-medsam` (`a397cc2`, `4604c1f`, `ad61d4b`); `main` fast-forwarded to `ad61d4b` and pushed. M3 complete; STOP until Kareem resumes.

## 2026-11-21 — M3: R2 (EXP-011) results
- Run 00:58–05:50 finished without failure or retry; EXP-008 Dice check passed (60/60). `scripts/eval_exp011.py` (parts ABC, D) → `experiments/EXP-011-medsam-second-opinion/results.json`. Negative: MedSAM (U-Net box) Dice 0.593 vs 0.785; seg-failure AUROC 0.717 vs ens 0.899; router(sam) ties router(ens) in distribution, worse worst case under shift (−0.0125 [−0.022, −0.003]); external mixed. Logged in EXP-011, results-summary, thesis-map, presentation-bank, session log. Committed locally on `research/m3-r2-medsam`; not pushed.

## 2026-11-21 — M3: R2 (EXP-011) started overnight
- Branch `research/m3-r2-medsam`. `a397cc2` pre-specifies EXP-011 (3 MedSAM signals, choice on val, frozen EXP-006 router rule, shift/external). `4604c1f` adds `src/mediscan/medsam.py` (4 tests), `scripts/run_exp011.py`, `scripts/run_exp011_retry.sh` (auto-retry), pins transformers 5.23.0 / tokenizers 0.23.3 / regex 2026.9.29 (newest regex was 1 day old). `scripts/eval_exp011.py` written. 78 tests pass. Run started 00:58, ETA ~05:30.

## 2026-11-20 — M3: R4 (EXP-010) results
- GPU run 18:57–19:02 (logit check passed); analysis + figures in `experiments/EXP-010-xai-diagnostic/`. Descriptive: crop focuses attribution on the lesion (~70 % vs 22 %). Negative: attribution is not a useful error or routing signal (router(cam) −0.008 vs ens router). Logged in results-summary, thesis-map, presentation-bank, session log. Merged into `main`.

## 2026-11-20 — M3: R4 (EXP-010) started
- Kareem chose R4 now, R2 tonight, R5 skipped. Branch `research/m3-r4-xai`; `e28ae5a` pre-specifies EXP-010 before any code. Code: `src/mediscan/xai.py` (Grad-CAM, back-projection, region fractions; 4 tests), `scripts/run_exp010.py`, `scripts/eval_exp010.py`. GPU run started ~18:57.

## 2026-11-20 — MIT licence; GPU crash diagnosis
- Kareem chose MIT with copyright "mudar123t": `LICENSE`, `pyproject.toml` `license = "MIT"`, README License section (weights also MIT; Figshare CC BY 4.0 attribution; not for clinical use). ADR-0009 updated.
- Morning crash explained from Windows logs: AMD iGPU driver TDR storm, then the display moved to the NVIDIA GPU, which killed the CUDA context. No hardware errors. Overnight runs will use auto-retry (HANDOFF key facts).
- Kareem: do R4 now, then stop; R2 will run tonight.

## 2026-11-20 — M2 approved; demo weights released
- Kareem approved the demo ("looks good"; screenshots saved to `images/demo_ui_*.png`) and chose option (a) ([ADR-0009](decisions/ADR-0009-m2-demo-weights-release.md)).
- `00eeaf6` demo loads only the crop32/full classifiers; README download instructions. `e2e062f` screenshots. `main` fast-forwarded to `e2e062f` and pushed.
- GitHub Release `demo-weights-fold3-v1` with `mediscan-demo-weights-fold3.zip` (355.6 MB, SHA-256 da2c6928…). Fresh-clone check passed.

## 2026-11-20 — M2 local demo (STOP: demo review)
- Branch `feature/m2-demo`: Gradio 6.32.0 pinned; `pipeline.FoldModels` refactor (output identical); `mediscan/demo.py`; `scripts/export_demo_params.py`, `configs/demo.yaml`, `app/params_fold3.json`; `app/demo_app.py`; `tests/test_demo.py` (70 tests pass); README demo section + figure; environment.md.
- Fold 3 used (fold 0's τ1 = −∞ would hide routing). Demo reproduces EXP-006 decisions on test-fold examples.

## 2026-11-20 — EXP-006b results
- (b) pre-specified pooled-val τ1 does not stabilise the router (flat objective); reported as a negative result, frozen results stay primary.
- Pushed `exp/m1-tau1-robustness` and fast-forwarded `main` to `7c7754d`.
- (d) robustness summary CIs: frozen router worst case and mean AURC significantly better than both fixed views.
- Updated EXP-008 log (CI pointer), results-summary, thesis-map, presentation-bank, session log, HANDOFF.

## 2026-11-20 — EXP-006b started (ADR-0008 (b)+(d))
- Branch `exp/m1-tau1-robustness`. `f547997` pre-specifies the pooled-val τ1 rule and the robustness-summary CIs before running; `9ced2ce` adds `policy_eval.pooled_val_tau1`, `fit_params(tau1=)`, `scripts/eval_exp006b.py` and 2 tests.
- Running since 17:31 (CPU). Early: pooled-val τ1 does not stabilise the threshold (fold 4 flips to always-full).

## 2026-11-20 — M1.4 gate decision
- Kareem chose (b) stabilise τ1 + (d) CIs for the EXP-008 summary, not run yet ([ADR-0008](decisions/ADR-0008-m1-gate-decisions.md)). Branch `exp/m1-uncertainty` pushed, then fast-forwarded into `main` and pushed (plan §1: merge when green; Kareem: "do what is better").

## 2026-11-20 — M1 complete (EXP-008/009 final), STOP at M1.4
- EXP-008/009 inference re-run with det+ens (16:07–16:46) for the frozen score `ens:disagree`; final analysis in `experiments/EXP-008-shift/`, `EXP-009-external/`.
- Added `EXP-008-shift.md`, `EXP-009-external.md`, session log `sessions/2026-11-20-m1-routing-shift-external.md`; updated results-summary, thesis-map, presentation-bank.
- H-B1 not supported; H-B2 vs full only; H-B3 partly (synthetic noise/blur).

## 2026-11-20 — Final EXP-005/006 with seed ensemble; M1 logs
- Seed run finished 16:04; ensemble scores computed. EXP-006 frozen score is now `ens:disagree`; conclusions unchanged (router ≈ crop32; better AURC than full). EXP-008/009 re-run with det+ens started 16:07.
- Added `experiments/EXP-004-mask-quality.md`, `EXP-005-uncertainty.md`, `EXP-006-router.md` (with EXP-007).

## 2026-11-20 — Seed run crash and resume
- Seed 2 fold 2 crashed (CUDA unknown error, transient); run script now uses `set -eo pipefail` so failures are not masked by the log filter; resumed 14:02, ETA ~15:45–16:30. Noted that seeded training is not bit-exact on this GPU.

## 2026-11-20 — EXP-008/009 inference done
- EXP-009 external (3,030 clean BDNeuro × 5 fold model sets) and EXP-008 shift (13 conditions × 5 folds) pipeline outputs in `runs/` (git-ignored); preliminary analysis running. Seed-run finish re-estimated to ~14:30–15:00.
- Preliminary EXP-008/009 analysis: router protects against the crop collapsing under noise/blur s3 (+0.073 / +0.142 bal. acc vs crop32) and against the full view collapsing under gamma (+0.089 vs full at s2); on the external set crop32 is best (0.931) and the router is in between (0.922).

## 2026-11-20 — EXP-006 preliminary; EXP-008/009 runs started
- Preliminary EXP-006/007 (no ensemble): router ≈ crop32 in-distribution (Δ bal. acc −0.006, n.s.), better AURC than full image; oracle headroom 0.974.
- `cfe8429` exp: `scripts/eval_shift_external.py` (frozen policies on shift/external).
- Long run started ~10:35: EXP-009 external + EXP-008 shift pipeline (det+tta), ~1.5 h.

## 2026-11-20 — EXP-004 results; EXP-005 analysis fix; EXP-006 criterion
- EXP-004 inference + analysis done (`experiments/EXP-004-mask-quality/`: controlled.csv, predicted_by_dice.csv, results.json, figure).
- EXP-005 det/mc/tta scores done; analysis: per-fold regression pooling artefact found and fixed (−log(1−MSP) features, mean within-fold AUROC) in `scripts/eval_exp005.py` and `policy_eval._combined_features`.
- EXP-006 score-selection criterion changed to val AUROC for "crop wrong, full right" (reason in HANDOFF); preliminary EXP-006 running.

## 2026-11-20 — M0.4 pushed; M1 started
- Pushed `exp/m0-classification`; `main` fast-forwarded to `1361e81` (Kareem approved). Kareem: keep the EXP-002c segmenter, start M1, do M1.4 without asking.
- Branch `exp/m1-uncertainty` (+ `exp/m1-r3-seg-helps`): `b7ac0ee` seed configs; `8fab45b` EXP-004 degradation study; EXP-005 uncertainty sampling/scores; `3f6187e` selective metrics, router, conformal, BDNeuro prep + duplicate audit; `9e8b014` policy evaluation, corruptions, end-to-end pipeline.
- BDNeuro-MRI downloaded (112 MB, SHA-256 verified): 1,682 / 5,154 tumor images are Figshare duplicates → only 3,030 clean images used.
- Long runs started: segmenter seeds 1–2 (~4.6 h+), EXP-004 and EXP-005 inference.

## 2026-11-20 — M0.4 done: EXP-003 results logged (STOP gate)
- EXP-003 (40 runs, 4.1 h, 5-fold patient-disjoint, 3,064 slices): fair semester-1 baseline SimpleCNN bal. acc 0.733 [0.703, 0.765]; ResNet-18 full 0.928; best automatic pipeline ResNet-18 crop 32 px + predicted masks 0.941 [0.916, 0.961] (acc 0.948); masked ROI (semester-1 view) −0.079 vs full; crop 32 beats full with GT masks (+0.026) but not with predicted masks (+0.013, n.s.).
- New: `experiments/EXP-003-classification.md` + `results.json`; session log `sessions/2026-11-20-m0-4-classification.md`. Updated results-summary, thesis-map, presentation-bank (beats 10–12), environment (classifier epoch times), HANDOFF.
- *Why:* close M0.4 and report at the STOP gate.

## 2026-11-20 — M0.4 code; EXP-003 training started
- `18e6fe1` feat: classifier views (full, masked ROI, context crop), cls model factory (SimpleCNN, ResNet-18, EfficientNet-B0), cls metrics (bal. acc, macro-F1, MCC, AUROC, ECE, Brier, NLL), temperature scaling, paired confusion-matrix patient bootstrap; optimizer/schedule helpers moved to `utils/optim.py` (train_seg behaviour unchanged). 37 tests pass.
- `7cf0f70` exp: `scripts/train_cls.py`, `scripts/eval_cls.py`, 8 EXP-003 configs (SimpleCNN old recipe; ResNet-18 × 6 views; EfficientNet-B0 full).
- Training of 40 runs started 2026-11-20 00:02 (estimate 3.5–5.5 h from probes).
- *Why:* M0.4 of the approved plan, as approved by Kareem (no additions).

## 2026-11-19 — M0.3 pushed
- Pushed `exp/m0-segmentation` (`abc5efd..cf69bb2`) and fast-forwarded `main` `9c30667..cf69bb2` (Kareem approved). M0.4 on hold until Kareem says go.

## 2026-11-19 — M0.3 done: EXP-002 results logged
- EXP-002 (5-fold, patient-disjoint, 3,064 slices): a old recipe Dice 0.508 [0.475, 0.541] (fair semester-1 baseline); b new recipe 0.759 (+0.250); c ResNet-34 U-Net 0.786 [0.766, 0.806], HD95 14.4 px (+0.027 vs b). Planned target 0.85–0.93 not reached.
- New: `experiments/EXP-002-segmentation.md` + `results.json`, session log `sessions/2026-11-19-m0-3-segmentation.md`. Updated results-summary, thesis-map, presentation-bank (beats 8–9), environment (measured epoch times), HANDOFF.
- *Why:* close M0.3 with the numbers on file before M0.4.

## 2026-11-19 — M0.3 segmentation code; EXP-002 training started
- `abc5efd` feat: seg model factory (semester-1 UNet; ResNet-34 U-Net with decoder dropout), seg metrics (Dice/IoU/HD95 px/NSD), patient bootstrap.
- `6145871` exp: `scripts/train_seg.py` + configs EXP-002a (old recipe: 5 ep, bs 4, Adam 1e-3, no aug, fp32), 002b (same UNet, new recipe: ≤100 ep, cosine, AdamW, aug, AMP, early stop 15), 002c (pretrained ResNet-34 U-Net, lr 3e-4).
- Eval script `scripts/eval_seg.py`; vectorised `mean_ci`.
- *Why:* M0.3 of the plan; the fair semester-1 baseline and the improved segmenter for M1.

## 2026-11-19 — M0.2 data pipeline (EXP-001)
- `3923a2a` docs: README authors section removed (Kareem's request).
- New `src/mediscan/data/{figshare,splits,datasets,augment}.py`, `scripts/prepare_figshare.py`, `configs/data_figshare.yaml`, `tests/test_data_pipeline.py` (13 tests), tracked `data/splits/figshare_fold{0..4}.json`.
- EXP-001: 3,064 slices / 233 patients, patient-disjoint splits, orientation verified against tumorBorder (median IoU 0.970). Found: semester-1 images were transposed; no pixel spacing in the dataset → plan §2.2 HD95 in pixels.
- results-summary, thesis-map, presentation-bank updated.
- *Why:* M0.2 of the approved plan; every later experiment reads only these split files.

## 2026-11-19 — Phase 6 plan approved; M0.1 environment and structure done
- ADR-0007: Q1–Q5 approved (legacy move, `.venv` + CUDA torch, 256², Gradio, plan).
- `git mv` of semester-1 scripts, `conv.py`, `notebooks/` → `legacy/semester1/` (history kept); `03_check_pilot_data,py` → `.py`.
- New: `pyproject.toml`, `configs/base.yaml`, `src/mediscan/utils/repro.py`, package `__init__.py` files, `tests/` (pytest), `legacy/semester1/README.md`. README: Figshare dataset citation + setup. `.gitignore`: `/data/processed/`.
- `.venv` with torch 2.9.1+cu128 (GPU verified); pinned `requirements.txt` + `requirements-lock.txt`; `project-log/environment.md` (versions + GPU probe 0.102 s/step, 863 MiB). CLAUDE.md commands/folder map updated. pytest: 6 passed.
- *Why:* M0.1 of the approved plan (reproducible environment and structure before the data pipeline).

## 2026-11-19 — Phase 5 decision + Phase 6 plan draft (no code changes)
- **ADR-0006:** Kareem chose Option C, built as "B first" (R1 segmentation-quality-aware routing + R3 + R7, evaluated with the R6 protocol). Extras R4/R2/R5 are decided later.
- `plan-phase6.md`: milestones M0.1–M2, files and modules to create, experiment design EXP-001–009 with hypotheses, router definition, compute/disk budget, dependencies, risks, definition of done, and questions Q1–Q5.
- Environment facts checked: driver CUDA 13.3, 15.2 GB RAM, 37 GB free disk.
- `university-requirements.md` R1/R3 updated with how they are addressed.

## 2026-11-19 — Phase 5: idea scoring and options (no code changes)
- `ideas/idea-matrix.md`: numeric scores (N/F/T/M/D/Th, 1–5) for all ideas. R1 leads (26/30), followed by R3 (24), P0 and R7 (23), and R2 and R4 (22).
- `ideas/phase5-options.md`: Milestone 0 (common groundwork) plus 4 options with pitch, hypotheses, evaluation, risks and effort. Options: A safe, B recommended core, C ambitious, D product.
- Ref [12] decision: replace with Abdusalomov et al. 2023 (Kareem does not know the original source).
- *Why:* Phase 5 of the plan. The choice is pending, and an ADR will follow it.

## 2026-11-19 — Phase 4: state-of-the-art research (no code changes)
- 4 parallel research subagents (approved): T1 SOTA seg/cls + multi-task (25 verified), T2 uncertainty/XAI/HITL (38), T3 foundation/generative/edge/reports (27), T4 datasets/evaluation/semester-1 reference check (33 bib). Output in `research/topics/`, plus 13 notes in `research/papers/`.
- Main agent spot-checked 4 key sources via an independent fetch (Sharma 2026, Vangala 2026, Figshare API licence, Cheng 2015). All confirmed; caveats logged in `literature-matrix.md`.
- `research/references.bib`: merged 124 → **116** unique entries (de-duplicated by key and DOI).
- `research/literature-matrix.md` (core table + index), `research/research-summary.md` (takeaways, trends, datasets, evaluation standard, candidates R1–R7).
- `ideas/idea-matrix.md`: Phase 4 novelty verdicts (D11 and D12 common; E13 partly pre-empted; R1 not found) and research ideas R1–R7.
- ADR-0005 (drop B6; groundwork vs contribution; time not binding). Thesis map and presentation bank updated.
- *Why:* Phase 4 of the plan; the novelty claims must rest on verified literature.

## 2026-11-19 — Phase 3: future.txt analysis (no code changes)
- `ideas/idea-matrix.md`: all 20 `future.txt` items (E1–E6, A1–A3, B4–B7, C8–C9, D10–D12, E13–E14) plus the audit prerequisite P0, each restated with feasibility, effort, novelty, risks and a recommendation. *Why:* Phase 3 of the plan.
- Verified the re-downloaded raw data in `dataset/dataset/` (3,064 `.mat`, 233 patients, PID present, binary masks). **Patient leakage confirmed:** 43/50 clean test images come from training patients. `cvind.mat` folds are patient-disjoint. Updated audit §8.2, EXP-000 and the presentation bank.
- ADR-0002 accepted (docs local); ADR-0001 updated (checkpoints local only, no Release).
- Branch `research/phase3-future-analysis`; commit listed in the next entry's push.

## 2026-11-19 — Phase 2: repo cleanup, memory and logging setup
- **History rewrite (approved, ADR-0001):** fast-forwarded to `3337b1a`; created the backup bundle `../mediscan-backup-2026-11-19/mediscan-original-history.bundle`; removed `dataset/`, `data/pilot/{processed,roi_gt,roi_pred}/`, `outputs/` and `__pycache__` from all commits; force-pushed with a lease (`3337b1a...390d7a0`). Repo pack 225 MB → 210 KB. *Why:* the dataset and checkpoints were public by mistake (the ignore file was inactive).
- **Tag** `v1.0-semester1` → `390d7a0` (pushed).
- `d7d2330` chore: `.gitignore.txt` → `.gitignore`, new rules (data, weights, docs, caches, secrets, Claude state).
- `6bca2df` chore: `.claude/settings.json` plus the SessionStart and Stop hooks (ADR-0004).
- `fdf6251` docs: `CLAUDE.md`.
- `b7ee178` docs: Phase 1 audit, ADR-0001..0004, project-log skeleton (research, ideas, thesis map, presentation bank, university requirements).
- `82e56d0` exp: EXP-000, inference-only re-evaluation of the semester-1 checkpoints. *Why:* no semester-1 metrics were recorded anywhere.
- This entry, HANDOFF and the session log: docs commit on `chore/phase2-repo-setup`, merged to `main`.

## 2026-11-19 — Phase 1: audit (read-only)
- Added `project-log/00-project-understanding.md`. Main findings: contaminated val/test directories, image-level split, no recorded results, wrong dataset citation, CPU-only PyTorch.
