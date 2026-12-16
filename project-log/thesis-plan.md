# Thesis plan: requirements and gap analysis (2026-12-04)

Sources read 2026-12-04 [V]:
- `thesis requirement/`, downloaded by Kareem from https://ym.fsm.edu.tr/Yazilim-Muhendisligi-Bolumu-Egitim--Mezuniyet-Projesi: Rules, Writing Guideline, Design II Final Evaluation Form, Scope & Requirements Document, inner and outer covers. The page lists 8 documents; the proposal form and the Design I evaluation form were not downloaded and are not needed now.
- Semester-1 thesis `docs/final report1.pdf` (20 pages, 01.2026; the source is `docs/final report.docx`) and slides `docs/Final project presentation.pdf`.

## 1. What Design II requires [V]
- **Deliverables (Rules Art. 6):**
  - poster + poster presentation, held in the last week of classes; without it the student cannot take the final;
  - oral presentation with Q&A (the final exam);
  - report in spiral binding to the committee before the poster session;
  - after passing, a signed hard-bound report. Without it the grade is recorded as Fail.
- **Grading (Design II Final Evaluation Form):**
  - **25 % writing:** guideline format, citations, graph quality, describes the work, own words;
  - **45 % project study:** simulations / software application, literature review, objectives vs results, recommendations and future work;
  - **10 % poster;**
  - **20 % presentation and oral exam.**
- **Format (Writing Guideline):**
  - A4, Times New Roman 12, 1.5 line spacing, justified, 6 pt before and after paragraphs; first-order headings in BOLD CAPITALS starting on a right-hand page;
  - figures and tables numbered by chapter (Figure 3.2), captions below figures and above tables, ending with a period;
  - page numbers: Roman in the front matter, Arabic from the Introduction, bottom centre, 11 pt;
  - references by author-year or by number [1]. Semester 1 used numbers.
- **Required order:**
  1. outer cover, inner cover (with jury signatures), approval page;
  2. dedication (optional), preface (≤ 1 page);
  3. contents, abbreviations, tables list, figures list, symbols list;
  4. **English abstract (1–3 pages) + Turkish extended abstract "ÖZET" (3–5 pages, ≥ 300 words)**;
  5. Introduction, at least **3 chapters** besides the introduction, Conclusions and recommendations;
  6. References, Appendices, **Resume (CV)**.
- **Content (Scope & Requirements doc):** problem and motivation, scope, literature survey, methodology, project management (work-package schedule + risk table), impact (society, health, safety, economy, sustainability, environment); system design, tasks accomplished.

## 2. Semester-1 report: keep, fix, add
**Keep (rewrite lightly):** Background on MRI and tumours (1.1), motivation (1.2), Dice/IoU definitions (1.3, 3.4), U-Net background, overall structure.

**Must fix [V, audit `00-project-understanding.md`, novelty re-check]:**
- §3.2 and §4.6 say the test set prevents data leakage. That is false for semester 1 (EXP-000: 43/50 test images come from training patients). Present it honestly as a finding.
- §1.2 mentions "no tumor cases". The Figshare data has only 3 tumour classes.
- §3.5 says ROI masking improves classification. It is contradicted: masked ROI scores −0.079 vs the full image (EXP-003).
- **References:** 0/12 are correct as cited.
  - [2] is a Kaggle dataset we never used.
  - [3]–[10] have wrong authors, titles or journals (T4 §6).
  - [11] was not found.
  - [12] should be replaced by Abdusalomov et al. 2023.
  - Add Cheng 2015 and the Figshare DOI (CC BY 4.0 attribution).
- Figure numbering (Figure 1 → Figure 1.1), the cover ("Design I" → "Design I & II"), and the date.

**Missing sections to add:** approval page, preface, lists (abbreviations, tables, figures), English abstract + Turkish extended ÖZET, Conclusions & recommendations, appendices, CV, project management (schedule + risk table), impact.

**New chapters from semester 2 (sources in `thesis-map.md`):**
- Literature review extended:
  - patient-wise evaluation (Badža 2020);
  - uncertainty, selective prediction and conformal prediction;
  - closest work: Nguyen 2026 and Janouskova 2024;
  - SAM / MedSAM;
  - external datasets (BDNeuro).
- Materials and methods:
  - data and patient-wise 5-fold CV;
  - models;
  - uncertainty scores;
  - router;
  - conformal referral;
  - shift and external protocol;
  - pre-specification.
- Results: EXP-000 (semester-1 audit), EXP-002/003 (baselines), EXP-004–009 (mask quality, uncertainty, router, shift, external), EXP-006b, EXP-010 (R4), EXP-011 (R2).
- Software: the `mediscan` package, tests, the Gradio demo, released weights (evaluation criterion "software application").
- Discussion: limits, negative results, threats to validity.
- Figures: `images/fig_pipeline`, `fig_leakage`, `fig_sem1_vs_now`, plus the EXP figures.

## 3. Decisions (2026-12-04, [ADR-0010](decisions/ADR-0010-thesis-format.md))
- Authors: both (Mudar Shawakh, İbrahim Gökdemir), same supervisor.
- Word, built on `docs/final report.docx`.
- Turkish ÖZET: Claude drafts, a Turkish speaker checks.
- Dates unknown. Poster size or template: still unknown (ask the supervisor).

## 4. Chapter outline (decided 2026-12-04; Kareem: "do what you find suitable")
The university gives the outline in two documents. The **Scope & Requirements Document** ("Solution Design and Technical Analysis Document") lists Introduction (problem, motivation, scope), Related Work, Project Requirements, System Design and Tasks Accomplished. The semester-1 report followed it. The **Writing Guideline** requires Introduction, at least 3 further chapters (e.g. Materials and Methods, Results and Discussion) and Conclusions and Recommendations. The Scope document also asks for project management (schedule + risk table) and impact. The final outline keeps the semester-1 chapter names, so semester-1 text can be reused, and adds the missing parts:

0. Front matter: outer and inner covers, approval page, preface, contents, abbreviations, tables, figures, symbols, English SUMMARY (1–3 pages), Turkish ÖZET (3–5 pages).
1. INTRODUCTION: background (MRI, tumours), problem definition and motivation, main purpose and objectives, project scope, contributions, report organisation.
2. LITERATURE REVIEW: the semester-1 review with corrected references, plus patient-wise evaluation, uncertainty and referral, foundation models (MedSAM), closest work (Nguyen 2026, Janouskova 2024), gap.
3. PROJECT REQUIREMENTS (METHODOLOGY): data and patient-wise CV, metrics, segmentation and classification models, mask-quality score, router, calibration and conformal referral, shift and external protocol, pre-specification.
4. SYSTEM DESIGN AND IMPLEMENTATION: architecture (`fig_pipeline`), `mediscan` package, configs and reproducibility, tests, Gradio demo, released weights.
5. TASKS ACCOMPLISHED AND RESULTS: semester-1 audit (EXP-000), EXP-002 to EXP-011.
6. DISCUSSION: findings vs objectives, negative results, limitations and threats to validity, impact (health, society, economy, sustainability, environment).
7. PROJECT MANAGEMENT: work packages and schedule, risk table (including the GPU-crash mitigation).
8. CONCLUSIONS AND RECOMMENDATIONS: conclusions, future work.
REFERENCES · APPENDICES (CLAIM checklist, extra tables) · RESUME (CV, both authors).

## 5. Poster (Graduation Project II) [V]
- **Source:** announcement https://bm.fsm.edu.tr/duyuru/Bitirme-Projesi-II-Dersi-Poster-Sunumlari2025-05-14-10-20-09am (dated 14 May 2025).
  - **Colour print, 70 × 100 cm, using the sample template.** The poster session was on 30 May 2025, 10:00–12:00, in the H-Block exhibition area.
  - **Caveat:** this is the **Computer Engineering** department's announcement for **spring 2025**. Software Engineering's current-term rules and date are unknown.
- **Template:** `~/Downloads/FSMVU_bitirme_poster_taslagi.pptx`. Portrait, 70 × 100 cm, Times New Roman.
  - Title 66 pt; student(s) and advisor 54 pt; section headers 60 pt; body 32 pt.
  - 3 columns, 2 logos at the top, footer "FSMVÜ Bilgisayar Mühendisliği Bölümü Bitirme Projesi Posteri, 2024–2025" (to be changed to Software Engineering, 2025–2026).
  - Example sections (in Turkish): GİRİŞ, AMAÇ, ÖN İŞLEME, METOT, SONUÇ (with a table), TARTIŞMA.
- Poster language: **English** (Kareem, 2026-12-04). The template section names will be translated (INTRODUCTION, AIM, ...).

## 6. Writing setup and status
- **Where:** `docs/thesis/` (git-ignored, local only). **Kareem 2026-12-04: keep the thesis out of the (public) repo**; a private backup is his choice.
  - Chapter sources: `src/front.md`, `src/ch1.md` … (simple Markdown).
  - Cover data: `meta.json`.
  - Builder: `build/build.js` (docx 9.5.1, installed locally in `build/node_modules`).
  - Output: `Mediscan_AI_Thesis_DRAFT.docx`.
  - Rebuild: `cd docs/thesis/build && node build.js`.
- **What the builder does:**
  - **Formatting (Writing Guideline):**
    - A4; margins 4 cm on the binding side and 2.5 cm on the other three (from the guideline's Figure 2.1).
    - Times New Roman 12, 1.5 line spacing, justified, 6 pt before and after paragraphs.
    - Chapters start on a new page; headings use the Word heading styles, so the table of contents updates in Word.
  - **Page numbering:** none on the covers, Roman in the front matter, Arabic from Chapter 1, bottom centre at 11 pt.
  - **Captions:** "Figure 1.1" below figures, "Table 3.1" above tables.
  - **Citations:** `[@key]` from `project-log/research/references.bib`, numbered in order of first use. Only verified bib entries can be cited; an unknown key stops the build.
- **Checked visually:** exported to PDF with Word (COM) and rendered with PyMuPDF (scratchpad). 35 pages, 50 references.
- **Status 2026-12-04:** chapters 1–3 drafted.
  - The front matter has placeholders: preface, abstracts, abbreviations, and the lists of tables and figures (to be inserted in Word).
  - Changes from the semester-1 text:
    - wrong claims fixed ("no tumor" class, "prevents data leakage", "ROI reduces noise");
    - the "MRI machine" photo dropped (it appears to be a CT scanner [I]), replaced by the Figshare example slices (EXP-001 `samples.png`);
    - the old workflow figure (it has a "No Tumor" output) replaced by `images/fig_pipeline`;
    - the semester-1 literature review kept with corrected citations;
    - [11] "YOLObb" dropped (not found); [12] replaced by Abdusalomov 2023.
  - Bib fix: Preetha 2025 author list corrected (it was "R, Preetha and others").
- **Next:** chapters 4–8, then the abstracts (English, then a Turkish ÖZET draft), abbreviations, preface, appendices (CLAIM checklist) and CVs.

## 7. Status 2026-12-04 (evening): full first draft
- **Review fixes (thesis-review-ch1-3.md) applied:**
  - **Content:**
    - Eq. 3.3 now defined exactly as implemented (the B₁–B₃ raw masks vs the LCC reference M; empty-mask rule);
    - the headline robustness numbers carry CIs, plus a multiple-comparisons note;
    - Table 2.1 lists the published Figshare results with split, metric and mask source;
    - §1.2 gives the semester-1 numbers with their settings;
    - Ch. 3 adds stakeholders, a use-case diagram (`images/fig_usecases`) and requirements with acceptance criteria and verification;
    - the conformal limitations are stated (shared validation fold; slice- vs patient-level), and the τ objective is justified together with the EXP-012 A check;
    - the GT-train/pred-test mismatch is stated;
    - the external data is "described by its authors as independent"; mirrored copies are reported.
  - **Format:**
    - chapters start on odd pages (one section per chapter);
    - equations are Word OMML;
    - list of symbols; front matter in the TOC (outline level); TOC single-spaced;
    - small tables kept on one page; abbreviations as a list;
    - student numbers under the names; backticks stripped;
    - American spelling in the figures; new example-slice figure without labels (`images/fig_examples`).
- **New chapters 4–8 + appendices A (pre-spec commits) and B (reproduction), resume placeholders, preface, abbreviations, symbols, SUMMARY, Turkish ÖZET draft.**
  - Rendered via Word → PDF: 75 pages, 51 references.
  - Pages 28, 40, 72 and 74 are intentionally blank (odd-page chapter starts for double-sided printing).
- **Contribution split:** Kareem confirmed the split on 2026-12-04. It is used in the preface and in Ch. 7 Table 7.1.
- **Ch. 7 states real completion dates** from the git history (semester-2 work 19 Nov – 4 Dec 2026).
- **Ch. 7 §7.4 contains an AI-assistance statement.** Kareem should check it against the university policy.
- **Still open for Kareem / İbrahim:**
  - the date on the covers ("[Month 2026]") and the CVs (`src/resume.md`);
  - a native check of the ÖZET;
  - the ÖZET is about 1.5 pages, while the guideline asks for 3–5 pages → extend after the review;
  - insert the lists of tables and figures in Word (References → Table of Figures).

## 8. Changes 2026-12-04 (late)
- AI-assistance statement removed from §7.4 (Kareem).
- Kareem asked to "distribute the dates on the whole semester". Claude did not invent completion dates. Instead:
  - the git-derived completion dates were removed from Table 7.1;
  - a month grid (Table 7.2, Scope-document format) was added for the authors to fill in with the months each WP was actually worked on;
  - Appendix A keeps the real commit dates, which are public in the repository.
- A second independent supervisor review was started on the full draft.

## 9. Version v0.4 (2026-12-05)
- Per-chapter revision with coordinated agents; process, error found, figure changes and checks in [thesis-review-v0.4.md](thesis-review-v0.4.md).
- Versions are kept in `docs/thesis/versions/` (v0.3 and v0.4 docx + Markdown sources).
- v0.5 (2026-12-05): Asare 2026 credited for the BDNeuro duplication; EXP-015 flip-blind screen result in 5.8/8.1/App. A.

## 10. Pending thesis changes, deferred to the final write-up (ADR-0012, 2026-12-06)
Do not write these now; apply them in the final session (T merged with A6/B3).
1. **Cite Uddin & Ferdouse 2026** (`uddin2026leakage`, J Imaging Inform Med). It is a flip-aware audit of 7 datasets that already reports "79.0% [of Figshare images] matched BDNeuro-MRI". Present our BDNeuro audit as **confirming** it (Ch. 1, 3, 5.8, 6, 8, Summary, ÖZET).
2. **What stays ours:** tracing of the copies to 229/233 Figshare patients; the effect on the crop classifier's external score (0.931 → 0.845); EXP-015 narrowed to "hash-only screens such as Asare's miss all 2,296 mirrored copies".
3. **Remove** the Ch. 8 publication candidate "mirrored copies" and any wording that implies published screens ignore flips.
4. **Cite Farhan/Shahriar et al. 2026** (GitHub, manuscript submitted to J Neurosci Methods; needs a bib entry marked "submitted manuscript"). It overlaps crop32 / ROI with a context margin, the shortcut analysis and duplicate-screened BDNeuro. Position our work against it in Ch. 3 and Ch. 6.
5. **EXP-011 / MedSAM:** MedSAM's Suppl. Table 2 lists the Figshare brain tumour dataset (233) as internal development data, so MedSAM probably saw our test slices. Add this to the EXP-011 discussion (the conclusion is unchanged).
6. Add the results of Track A and Track B (plan-A-B.md) when they exist.
8. **EXP-022 (2026-12-06):** the external result becomes the 374 truly clean BDNeuro images: average 0.721, crop32 0.756, full 0.607 (was 0.841 / 0.845 / 0.779 on 733, of which 359 are Figshare copies scoring 0.92–0.95). Item 2's "0.931 → 0.845" becomes "0.931 → 0.845 → 0.756 (crop)". State that 336 of the 374 come from the non-Figshare part of Nickparvar (Kaggle). ADR-0013: the average stays the final system; the crop's external advantage is reported as a finding.
9. **EXP-022 C2:** cvind folds leak for 191 slices (7 same-subject groups, Kareem's labels). Classification changes ≤ 0.005 (footnote); segmentation Dice is reported as non-leaky main (EXP-002c 0.795, EXP-002a 0.519) with the all-slice numbers beside it.
10. **EXP-020 (Track B):** marginal LAC hides a meningioma coverage gap (0.78 at α 0.10); class-conditional (M1) and patient-weighted (M4) calibration raise it to about 0.87 with no extra referrals, but no method certifies per-class coverage (pre-specified rule not met); coverage collapses under shift and externally. The conformal wording must say "marginal, in-distribution" everywhere; ADR-0013 recommends M1 at α 0.05 (not certified).
11. **EXP-017 (Track A, RQ1; A3 2026-12-06):** 44 confirmed PMC-OA copies in 20 articles (2012–2022); Figshare 20 slices (0.65 %) / 18 of 233 patients (7.7 %), but 4 slices are from the creators' own 2012 paper (origin, not republication) → 16 slices / 14 patients in 7 later articles; Nickparvar 18; BRISC 0. Counts are a lower bound: stage-2 miss ≈ 2 % of 14,287 failed candidates (≈ 286 copies, mostly tumour-free; stretched copies not recovered). Single rater, intra-rater κ 0.96 (same-day re-label: limitation). Only 1/44 captions credits a dataset. Kaggle sets contain figures from 2014–2017 case reports (paper → dataset). Query-set audit confirms Uddin (Nickparvar 98.6 %, BRISC 93.2 % of Figshare) and shows 336/374 'clean' BDNeuro images are Nickparvar copies (≈ 90 % precision in the review). ADR-0014: no PMC-OA effect arm (MDE 0.21).
12. **EXP-018 (Track A, RQ2; A5 2026-12-07):** MedSAM (developed on Figshare) vs its unexposed parent SAM ViT-B, three pre-specified DiDs: image exposure +0.001 [−0.039, +0.041], annotation exposure +0.015 [−0.003, +0.031], flip probe +0.001 [−0.038, +0.036]; none significant (Holm). Report as a bounded null ("at most ≈ 3–4 Dice points"). 2,017/2,857 BRISC copies of Figshare are left-right mirrors (amendment 1 used them mirrored back). MedSAM scores below SAM with exact boxes in our pipeline (limitation). Figure `EXP-018-medsam-exposure-effect/fig_exp018_forest.png`.
7. Still open from before: cover month, CVs, Table 7.2 months, ÖZET native check and length, lists of tables and figures, poster.

## 11. Version v0.6 (2026-12-07, sessions B3 + A6 + T)
- Items 1–6 and 8–12 of §10 **applied** (details and the choices made without asking: `sessions/2026-12-07-b3-a6-writeup.md`). Built `versions/Mediscan_AI_Thesis_v0.6.docx` + `src_v0.6/`.
- Structure changes: new §3.11 (Track A methods), §5.6.4 (EXP-020), §5.11 (Track A results); summary is §5.12; Tables 5.9–5.17 renumbered; Figure 5.7 (EXP-018 forest); objective 7; WP9.
- Item 7 still open: cover month, CVs, Table 7.2 months (incl. WP9), ÖZET native check and length, lists of tables and figures, poster; WP9 responsible (default MS).

## 12. Pending after the demo update (2026-12-11, branch `feature/demo-v2`)
- Ch. 4 §4.5 (demo) and Figure 4.2 describe the old demo (standard referral at α 0.1, no training-data check). Update: per-class referral (M1, α 0.05) by default with the standard rule as an option; the answer of a one-class set is that class (can differ from the top probability under M1, as in EXP-020 scoring); training-data check with the frozen EXP-016/017 detector against the 3,064 Figshare slices (≈ 0.3 s per image; switched off without the outputs/ files); "About the model" tab. Screenshot: `images/demo_app.png`.
- Ch. 4 test table: `test_demo` 6 → 9 tests; new `test_lookup` (2); suite 139 → 144. Module table: `dedup.lookup`. Ch. 3 F6 / N5 still hold (copy check adds ≈ 0.3 s).
- Ch. 6/7 can mention the demo as the place where Track A and Track B reach the user.
- Update 2026-12-16: "no tumour" handled by stating the assumption (Kareem, option C): Ch. 4 demo text and the limitations (Ch. 6/8) need one sentence: the system assumes the slice shows a tumour (trained on tumour slices only; no "no tumour" class); detecting tumour presence is out of scope / future work (could use the no-tumour images of Nickparvar or BRISC).
- Update 2026-12-12: the demo default is now **M1 at α 0.10** (Kareem: refer more). Ch. 4 needs one sentence: with these models α 0.10 refers more (8.8 % vs 5.5 %) and gives fewer wrong answers (2.2 % vs 3.5 %) than α 0.05, at lower coverage (0.890 vs 0.936; EXP-020); §3.8/§5.6.4 keep recommending M1 at α 0.05 for coverage, so the text must say the demo favours referral over coverage. Also: expert comparison (`mediscan.expert`, new `test_expert` 5; suite 149).
## 13. Version v0.7 (2026-12-16): demo text (§12 applied)
- Built `docs/thesis/versions/Mediscan_AI_Thesis_v0.7.docx` + `src_v0.7/` (124 pages in Word, 60 references). Render check of pp. 37–44 (Word PDF): tables and Figures 4.2–4.4 render correctly.
- Ch. 4: §4.1 sequence text + Figure 4.2 redrawn with the copy checker and the expert outline (`scripts/make_thesis_figures.py`; Figure 4.1 demo box text, scripts count 25 → 40 to match the text); Table 4.1 + `dedup.lookup`, `expert`; §4.4 150 tests, Table 4.2 `test_demo` 9 + `test_lookup`/`test_expert` 8, coverage 71 % of 2,475 statements (pytest-cov, data and GPU available), copy check 38 % verified end to end; §4.5 rewritten: two checks, default per-class α 0.10 with the EXP-020 trade-off and a pointer to the α 0.05 recommendation of §6.3, timing (analysis ≈ 150 ms, copy check ≈ 240 ms, measured 2026-12-16 on the RTX 3050), "assumes a tumour" notices; new Figure 4.4 (`images/demo_app.png`); two referred examples kept; §4.6 release v2 with the example masks.
- Figure 4.3 redrawn with the rule explicit (`scripts/make_demo_case_figure.py`, per-class α 0.1; same sets and decisions as before).
- Ch. 5 objective table and Ch. 7 WP7: 150 tests, 71 %. Ch. 6 §6.3 limitation: the demo states the tumour assumption on every result. Ch. 8 already lists "scans without a tumor" as future work.
- Still open for the final version: §10 item 7 (cover month, CVs, Table 7.2 months incl. WP9, ÖZET native check and length, lists of tables/figures in Word, poster); supervisor feedback on the paper outline.
