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
