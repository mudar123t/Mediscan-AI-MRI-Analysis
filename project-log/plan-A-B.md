# Plan: proposal A (FM pretraining exposure) and proposal B (conditional conformal referral)

- **Status:** APPROVED 2026-12-06 ([ADR-0012](decisions/ADR-0012-plan-A-B-approval.md)). Thesis writing is deferred: session T is merged into the final write-up (A6/B3), and the pending changes are listed in [thesis-plan.md](thesis-plan.md) §10.
- **Background:**
  - [ideas/2026-12-05-open-brainstorm.md](ideas/2026-12-05-open-brainstorm.md) (proposals A and B);
  - [research/2026-12-05-proposal-A-cheap-checks.md](research/2026-12-05-proposal-A-cheap-checks.md) (PMC-OA access and speed probe);
  - [research/2026-12-05-gemini-report-A-check.md](research/2026-12-05-gemini-report-A-check.md) (novelty: A is still open, medium-high confidence).
- **Design rule:** each session below is self-contained and fits one fresh Claude Code session.

## How to run a session
1. Start a **new** Claude Code session and type: `Read project-log/HANDOFF.md and project-log/plan-A-B.md, then do session <ID>.`
2. The session does only its own scope. It ends at its **STOP gate** with:
   - a summary;
   - updated HANDOFF, CHANGELOG and session log;
   - small commits on the session's branch (no push without showing it first);
   - the open questions for Kareem.
3. Each experiment is **pre-specified in writing and committed before it is run** (as EXP-015 was).
4. Before any run longer than about 30 min, Claude states the expected time and waits for Kareem's go. Long GPU runs use resumable chunks and auto-retry (the AMD driver hangs).
5. Each session lists its **inputs** (files that must exist) and **outputs** (files it leaves behind), so the next session never depends on chat memory.

## Suggested order
**Changed 2026-12-06 (Kareem):** A2 runs before B1; the two checks found in A1 (EXP-012 external recompute, cvind fold leakage) come after A2. New order: A0 ✅ → A1 ✅ → A2 → checks → B1 → B2 → A3 → A4 → A5 → B3 → A6 + T.

`A0` → `A1` → `B1` → `A2` (overnight) → `B2` → `A3` → `A4` → `A5` → `B3` → `A6` + `T` (final write-up) → `A7` (optional).
B sessions do not depend on A, so either track can pause without blocking the other.

---

## Session T: thesis correction (DEFERRED to the final write-up, ADR-0012; items in thesis-plan §10)
- **Goal:** remove the overclaim found on 2026-12-05.
- **Inputs:**
  - `docs/thesis/src/`;
  - literature-matrix rows 12, 30 and 31;
  - EXP-011 note;
  - `uddin2026leakage` in references.bib.
- **Do:**
  - cite Uddin & Ferdouse 2026 and Farhan et al. 2026 (a bib entry marked "submitted manuscript");
  - present our BDNeuro audit as confirming Uddin, adding the tracing to 229/233 patients and the 0.931 → 0.845 effect;
  - narrow the EXP-015 sentence to "hash-only screens";
  - remove the "mirrored copies" publication candidate in Ch. 8;
  - add to the EXP-011 discussion that MedSAM was developed on Figshare (Suppl. Table 2);
  - rebuild as v0.6 and check the render.
- **Outputs:** `docs/thesis/versions/Mediscan_AI_Thesis_v0.6.docx`, `src_v0.6`, and a CHANGELOG entry.
- **Time:** one session, no GPU.
- **STOP:** Kareem reads the changed paragraphs.

---

## Track A: are brain-tumour benchmarks inside medical foundation-model training data, and does that inflate scores?

**Research questions**
- RQ1, prevalence: which share of Figshare, BDNeuro (and optionally BRISC, Nickparvar) images appears, exactly or transformed, in PMC-OA, and which papers republished them?
- RQ2, effect: do FMs score higher on images or patients they were exposed to?
- RQ3, tool: a validated, flip- and rotation-aware and crop-tolerant detector, released with the paper.

**Branch:** `research/a-fm-exposure`. **Experiments:** EXP-016 to EXP-019.

### A0: setup and pre-specification (no runs)
- **Inputs:**
  - `data/processed/figshare_256`, `data/processed/bdneuro_256`;
  - `scripts/eval_exp015.py` (dihedral helpers);
  - the probe script and results in the cheap-checks note.
- **Do:**
  - create the branch (ADR-0012 already records the approval);
  - write the pre-specs for EXP-016 (detector validation) and EXP-017 (PMC-OA scan): thresholds, outcomes and decision rules;
  - decide which embedding model to use (DINOv2 ViT-B/14 vs SigLIP vs ResNet-50 as used by Uddin) — Claude proposes, Kareem picks;
  - decide on storage: stream PMC-OA (C: has 21 GB free) or use an external drive;
  - decide whether to add BRISC or Nickparvar as query sets (needs a download or a Kaggle login by Kareem).
- **Outputs:** `experiments/EXP-016-*.md`, `experiments/EXP-017-*.md` (pre-specs only).
- **Time:** one session.
- **STOP:** Kareem approves the pre-specs.

### A1: build and validate the detector (EXP-016)
- **Inputs:** the A0 pre-spec.
- **Do:**
  - write `src/mediscan/dedup/` (small pure functions: dihedral transforms, embedding, k-NN search, NCC/SSIM verification) and `scripts/run_exp016.py`, plus tests;
  - build a synthetic suite: inject known Figshare and BDNeuro slices into a sample of about 20k PMC-OA images, with flips, rotations, crops of 70–95 %, rescaling, JPEG compression, contrast changes, text or arrow overlays, and placement inside a multi-panel figure;
  - measure recall and precision for each transformation, including the false-match rate on unrelated brain-MRI figures (the trap Xu et al. describe).
- **Outputs:** detector code, tests, `EXP-016/results.json`, and the chosen operating thresholds.
- **Time:** about 1 h of compute.
- **STOP:** the results decide whether the detector is good enough for A2.

### A2: scan PMC-OA (EXP-017), the long run
- **Inputs:** the validated detector from A1 and the EXP-017 pre-spec.
- **Do:**
  - stream `images.zip` (1.85 M images) and embed it in resumable chunks;
  - search against the ~10–100k query embeddings (all 8 orientations);
  - write a candidate list with similarity scores.
- **Run:** about 3 h on the RTX 3050 [I, from the probe]. **Announced first and run overnight with auto-resume.** It can be split across computers by zip range (see below).
- **Outputs:** `outputs/exp017/candidates.parquet` (local), with a summary and counts in the EXP-017 log.
- **STOP:** before any verification work.

### A3: verify and trace the matches — DONE 2026-12-06 (EXP-017 parts 3–5; ADR-0014: A4 uses MedSAM + perturbation probe, no PMC-OA arm)
- **Inputs:** A2 candidates and `pmc_oa.jsonl` (captions, PMC IDs).
- **Do:**
  - pixel-check each candidate (NCC/SSIM after the best transform);
  - render side-by-side pairs for review by eye — **Kareem and İbrahim review them**, blind to the score where possible;
  - trace confirmed matches to Figshare patients and classes;
  - list the source papers (PMC IDs): which papers republished benchmark images, and in which year;
  - compute RQ1 prevalence with confidence intervals.
- **Outputs:** the EXP-017 results, an adjudication sheet, and RQ1 tables and figures.
- **Time:** one session, plus about 2–4 h of review by you two.
- **STOP:** **Decision point.**
  - If there are no or very few matches, A becomes a "clean bill of health" result plus the tool: still publishable, but the effect study shrinks.
  - If there are many, go to A4.

### A4: effect study design (EXP-018 pre-spec, no runs) — DONE 2026-12-06 (EXP-018 approved: MedSAM vs SAM ViT-B, arms E1 image exposure, E2 annotation exposure, P flip probe)
- **Inputs:** A3 results and MedSAM Supplementary Table 2 (Figshare listed as development data).
- **Do:** design the exposure → score test. Candidates (Claude proposes, Kareem picks):
  - (i) **PMC-OA-trained models** (for example PMC-CLIP, if its weights are available): zero-shot and linear-probe accuracy on exposed vs unexposed slices, matched by class and patient;
  - (ii) **MedSAM:** Figshare (documented exposed) vs the 733 clean BDNeuro images (unexposed), with the domain difference controlled through our own CNN as a reference;
  - (iii) a **perturbation probe**: the score gap between original and lightly perturbed exposed images vs unexposed ones.
- First check that the model weights and licences are available.
- **Outputs:** the EXP-018 pre-spec.
- **Time:** one session.
- **STOP:** Kareem approves the design.

### A5: run the effect study (EXP-018) — DONE 2026-12-07 (no detectable exposure effect in any primary arm; amendment 1: mirrored copies used)
- **Do:** the runs from the approved design, with patient-bootstrap CIs.
- **Time:** an estimated 2–6 h of GPU in total [I]; confirmed in A4 and announced before the run.
- **Outputs:** EXP-018 results, figures and the conclusion.
- **STOP:** review.

### A6: write-up — DONE 2026-12-07 (thesis v0.6; research/paper-outline-A.md; research/release-plan-A.md); STOP: supervisor reads the outline
- **Do:**
  - write a thesis section (new §5.x or a chapter-6 subsection) plus Ch. 1 and Ch. 8 edits, and build v0.7;
  - write a paper outline (target: a MICCAI/MIDL workshop or the NeurIPS Datasets & Benchmarks track) for the supervisor;
  - prepare the release plan for the code and match lists. Image re-distribution is not allowed, so only IDs are released.
- **STOP:** the supervisor reads the outline.

### A7 (optional): more corpora
- ROCOv2, MedICaT, and a sample of SA-Med2D-20M / IMed-361M, using the same pipeline. Each corpus is one scan session, a natural job for a second computer.

---

## Track B: conformal referral that holds for each class, patient and mask quality

**Research question:** can referral keep its promised coverage for each tumour class (meningioma is weak at present), for patient clusters, and when the segmentation is poor, using only stored outputs?

**Branch:** `research/b-conditional-conformal`. **Experiment:** EXP-020 (EXP-021 optional).

### B1: inventory and pre-specification
- **Inputs:**
  - the stored calibrated probabilities for crop, full and average (EXP-006, EXP-014);
  - `ens:disagree` (EXP-005);
  - the 13 shift conditions (EXP-008);
  - the 733 clean BDNeuro images (EXP-012).
- **Do:**
  - check that all the files exist and line up;
  - pre-specify the methods: standard LAC (the current method), class-conditional (Mondrian) conformal, conformal conditioned on mask quality (tertiles of `ens:disagree`), and a patient-clustered calibration;
  - pre-specify the metrics: coverage and set size for each class, shift condition and mask-quality bin, plus the referral rate;
  - set the decision rule.
- **Outputs:** the EXP-020 pre-spec.
- **Time:** one session, CPU only.
- **STOP:** Kareem approves.

### B2: run EXP-020
- **Do:**
  - write a small `src/mediscan` module and a script, with tests;
  - run all methods on in-distribution data, the shift conditions and BDNeuro;
  - compute patient-bootstrap CIs.
- **Time:** minutes to about 1 h on CPU [I].
- **Outputs:** EXP-020 results and figures.
- **STOP:** review. Optional: new shift types (motion, bias field) as EXP-021, about 1–2 h of GPU, announced first. **B2 done 2026-12-06 (EXP-020); EXP-021 skipped (ADR-0013).**

### B3: thesis integration — DONE 2026-12-07 (thesis v0.6, §3.8, §5.6.4, Ch. 6 limitations)
- Update §5 (referral), the Ch. 6 discussion and the Ch. 7 limitations. Build a new thesis version, together with or after A6.

---

## Running sessions on another computer
- **Splittable:** A2 (the PMC-OA scan, by zip-entry range), A7 (one corpus per machine), and B2 (any CPU).
- **Requirements:**
  - the same git commit, `.venv` requirements and config on every machine;
  - a copy of `data/processed/*_256` (public datasets);
  - each machine returns only a small result file (candidate list or JSON), which A3 merges.
- **Sequential, must stay in order:** A1 → A2 → A3 → A4 → A5.

## Rough calendar [I]
- T: 1 session.
- Track A: about 7 sessions over 3–5 weeks, plus your review time in A3.
- Track B: 3 sessions, about 1–2 weeks.
- The machine time is small (A2 about 3 h, A5 about 2–6 h); most of the time is design, review and writing.
