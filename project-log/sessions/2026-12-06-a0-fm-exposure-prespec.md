# Session 2026-12-06: A0, proposal A setup and pre-specification

## Goal
Session A0 of [plan-A-B.md](../plan-A-B.md): create the branch, pre-specify EXP-016 (detector validation) and EXP-017 (PMC-OA scan), and settle the embedder, storage and query-set decisions. No runs.

## Actions
- Branch `research/a-fm-exposure` created from `docs/thesis-v0.4` (which holds the plan and ADR-0012; 13 commits ahead of `main`).
- Checked inputs [V]:
  - `data/processed/figshare_256` (3,064 × 256², uint8) and `bdneuro_256` (5,154);
  - native data: `dataset/dataset/data/*.mat` and `dataset/external/bdneuro_v7/Brain_Tumor_MRI_Dataset_Final.zip`;
  - the `scripts/eval_exp015.py` dihedral helpers;
  - free disk on C: is 27 GB.
- PMC-OA on Hugging Face [V, HF API]:
  - revision `1d2296e9c022a24e82a47e524d53f0915b98c926`;
  - `images.zip` is 22,746,087,463 bytes;
  - `pmc_oa.jsonl` has the fields image/caption/alignment_type/alignment_score; image names are `PMC<id>_Fig<n>_<k>.jpg`.
- Asked Kareem the three A0 decisions:
  - **Embedder:** "ask an agent acting as a senior in the field". The review agent recommends a bake-off of SSCD `sscd_disc_mixup` (prior favourite), DINOv2 ViT-S/14 and ResNet-50 (Uddin's model), selected on the dev half at a fixed 1 % candidate budget. It also gives the input-handling rules (grayscale → 3 channels, SSCD at 288 px, whitening learned on a separate PMC-OA sample, top-k plus threshold candidates, 2 × 2 tiles for large images). Key facts it verified: SSCD 61.5 µAP vs DINO 32.2 on DISC2021 (arXiv 2202.10261, Table 2); DINOv2 publishes no copy-detection benchmark; Xu et al.'s SigLIP flags were the same view in different patients. Recorded in EXP-016 "Embedder choice".
  - **Storage:** Kareem freed space (26.5 GB) and will free more → download the zip if ≥ 35 GB is free at A2 start, else stream; keep the corpus embeddings in fp16 locally.
  - **Query sets:** Figshare + BDNeuro + BRISC + Nickparvar. BRISC is on Mendeley Data (DOI 10.17632/c7dj4pwhcv; paper arXiv 2506.14318, Sci Data 2026) [search snippets; licence U]. Nickparvar is on Kaggle (needs Kareem's login; CC0 per secondary sources only [U]).
- Wrote [EXP-016](../experiments/EXP-016-detector-validation.md):
  - synthetic suite: 9 transform families, 400 sources per patient half; 20 hard-negative Figshare patients per half removed from the DB; 20k PMC-OA background;
  - two-stage detector: embedding + global dihedral correlation or SIFT/RANSAC + NCC;
  - baselines B1–B5;
  - gate: core recall ≥ 0.95 (lower bound ≥ 0.90), HN false-match upper bound ≤ 1 %, ≤ 2 false background verifications per 10k, scan ≤ 6 h; one repair round allowed.
- Wrote [EXP-017](../experiments/EXP-017-pmcoa-scan.md):
  - chunked, resumable stage-1 scan;
  - canonical-source attribution of the composites to Figshare;
  - blinded two-rater adjudication with decoys and κ;
  - Europe PMC tracing;
  - primary outcome: share of images and Figshare patients exposed (Wilson CIs);
  - A3 → A4 rule: < 20 exposed patients = "few" [I, provisional].
- Added `pizzi2022sscd` to references.bib.

## Outcome
Both pre-specs are written and committed. They are not frozen until Kareem approves them (STOP).

## Open questions for Kareem
1. Approve EXP-016 and EXP-017 as written (or name changes).
2. Download Nickparvar from Kaggle into `dataset/external/nickparvar/` (zip as downloaded). Should Claude fetch BRISC from Mendeley in A1, after reading its licence?
3. Is the provisional "≥ 20 exposed Figshare patients" cut-off for the PMC-based effect study acceptable for now (A4 replaces it with a power calculation)?
4. İbrahim as the second rater in A3: confirm availability (about 2–4 h).

## Kareem's answers (same day) and close-out
1. "approved" → both pre-specs are marked APPROVED and frozen.
2. "you can download, and send me a link if you want me to":
   - BRISC v3 downloaded: its licence read first (CC BY 4.0, Mendeley API), 260,175,408 bytes, SHA-256 matches; 6,000 classification images (glioma 1,401, meningioma 1,635, pituitary 1,757, no tumour 1,207).
   - The Mendeley description says "balanced" classes, but the counts are not balanced [V].
   - Nickparvar needs a Kaggle login → link sent to Kareem.
3. "do the better for the results" → EXP-017 amendment 1: power-based MDE rule instead of a fixed count of 20 patients.
4. "we will see if needed" → EXP-017 amendment 2: single-rater fallback.

Next: session A1.
