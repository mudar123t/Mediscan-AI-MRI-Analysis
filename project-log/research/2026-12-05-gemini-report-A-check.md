# Our check of the Gemini Deep Research report for proposal A (2026-12-05)

Report: [novelty_audit_report_for_proposal_a.md](novelty_audit_report_for_proposal_a.md); prompt: [2026-12-05-gemini-deep-research-prompt-A.md](2026-12-05-gemini-deep-research-prompt-A.md).

## Gemini's verdict
"NOT DONE (Confidence: High)". The verdict agrees with our own checks. However, the evidence base is thin, so **we rate the confidence as medium** [I]:
- Gemini ran only 24 Google searches and opened 7 sources. Most arXiv pages failed with "NOT_IN_SEARCH_INDEX".
- It could not find the Farhan/Shahriar GitHub repository, which exists; we opened it on 2026-12-05. Its coverage therefore has gaps.

## Claims we checked
| Gemini claim | Our check | Result |
|---|---|---|
| The MedSAM "dataset list" (medsam-datasetlist.github.io) documents Figshare Brain Tumor and BraTS **in MedSAM's training data** | We downloaded the page and its data file `medsam-datalist.xlsx`. The page title is "Public Medical Image Datasets for Segmentation Foundation Models" and its intro says "This list curates accessible medical image segmentation datasets." It contains the rows "Figshare Brain Tumor Dataset" and BraTS. | **Overstated.** This is a general curated list of public datasets, not MedSAM's training list. The MedSAM paper (arXiv 2304.12306, 20 pp, read) names its sources only in Supplementary Tables 1–4, which are not in the arXiv PDF. Whether Figshare was in MedSAM's training data is still **[UNKNOWN]**. |
| Xu, Wu & Ryu 2026 is titled "A Controlled Audit of Pretraining Contamination in Public Medical Vision–Language Benchmarks" | The arXiv abstract page (v2, 21 Oct 2026) shows "Measuring Pretraining Contamination in Public Medical Vision-Language Benchmarks". | **Wrong title** in Gemini's report. The content description (VQA benchmarks vs PMC-OA-beta, 19.8 % SLAKE-En near-neighbours) matches the abstract. No brain-MRI classification benchmark is named in the abstract. |
| Uddin & Ferdouse 2026: [UNVERIFIED], "within-dataset only" | We read the full text on 2026-12-05. | Gemini's description is incomplete: the paper also does flip-aware cross-dataset overlap (Figshare → BDNeuro 79.0 %). It has no FM-corpus analysis, so Gemini's conclusion holds. |
| Shahriar/Farhan repository: "NOT FOUND" | We opened it on 2026-12-05. | Gemini missed it. |
| New: Parampottupadam et al., "Rare, Distinctive, Memorized", ICML MemFM 2026 workshop (OpenReview iHevqczT2u) | Not verifiable by us: OpenReview shows a bot-check page. | **[UNVERIFIED]**. According to Gemini, it covers fine-tuning canary memorization (privacy), not pretraining contamination of benchmarks. Kareem can open the link in a browser. |
| BiomedParseData and BrainSegFounder list BraTS | Not checked by us. | Plausible; it does not affect A, because BraTS is not one of our core 2D benchmarks. |

## What this changes for A
- **Risk:** some segmentation-FM corpora probably include Figshare openly. "Figshare is in FM X" would then be trivial, not a finding. Novelty must come from:
  - (1) **undocumented** copies in literature-scraped corpora (PMC-OA, PMC-15M, ROCO/ROCOv2, MedICaT), including mirrored copies and panels;
  - (2) the **effect** study, i.e. whether exposure inflates scores.
- **Opportunity:** a model that openly trained on Figshare gives a ready-made "exposed" condition for the effect study [I].
- **Scoop risk named by Gemini [I]:** the Xu/Wu/Ryu group, which already has a PMC-OA-beta overlap pipeline, and the DKFZ group (Kirchhoff, Maier-Hein, Floca).
- **Still open before committing:**
  - read Xu et al. in full (does any part touch brain MRI?);
  - open the Parampottupadam paper in a browser;
  - find MedSAM's Supplementary Table 1 (Nature supplementary file).

## Follow-up (same day)
- **Parampottupadam et al. 2026** (Kareem opened the OpenReview page; screenshot): "Rare, Distinctive, Memorized: Auditing Memorization in Fine-Tuned Medical Foundation Models", ICML 2026 Workshop MemFM poster, published 04 Jun 2026. It studies privacy memorization of canaries during **fine-tuning** (loss-difference score, DP-LoRA). It does not study pretraining contamination of benchmarks, so it is **not relevant to A's novelty** [V].
- **MedSAM training data:** the Nature Communications supplementary PDF is open access (https://static-content.springer.com/esm/art%3A10.1038%2Fs41467-024-44824-z/MediaObjects/41467_2024_44824_MOESM1_ESM.pdf; local copy `docs/MedSAM_NatCommun2024_supplementary.pdf`). Table 2 lists "Brain Tumor Dataset Figshare [32], [33] | MR-T1ce | Brain tumor | 233" and BraTS (1251) as **internal** datasets, i.e. used for development with a random 80/10/10 split [V]. Gemini's conclusion was therefore right, but its source was wrong.
- **Consequences:**
  - (1) Figshare is openly inside MedSAM's training data. For A, MedSAM is a *documented* exposed model, which is usable as a positive control or as the exposed arm of the effect study [I].
  - (2) Our own EXP-011 used MedSAM on Figshare test slices. A note has been added to EXP-011, and the thesis should mention it.
- **Xu, Wu & Ryu, full text** (arXiv 2606.10066v2, 28 pp, read 2026-12-05; local copy `docs/Xu2026_2606.10066.pdf`):
  - 0 mentions of "brain", "tumor", "Figshare", "flip", "rotat", "compound" or "subfigure" [V]. "MRI" appears only as a SLAKE-En modality subgroup (Table 6).
  - Matching is image-level near-neighbour search (SigLIP) without transformations or panel handling, adjudicated by eye.
  - Code: https://github.com/brucechanglongxu/medvlm-contamination-audit.
  - Conclusion: it does not cover A's benchmarks or A's transformation- and panel-aware matching. Its released pipeline and PMC-OA-beta IDs could be reused or compared against [I].
