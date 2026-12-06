# Session 2026-12-06: A4, EXP-018 effect-study pre-specification (no runs)

**Goal:** session A4 of [plan-A-B.md](../plan-A-B.md): design the exposure → score test per [ADR-0014](../decisions/ADR-0014-a3-review-decisions.md) (MedSAM documented-exposure arm + perturbation probe), check weights and licences, write the EXP-018 pre-spec. Started by Kareem ("do session A4").

## Actions
- Read HANDOFF, plan-A-B, ADR-0014, EXP-011, EXP-017 (format, power rule).
- **Data check (counts only, no model run):**
  - BDNeuro has no masks → cannot give a Dice score [V].
  - BRISC v3 segmentation images = its tumour classification images (300/300 byte-identical) [V]; 4,793 masks.
  - EXP-017 attribution of BRISC tumour images: 4,511 strong Figshare copies (2,857 distinct Figshare slices; all similarity fits), 257 non-Figshare Nickparvar images (figshare_class none; meningioma 241 = 156 ax / 51 co / 36 sa, pituitary 15, glioma 1), 2 borderline [V].
- **MedSAM training data:** text of the local supplement extracted with a small stdlib script (scratchpad; a downloaded `pypdf` wheel was blocked by the permission system, so not used). Suppl. Table 2 (MR) lists Figshare (233, internal), BraTS 1,251, Meningioma-SEG-CLASS 191, crossMoDA 227 and others; **no** Nickparvar, SARTAJ, Br35H or BRISC row [V].
- **MedSAM Methods** (arXiv 2304.12306v3, read by fetch; the Nature page needs a login and the supplement PDF is over the fetch tool's 10 MB limit): 80/10/10 random split at 3D-scan/case level; **no data augmentation**; boxes from expert masks with 0–20 px perturbation; 150 epochs; initialised from SAM ViT-B, prompt encoder frozen [V].
- **Weights / licences:** MedSAM `wanglab/medsam-vit-base` Apache-2.0, cached [V, EXP-011]; SAM `facebook/sam-vit-base` Apache-2.0, not gated, 93.7 M parameters, commit `70c1a07f` [V, HF API]; not cached (~375 MB). PMC-CLIP not checked (dropped by ADR-0014).
- Wrote the draft pre-spec [EXP-018](../experiments/EXP-018-medsam-exposure-effect.md).

## Findings / design
- New option found in A4: BRISC **re-annotated** 2,857 Figshare slices. This gives a second, independent mask for the very images MedSAM trained on → arm E2 (annotation exposure). It holds only if the BRISC masks were not derived from the Figshare masks; gate G0 checks this first.
- Recommended design: three primary DiD estimands vs SAM ViT-B (MedSAM's unexposed parent): E1 image exposure (BRISC copies of Figshare vs BRISC non-Figshare, meningioma, BRISC masks), E2 annotation exposure (Figshare vs BRISC mask on the same image), P horizontal-flip probe (MedSAM never saw flips). Holm over the three. Estimated A5 GPU time 1.5–2.5 h [I].

## Outcome
**STOP: the EXP-018 draft waits for Kareem's approval** (choice points 1–4 in the pre-spec). No code or run.

## Close
- Kareem: "approved" → all four recommended options; EXP-018 status set to APPROVED and frozen by the closing commit. Next: A5.
