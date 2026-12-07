# EXP-018: Does documented training-data exposure inflate a medical foundation model's scores? (effect study, RQ2)

**Status:** PRE-SPECIFICATION, **APPROVED by Kareem 2026-12-06** ("approved", all four recommended options: arms E1 + E2 + P; unexposed set = BRISC non-Figshare meningioma; control = SAM ViT-B; primary prompt = exact GT box). Drafted in session A4; frozen by the commit that records this line. Later changes go in "Amendments", dated, before results are seen. Design basis: [ADR-0014](../decisions/ADR-0014-a3-review-decisions.md) decision 3, extended in A4 by arm E2.
**Session that runs it:** A5. **Branch:** `research/a-fm-exposure`. **Seed:** 18.

## Question
MedSAM was developed on the Figshare brain-tumour dataset. Does it segment Figshare images better than comparable images it never saw, and does it prefer the Figshare masks it was trained on, beyond what its unexposed parent model (SAM) shows on the same images?

## Facts the design rests on
| Fact | Status | Source |
|---|---|---|
| MedSAM Suppl. Table 2 (MR datasets) lists "Brain Tumor Dataset Figshare, MR-T1ce, Brain tumor, 233" as **internal** (development) data. It also lists BraTS (1,251), Meningioma-SEG-CLASS (191), crossMoDA (227) and other brain sets. | [V] | local `docs/MedSAM_NatCommun2024_supplementary.pdf`, text extracted 2026-12-06 (A4) |
| The same table has **no** row for Nickparvar ("Brain Tumor MRI Dataset"), SARTAJ, Br35H or BRISC (BRISC is from 2025, after MedSAM). | [V] for the table rows; [I] that MedSAM saw none of these images through another listed dataset | same |
| Internal datasets were split randomly 80 / 10 / 10 (training / tuning / validation) at the **3D-scan / case level**. Split lists are not released. So about 80 % of Figshare cases were trained on, and we cannot tell which. | [V] text; [U] which cases | Ma et al. 2024, arXiv 2304.12306v3 Methods (read by fetch, 2026-12-06) |
| Training used **no data augmentation** (no flips or rotations); box prompts were taken from the expert masks with a random 0–20 px perturbation; 150 epochs; initialised from SAM ViT-B with the prompt encoder frozen. | [V] | same |
| MedSAM weights `wanglab/medsam-vit-base`: Apache-2.0, ungated, cached locally (EXP-011). | [V] | EXP-011 |
| SAM weights `facebook/sam-vit-base`: Apache-2.0, not gated, 93.7 M parameters (same architecture as MedSAM; MedSAM's initialisation). Not cached yet (about 375 MB to download). | [V] HF API 2026-12-06, commit `70c1a07f` | huggingface.co/api/models/facebook/sam-vit-base |
| BRISC 2025 v3 (CC BY 4.0) has expert masks for all 4,793 tumour images (segmentation images are byte-identical to the tumour classification images: 300/300 checked). | [V] | zip listing, SHA-1 check 2026-12-06 |
| EXP-017 attribution of the BRISC tumour images: 4,511 are strong Figshare copies (2,857 distinct Figshare slices, all fitted by a similarity transform); 257 are non-Figshare Nickparvar images (figshare_class "none": meningioma 241, pituitary 15, glioma 1); 2 are borderline (excluded). | [V] | `EXP-017-pmcoa-scan/attribution.csv` |
| BDNeuro (incl. the 374 clean images) has **no masks**, so it cannot be used for a segmentation score. | [V] | `data/processed/bdneuro_256` |
| PMC-CLIP / PMC-OA-trained models: not used (ADR-0014; the PMC-OA arm is under-powered). | decided | ADR-0014 |

## Models
- **M = MedSAM** (exposed to Figshare, documented).
- **S = SAM ViT-B** (`facebook/sam-vit-base`): same architecture and MedSAM's starting point, never trained on medical data → unexposed to every image here. It is the control that absorbs differences in image difficulty and domain between groups.
- **R = our U-Net** (EXP-002c, stored out-of-fold predictions): trained on Figshare's annotation style but not on the slice it predicts. Used only as a descriptive reference in arm E2.
- Same inference for M and S, as in EXP-011 (preprocessing variant B): grayscale → min-max [0, 1] → 3 channels → HF `SamProcessor` (1024², ImageNet normalisation); fp16 autocast; output = 256² low-resolution mask logits, sigmoid > 0.5. Masks are compared at 256² (nearest-neighbour resize of the reference mask).

## Prompts
- **Primary:** the bounding box of the reference mask (scaled to 1024 coordinates), no jitter (MedSAM's own evaluation protocol).
- **Secondary:** 8 boxes jittered by U(0, 20) px per side in 1024 coordinates (MedSAM's training perturbation), RNG `default_rng([18, arm, image_index, j])`; the outcome is the mean Dice over the 8.
- In arm E2, the box is the bounding box of the **union** of the two masks, so neither annotation is favoured.

## Image sets
- **X (exposed, BRISC copy):** for each Figshare slice with a strong BRISC copy, the copy with the most SIFT inliers. The similarity transform (Figshare → BRISC) is re-estimated with the EXP-016 `local_verify` code. **Near-identity rule:** keep only copies that are not mirrored, with |rotation| ≤ 2° and isotropic scale within ±5 % of the size ratio. The kept count is reported.
- **U (unexposed):** the 257 BRISC tumour images with figshare_class "none" (non-Figshare Nickparvar sources, i.e. SARTAJ / Br35H origin [I]).
- **F (exposed, original):** the Figshare slice itself, rendered from the native 512² `.mat` (as MedSAM trained on it).
- Reference masks: BRISC masks for X and U; for F, the Figshare mask and the BRISC mask warped into Figshare coordinates (inverse of the fitted transform, nearest-neighbour).

## Arms and estimands
### E1, image exposure (primary 1)
- Population: **meningioma only** (U has 241 meningioma; 15 pituitary and 1 glioma are too few). X = the near-identity meningioma copies. Both groups: BRISC JPEG files, BRISC masks, the same pipeline. So only the source of the images differs, and with it the exposure.
- Outcome: Dice vs the BRISC mask, primary prompt.
- **Estimand:** DiD₁ = [Dice_M(X) − Dice_M(U)] − [Dice_S(X) − Dice_S(U)]. Positive = MedSAM gains more on its exposed images than its unexposed parent does.
- Plane imbalance (U: 156 axial / 51 coronal / 36 sagittal): X is reweighted to U's plane distribution (post-stratification); unweighted values are reported too.

### E2, annotation exposure (primary 2)
- Population: all F slices with a near-identity BRISC copy (all three classes).
- Per model: Δ = Dice(pred, Figshare mask) − Dice(pred, warped BRISC mask), on the same image with the same (union) box.
- **Estimand:** DiD₂ = Δ_M − Δ_S. Positive = MedSAM prefers the annotation it was trained on, more than SAM does. SAM's Δ captures fixed differences between the two annotations (e.g. one is systematically tighter).
- Descriptive: Δ_R of our U-Net (Figshare style, but unexposed slice). If Δ_M ≈ Δ_R, the preference may be "style", not item memory [I]; this cannot be separated further.
- **Gate G0 (run before E2, logged):** (a) registration check: image NCC of the warped BRISC image vs the Figshare image ≥ 0.90, else the pair is excluded; Kareem looks at 30 random overlays. (b) Independence check: if the median Dice(Figshare mask, warped BRISC mask) ≥ 0.95, the BRISC masks are probably derived from the Figshare masks, E2 cannot measure anything, and it is **not run** (reported as such).

### P, perturbation probe (primary 3: horizontal flip)
- MedSAM never saw flipped images (no augmentation). If it memorised exposed images, its score should drop more when an exposed image is flipped than when an unexposed one is.
- Perturbations (image, mask and box transformed together; the prediction is compared in the perturbed frame):
  - **primary:** horizontal flip;
  - secondary: rotation +5° (bilinear image, nearest mask), isotropic rescale 0.9 with zero padding.
- Population: E1's sets (X and U, meningioma, BRISC masks). Secondary: F with Figshare masks (the exact training pairs) vs U.
- drop = Dice(original) − Dice(perturbed), per image.
- **Estimand:** DiD₃ = [drop_M(X) − drop_M(U)] − [drop_S(X) − drop_S(U)].

## Statistics
- **Clusters:** Figshare-derived images (X, F) by subject: PID, with PIDs sharing an MR base merged (ADR-0014 decision 2). U has no patient IDs → clusters = connected components of within-BRISC rule-(a) edges (64² dihedral correlation ≥ 0.96), which in A3 linked neighbouring slices [I: proxy for subject]. This limitation is stated.
- Cluster bootstrap, 2,000 resamples, groups resampled independently, models paired (same resample for M and S). Two-sided 95 % percentile CIs.
- **Multiplicity:** Holm over the three primaries (DiD₁, DiD₂, DiD₃ hflip) at family-wise α = 0.05 (bootstrap p-values by CI inversion). All secondaries are reported unadjusted and labelled secondary.
- **Reading (fixed now):**
  - DiD > 0 with Holm-adjusted p < 0.05 → evidence that exposure inflates MedSAM's score (report size in Dice points).
  - Otherwise → "no detectable exposure advantage". Report the upper CI limit as a bound ("at most X Dice points").
  - DiD < 0 significant → reported as is, no reinterpretation.
- **Power note (not a gate):** the expected SE is unknown before the run (no SAM numbers yet). The achieved MDE = 2.8 × SE is reported for each primary.
- Dilution: about 20 % of Figshare cases were not trained on (tuning + validation split, unknown which), so any true effect is diluted by up to about 20 % [I]. Stated, not corrected.

## Not done (to keep the test clean)
- No other model, prompt type, threshold, perturbation or subgroup beyond those above. No tuning on the outcome.
- No classification arm (MedSAM does not classify; PMC-CLIP dropped by ADR-0014).
- BDNeuro is not used (no masks).

## Run plan (A5)
- New code: `src/mediscan/exposure/` (set building, transform refit and warp, perturbations, DiD and bootstrap; small pure functions, tests) + `scripts/run_exp018.py` (steps `sets`, `g0`, `infer`, `analyse`; per-unit outputs, resumable). Config `configs/exp018.yaml`, copied into the run.
- Inference count per model ≈ E1/P X+U (≤ 708 Figshare meningioma slices + 241) × 4 conditions + F (~2,800) × 4 conditions ≈ 16,000 image embeddings, plus the jittered boxes (decoder only, cheap). Two models → about 32,000 embeddings ≈ **1.5–2.5 h GPU** [I, from EXP-011's 175 ms/image incl. 9 decodes]. A probe of 50 images gives the exact estimate, announced before the run. Auto-retry wrapper with `pipefail` (GPU reliability rule).
- CPU parts: transform refit for ~2,900 pairs (≈ 10–20 min [I]), G0 overlays, bootstrap.
- Outputs: `outputs/exp018/` (local), `EXP-018-medsam-exposure-effect/results.json` and figures (tracked).

## Choice points (decided 2026-12-06: Kareem approved the recommended option in each)
1. **[DECIDED: recommended option] Arms:** all three (recommended) / only E1 + P (the ADR-0014 scope; E2 is new in A4) / another subset.
2. **[DECIDED: recommended option] Unexposed set:** BRISC non-Figshare meningioma, 241 images (recommended: same files, same annotator, has masks) / the 5 fully new BDNeuro images (no masks → not usable for Dice).
3. **[DECIDED: recommended option] Controls:** SAM ViT-B as the unexposed twin (recommended) / our U-Net only (it is itself "domain-exposed" to Figshare, so it cannot separate exposure from domain).
4. **[DECIDED: recommended option] Primary prompt:** exact GT box (recommended, MedSAM's protocol) / jittered boxes as primary.

## Amendments
### Amendment 1 (2026-12-07, session A5): **APPROVED by Kareem 2026-12-07** — choice (iii) mirrored copies (mirrored back) in E2 and in X (E1 and P); 1a interpretations accepted; G0(a) overlays: "Registration OK"; go for the GPU run. Committed before the run. With (iii): X 698 meningioma / 82 subjects, F 2,857 / 204, all 2,857 pass G0(a); median Dice(Figshare mask, warped BRISC mask) 0.875 < 0.95 → E2 runs. The P secondary "F vs U" keeps the 340 non-mirrored F meningioma slices (frozen F population). Originally drafted as: Written before any MedSAM/SAM outcome was seen (only the CPU set building, gate G0 and a timing probe whose outputs were discarded have run)
**1a. Factual corrections and interpretations of the frozen text (no choice needed, Kareem to confirm):**
- U = 242 meningioma (not 241) + 15 pituitary + 0 glioma (not 1); planes 155 ax / 51 co / 36 sa (filename codes). Source: `attribution.csv` (240 Nickparvar-attributed + 2 "kept").
- X selection order taken literally: per Figshare slice, the BRISC copy with the most inliers is chosen first, then the near-identity rule is applied (a slice whose best copy fails is dropped).
- Arm P uses E1's sets **with E1's plane post-stratification** (unweighted reported as secondary). The P secondary "F vs U" uses the F meningioma slices of the frozen population (Figshare masks, box = Figshare-mask box), also post-stratified by plane (the plane of the BRISC copy).
- Boxes are taken from the 256 reference mask × 4 (as in EXP-011), for all arms. Jitter = each side moved **outward** by U(0, 20) px in 1024 coordinates (MedSAM training code enlarges the box); seed `[18, set code (X 1, U 2, F 3), index in set, j]`.
- rot5 = +5° with OpenCV's sign (counter-clockwise), about the image centre.
- Post-stratification target = U's observed plane shares, held fixed in the bootstrap.
- If E2 were not run, Holm would run over the remaining primaries (not needed: G0b passed).

**1b. Finding that changes the sample sizes [V, `outputs/exp018/sets/sets_summary.json`]:** of the 2,857 refitted best BRISC copies, **2,017 are left-right mirrors** of the Figshare slice; otherwise all are exact (|rotation| 99th pct 0.04°, scale ratio 0.9996–1.0003, 0 failed fits). The frozen near-identity rule excludes mirrors, so:
| | frozen (no mirrors) | mirrors undone (lossless `fliplr`) |
|---|---|---|
| X (E1, P) meningioma | 340 images / 75 subjects | 698 / 82 |
| F (E2) all classes | 840 / 176 | 2,857 / 204 |
| GPU (probe, both models) | ≈ 35 min | ≈ 63 min |
The pre-spec expected "≤ 708" X and "~2,800" F, so the mirror exclusion was not foreseen. A mirror is lossless to undo; for E2 the BRISC copy only supplies the mask, so a mirror is just part of the registration.
**Choice for Kareem:** (i) keep as frozen; (ii) allow mirrored copies (mirrored back) in E2 only; (iii) allow them in E2 and in X (E1 and P). Code switch: `sets.allow_mirrored` in `configs/exp018.yaml` (now both false).
**Caveat [U]:** in which orientation MedSAM's developers read the Figshare `.mat` files is unknown (it depends on their reader). If they saw it mirrored or transposed relative to our MATLAB-orientation rendering, then E1's "exposed" images are not pixel-identical to what MedSAM saw, and the sign of the hflip probe P would invert. The test stays valid as a two-sided asymmetry test; the interpretation would be stated with this caveat.

**1c. Gate G0 (automatic parts) [V, `outputs/exp018/g0/g0.json`]:**
- (a) Registration: NCC (warped BRISC vs Figshare, 256²) min 0.9935, median 0.9983 on the 840 frozen pairs; 0 excluded (mirrored-back pairs: min 0.9934). Orientation check vs `figshare_256/masks.npy`: median Dice 1.000.
- (b) Independence: median Dice(Figshare mask, warped BRISC mask) **0.900** [IQR 0.825–0.936] (glioma 0.804, meningioma 0.933, pituitary 0.873); 14.8 % of pairs ≥ 0.95; BRISC/Figshare area ratio 1.03 → **< 0.95, so E2 runs.** Mirrored-back pairs: median 0.861.
- (a) by eye: 30 random overlays `outputs/exp018/g0/g0_overlays.png` (+ 10 mirrored-back, `g0_overlays_mirrored.png`) **PENDING Kareem's look.** Claude's look [I]: all aligned; the mask differences are annotation style (Figshare glioma outlines larger and polygonal, BRISC tighter on enhancement; #518 the two masks mark different structures, Dice 0).

## Results (run 2026-12-07 11:08–12:18, session A5; accepted by Kareem 2026-12-07) [V]
**Run:** `bash scripts/run_exp018.sh` at commit `859b139` (amendment 1 approved); config `configs/exp018.yaml` (copied to `outputs/exp018/config_*.yaml`); seed 18; RTX 3050 Laptop 4 GB; MedSAM 33.4 min + SAM 35.3 min, no retry needed; 7,637 embeddings per model, all units complete. Outputs: [results.json](EXP-018-medsam-exposure-effect/results.json), [fig_exp018_forest.png](EXP-018-medsam-exposure-effect/fig_exp018_forest.png); per-unit records and packed masks in `outputs/exp018/infer/` (local).
**Samples:** X 698 meningioma (82 subjects; 358 mirrored back), U 242 (125 clusters), F 2,857 (204 subjects, all G0-ok). Cluster bootstrap, 2,000 resamples.

### Primary (DiD in Dice, MedSAM minus SAM; Holm over three)
| Arm | DiD [95 % CI] | MDE (80 %) | p | Holm p | Reading (pre-specified) |
|---|---|---|---|---|---|
| E1 image exposure (X vs U, plane-weighted) | +0.001 [−0.039, +0.041] | 0.058 | 0.97 | 1.00 | no detectable exposure advantage (≤ 0.041) |
| E2 annotation exposure (Figshare vs BRISC mask) | +0.015 [−0.003, +0.031] | 0.024 | 0.092 | 0.28 | no detectable exposure advantage (≤ 0.031) |
| P horizontal flip (X vs U, plane-weighted) | +0.001 [−0.038, +0.036] | 0.052 | 0.98 | 1.00 | no detectable exposure advantage (≤ 0.036) |

### Secondary (unadjusted)
- E1 unweighted +0.000 [−0.035, +0.038]; E1 jittered boxes −0.008 [−0.050, +0.033].
- P: rot5 −0.003 [−0.022, +0.015]; scale 0.9 +0.003 [−0.028, +0.033]; hflip unweighted −0.008 [−0.040, +0.026]. On the exact Figshare training pairs (F, Figshare masks) vs U: hflip +0.006 [−0.030, +0.042], rot5 −0.018 [−0.040, +0.003], scale 0.9 −0.019 [−0.049, +0.012]. Jittered-box versions: all CIs include 0.
- E2 by class: **glioma −0.028 [−0.059, −0.000], meningioma +0.012 [+0.005, +0.019], pituitary +0.075 [+0.057, +0.092]** (opposite signs; pooled ≈ 0). E2 jittered +0.013 [−0.004, +0.029].

### Descriptive
- Dice with exact GT box (BRISC masks): MedSAM X 0.797 / U 0.790; SAM X 0.945 / U 0.939. Both models gain the same ≈ 0.007 on the exposed images.
- E2 per model, Δ = Dice vs Figshare mask − Dice vs BRISC mask: MedSAM −0.001 [−0.010, +0.008]; SAM −0.017 [−0.030, −0.002]; our U-Net (trained on Figshare's annotation style, slice unseen) **+0.039 [+0.027, +0.050]**. MedSAM does not lean towards the Figshare annotation the way a model trained on Figshare's labels does; the small positive DiD comes from SAM leaning towards the (tighter) BRISC masks.
- Mean flip drops are ≤ 0.011 Dice for every model and group; rescale 0.9 costs MedSAM 0.023 (X) / 0.012 (U).
- **Exploratory sanity check (not pre-specified):** MedSAM under-segments in this pipeline (median predicted/reference area 0.75 vs SAM 0.98) and scores below SAM even on Figshare originals with Figshare masks (meningioma 0.75 vs 0.94; glioma 0.54 vs 0.82). This matches EXP-011's GT-box check (0.818 on Figshare val). Mirrored-back X behave like non-mirrored X (MedSAM 0.792 vs 0.803).

### Conclusion
- **No detectable exposure effect in any primary arm.** MedSAM, documented as developed on Figshare, does not segment Figshare images (exact copies, re-encoded by BRISC) better than comparable unseen meningioma images, relative to its unexposed parent SAM (bound: ≤ 4.1 Dice points). It is not more fragile under a flip on exposed images (≤ 3.6), and it does not prefer the Figshare annotation over an independent re-annotation (≤ 3.1).
- The E2 class pattern (pituitary +0.075, glioma −0.028) is secondary and unadjusted, and it could be annotation style rather than memory [I]. It is reported, not interpreted as exposure.

### Limitations
- About 20 % of Figshare cases were MedSAM tuning/validation cases (unknown which): the effect is diluted by up to ≈ 20 % [I].
- [U] the orientation in which MedSAM's developers read the `.mat` files; the hflip probe is read two-sided.
- The U clusters are a proxy for subjects (rule-(a) components).
- The level gap (MedSAM < SAM, under-segmentation) means the results hold for the HF port with preprocessing variant B (as frozen); MedSAM's own reported numbers were not reproduced here.
- Primary MDEs of 0.058 / 0.024 / 0.052: effects smaller than about 2–6 Dice points cannot be excluded.
