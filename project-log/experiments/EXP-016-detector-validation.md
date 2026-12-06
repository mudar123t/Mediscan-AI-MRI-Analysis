# EXP-016: Validate a transformation- and panel-aware copy detector (synthetic injected copies in PMC-OA)

**Status:** PRE-SPECIFICATION, **APPROVED by Kareem 2026-12-06** ("approved") and frozen by the commit that records this line, before any A1 code. Drafted in session A0 ([plan-A-B.md](../plan-A-B.md)); pre-spec commit `a880a53`. Any later change is logged below as a dated amendment, with the reason, before results are seen.
**Track / RQ:** proposal A, RQ3 (tool). It also gates EXP-017 (the PMC-OA scan).
**Branch:** `research/a-fm-exposure`. **Seed:** 16 (all sampling and random transforms).

## Question
Can a two-stage detector find copies of brain-tumour benchmark slices inside a literature-figure corpus (PMC-OA)? It must find them when the copies are flipped, rotated, cropped, rescaled, recompressed, re-windowed, annotated or placed inside a multi-panel figure. It must not flag different patients' slices that only look alike (the trap that Xu, Wu & Ryu 2026 report: most embedding flags were "same-view images of different patients").

## Data
- **Query database (DB) for this experiment:**
  - Figshare (3,064 slices, 233 patients; native 512 px from `dataset/dataset/data/*.mat`; PIDs and classes from `data/processed/figshare_256/metadata.csv`), minus the hard-negative patients below;
  - the 733 clean BDNeuro images (EXP-012: the rows of `data/processed/bdneuro_256/metadata.csv` not flagged as direct, mirrored, ambiguous or flip-ambiguous), as native JPEGs.
  - Every DB image is embedded in all 8 dihedral orientations, so the corpus side is embedded once.
  - BRISC and Nickparvar are not needed to validate the detector; they join the DB in EXP-017.
- **Patient halves:** Figshare patients are split into a **dev** half and a **test** half (stratified by majority class, seed 16). All thresholds and choices are made on dev only. Every reported number comes from test.
- **Hard-negative patients (P_HN):** 20 Figshare patients per half, all their slices removed from the DB and placed in the corpus. A match from one of their slices to the DB is a **false match**: a different patient, scanned with the same protocol and showing the same view. This is the hardest realistic trap. Each HN slice enters the corpus twice: as stored, and after the realistic chain F9.
- **Positive sources:** per half, 300 Figshare slices (100 per class, from patients not in P_HN) and 100 BDNeuro clean images (the dev and test BDNeuro samples are disjoint) = 400 sources per half.
- **Background:** 20,000 PMC-OA images (`axiong/pmc_oa`, revision `1d2296e9c022a24e82a47e524d53f0915b98c926`, random zip entries, seed 16), 10,000 per half. Real benchmark copies may exist among them. Every background flag is therefore checked by eye (see Outcomes) and is not assumed to be false.

## Injected copies (one copy per source per family; 9 × 400 = 3,600 positives per half)
| Family | Transformation |
|---|---|
| F1 exact | JPEG re-encode, quality 95, 256 px |
| F2 dihedral | one of the 7 non-identity flips and rotations (balanced across sources) |
| F3 crop | keep 90 %, 80 % or 70 % of each side, random position (balanced: one level per source) |
| F4 rescale | shorter side 128 or 192 px, then JPEG quality 75 |
| F5 JPEG | quality 30 |
| F6 intensity | gamma 0.6 or 1.6, or a 5–95 % window stretch |
| F7 overlay | an arrow plus 1–3 text characters, white or yellow, covering ≤ 10 % of the area |
| F8 panel | one tile in a 1×2, 1×3 or 2×2 grid; the other tiles are random background images; white gutters; total width 450–700 px |
| F9 realistic chain | random dihedral + crop 85–95 % + resize to 224 + gamma U(0.8, 1.25) + JPEG quality 75 + a 50 % chance of an overlay |

The **core** families are F1–F7 and F9. The crop-70 % sub-level and F8 panels are stress tests. They are reported but are not part of the gate.

## Detector (pipeline fixed here; only the listed parameters are tuned, on dev)
1. **Stage 1, retrieval.** The embedding of a corpus image is compared with all DB embeddings (8 orientations each) by cosine similarity. The image becomes a candidate if the maximum cosine is ≥ τ1; the top 5 DB images (with their orientations) are kept.
   - **Embedder:** the winner of the pre-specified bake-off (see "Embedder choice" below).
   - **Panel variant:** V-whole (embed the whole image) vs V-split (also embed the sub-regions found by splitting at gutters: rows or columns that are near-constant for ≥ 4 px). V-split is adopted only if, on dev, F8 recall under V-whole is < 0.80, V-split raises it by ≥ 0.10, and V-split costs ≤ 2× the embeddings per background image.
2. **Stage 2, pixel verification** of each (corpus image, DB image) candidate pair. A pair is **verified** if (a) or (b) holds:
   - (a) the global rule from EXP-009/012: Pearson correlation ≥ 0.96 between 64 × 64 versions, maximised over the 8 dihedral transforms;
   - (b) a local rule for crops, panels and overlays: SIFT keypoints (with the DB image as stored and flipped left–right; SIFT is rotation-invariant), Lowe ratio 0.75, RANSAC similarity transform (`cv2.estimateAffinePartial2D`, reprojection threshold 3 px at 256 scale). The pair passes if the inliers are ≥ m, the NCC over the warped overlap is ≥ ν, and the overlap covers ≥ 40 % of the DB image.
3. **Parameters tuned on dev:**
   - τ1: the largest value that gives stage-1 recall ≥ 0.98 on the pooled dev core positives, provided the stage-1 candidate rate on the dev background is ≤ 1 %. If the two conflict, the 1 % budget wins and the recall reached is reported.
   - (m, ν), from the grid m ∈ {8, 12, 16, 20, 25} × ν ∈ {0.80, 0.85, 0.90, 0.95}: the pair with the highest dev core recall, subject to **zero** verified matches among the dev HN images and ≤ 1 verified background flag per 10,000 that is not confirmed as a real copy. Ties go to the stricter pair.

## Embedder choice (expert review requested by Kareem, A0, 2026-12-06)
- **Bake-off of 3 models on the dev half. Only the winner scans PMC-OA.**
  - **SSCD `sscd_disc_mixup`** (Pizzi et al., CVPR 2022; ResNet-50, 512-d; official Meta weights; repository licence MIT). This is the prior favourite. It was trained for copy detection: on DISC2021 it scores 61.5 µAP vs DINO ViT-B/16 32.2, and at 224² it still scores 84.9 mAP on Copydays [V, arXiv 2202.10261, Tables 2, 3 and 9, opened by the review agent]. DINOv2 used SSCD-style copy detection to deduplicate its own training data [V, arXiv 2304.07193].
  - **DINOv2 ViT-S/14** (384-d): a strong generic retrieval model, but no copy-detection benchmark has been published for it [V, absent from the paper].
  - **ResNet-50 ImageNet** (2048-d): the model Uddin & Ferdouse 2026 used. It is included so our results compare with prior work; it also serves as baseline B5.
- SigLIP is not used: it is the embedder behind the Xu et al. trap, whose flags were the same view in different patients [V, arXiv 2606.10066]. BiomedCLIP and PMC-CLIP are excluded because they were trained on PMC figures, i.e. the corpus under audit [I].
- **Selection rule.** For each model, set τ1 so that exactly 1 % of the dev background becomes a candidate. The winner has the highest stage-1 recall on the pooled dev core positives at that budget. The secondary measure is AUROC of positives against HN images (max cosine). If recall is within 1 point, the faster model wins. Test results are reported once, for all three models.
- **Input handling (the same for all models):**
  - convert every image to grayscale, then copy it into 3 channels and use ImageNet mean/std (so coloured arrows do not dominate);
  - input size: SSCD at 288 px short side (its README's recommendation); DINOv2 and ResNet-50 at 224 px;
  - learn centring + PCA whitening per model on a **separate** random sample of 10,000 PMC-OA images (disjoint from the background, never fitted on the queries), then L2-normalise.
- **Renderings.** The DB uses the native-resolution images: Figshare `.mat` with min–max scaling to uint8, BDNeuro as its native JPEG. Positives are generated from a *different* rendering: Figshare with a 1–99 % percentile window; BDNeuro with gamma 0.9, then the family transform. The detector therefore never sees its own rendering at test time; papers render the data with their own windowing.
- **Candidate rule (refines Stage 1 above):** a candidate is the union of (i) corpus images whose maximum cosine is ≥ τ1 and (ii) each DB image's top 10 corpus neighbours (pooled over its 8 orientations). Rule (ii) keeps the budget per query under control when a benchmark slice appears in many papers.
- **Panel variant (refines V-split):** gutter splitting plus a 2 × 2 grid of tiles, applied only to corpus images with a longer side ≥ 400 px or an aspect ratio ≥ 1.5. The adoption rule above is unchanged. The extra tile embeddings are counted in the disk and time budget.
- Licences: SSCD weights are served from `dl.fbaipublicfiles.com` under the repository's MIT licence (the README gives no separate licence for the weights) [V]; the DINOv2 licence (Apache-2.0) is to be confirmed in A1 [U].

## Baselines (run on the same test corpus and DB)
- B1: pHash Hamming ≤ 6, identity only (Asare 2026, stage 1).
- B2: B1 + NCC ≥ 0.95 on 56 × 56 thumbnails (Asare's two-stage screen; EXP-015 S2).
- B3: B2 made flip-aware (EXP-015 S3).
- B4: the global 64 × 64 dihedral correlation ≥ 0.96 alone, exhaustive over the DB (EXP-012 rule).
- B5: embedding-only: ResNet-50 ImageNet, 8 orientations, cosine ≥ 0.95, no pixel verification (Uddin & Ferdouse 2026).

## Outcomes (all on the test half)
- **Primary:**
  1. end-to-end recall for each family and pooled over the core families (k/n, 95 % Wilson interval);
  2. the HN false-match rate: share of the 2 × ~260 HN corpus images (raw and F9) verified against any DB image, with a Wilson interval;
  3. background flags per 10,000 images. Each flag is rendered side by side with its DB match and labelled by Kareem as "real copy", "not a copy" or "unsure". Only "not a copy" counts as false; "unsure" is reported as an upper bound.
- **Secondary:**
  - recall by crop level and by rescale size;
  - stage-1 recall alone;
  - identity accuracy: for verified positives, whether the best DB match is the source slice itself, another slice of the same patient, or another patient;
  - the same-patient near-slice rate (reported, not counted as false);
  - baselines B1–B5 vs the detector: recall per family, with a McNemar test on the paired positives;
  - runtime per 1,000 images for stage 1 and stage 2, and the projected time for the full 1.85 M PMC-OA scan.

## Decision rule (gate to A2 / EXP-017)
The detector goes to the PMC-OA scan only if **all** of these hold on test:
1. pooled core recall ≥ 0.95, with a lower Wilson bound ≥ 0.90;
2. the upper Wilson bound of the HN false-match rate ≤ 1 %;
3. ≤ 2 "not a copy" background verifications per 10,000 (so a full scan gives at most about 370 false pairs, which A3's manual review can absorb);
4. a projected full-scan stage-1 time ≤ 6 h on the RTX 3050.

If a condition fails, there is **one** repair round, tuned on dev only: lower τ1, V-split, or the next (m, ν) pair. It is then re-tested once on test, and both results are reported. If it still fails: STOP and discuss with Kareem; do not scan.

## Compute and run
- Stream 20,000 background images (~240 MB); embed about 30k DB orientations + 20k background + 7.2k positives + ~1k HN per model: minutes on the GPU. Stage 2 runs on the CPU, on candidates only. **Total ≈ 1 h [I]**, inside the plan's A1 budget.
- Code (written in A1): `src/mediscan/dedup/` (dihedral transforms, injection, embedding, k-NN, verification), `scripts/run_exp016.py`, tests (`pytest`, data/gpu markers).
- Outputs: `EXP-016-detector-validation/results.json`, the frozen thresholds (`thresholds.json`), the flag-review sheet, and figures (recall per family; example verified and rejected pairs).

## Limits (stated in advance)
- Synthetic copies imitate typical figure edits; real papers may use edits outside these families (for example colour maps or 3D renderings).
- The queries are our processed 256 px images (percentile clip). Papers render from the original data with their own windowing; F6 and F9 only approximate this.
- BDNeuro clean images have no patient IDs, so they cannot serve as hard negatives.
- The HN trap uses Figshare patients only (one protocol). Lookalikes from other sources inside the background are covered only through the background flag review.

## Amendments
*(approved as written, 2026-12-06)*

### Amendment 1 (2026-12-06, session A1): implementation notes, written before any data was sampled or embedded
These choices were not fixed by the pre-spec. They are fixed here, before any result exists. None of them changes a threshold, a gate condition or an outcome definition. Code: `src/mediscan/dedup/`, `scripts/run_exp016.py`, `configs/exp016_detector.yaml`.
1. **Stage-1 hit.** A positive counts as retrieved in stage 1 only if its exact source DB image is among its rule-(i) top-5 DB images and its max cosine is ≥ τ1. The bake-off and the τ1 tuning use rule (i) only: τ1 = max(τ_recall, τ_budget), where τ_recall is the largest value with recall ≥ 0.98 and τ_budget lets exactly 1 % of the dev background through. Rule (ii) is then added unchanged.
2. **Scale check of rule (ii).** In a 14k validation corpus, "top 10 corpus neighbours per DB image" is more generous than in the 1.85 M scan. Test recall is therefore also reported with rule (i) alone. If the gate passes only because of rule (ii), this is flagged to Kareem.
3. **Input size.** The shorter side is resized to the model size (288 or 224). The longer side is rounded to a multiple of the stride (32 for the CNNs, 14 for DINOv2), keeping the aspect ratio, capped at 3× the shorter side. No cropping. fp16 autocast.
4. **Whitening.** All dimensions are kept; eigenvalues are floored at 1 % of their mean, so noise directions are not amplified. The same rule is used for all models.
5. **Renderings not named in the pre-spec.**
   - Hard negatives "as stored" = the DB rendering (min–max), resized to 256 px, JPEG quality 95. HN F9 copies start from the 1–99 % rendering, like the positives.
   - F8 fillers are taken from the whitening sample (so background flags are not inflated by filler reuse). Cells are square, gutters 8 px, JPEG quality 90.
   - The F9 crop keeps the same fraction of both sides.
6. **Splits.** Patient halves: within each majority class, the patients are shuffled (seed 16) and assigned to dev and test alternately. HN patients: 20 drawn at random per half. Undecodable background JPEGs are dropped and counted.
7. **Dev selection of (m, ν).** Every dev background verification counts as "not a copy" (conservative; Kareem labels only the test flags). Ties go to the larger m, then the larger ν.
8. **Stage 2 details.**
   - Rule (a) under V-split is also applied to each region; rule (b) always uses the whole image (longer side capped at 1,024 px).
   - SIFT: the better of the stored and the flipped DB image, by inlier count. RANSAC uses 2,000 iterations and confidence 0.995. The overlap mask is eroded by 5 × 5 px before the NCC.
   - The best DB match of a verified image is the verified pair with the highest score (correlation for rule a, NCC for rule b).
9. **Models.** ResNet-50 = torchvision `IMAGENET1K_V1`. DINOv2 = timm `vit_small_patch14_dinov2.lvd142m`, CLS token. B5 uses raw (un-whitened) ResNet-50 features, as in Uddin & Ferdouse.
10. **Speed tie-break and projection.** Throughput is measured on 3,000 raw PMC-OA JPEGs from the whitening sample, including decoding. The download (about 36 min at the measured 10.4 MB/s) runs in parallel and is not added.
11. **End-to-end recall** = at least one verified pair, as in the pre-spec. The identity breakdown (source / same patient / other) is reported next to it.

## Results (run 2026-12-06, session A1; code `10e5aed` + fetch fix `d5e8afc`; thresholds frozen 12:21:32 before the test half was scored)
Files: [results.json](EXP-016-detector-validation/results.json), [thresholds.json](EXP-016-detector-validation/thresholds.json), [background_flags.csv](EXP-016-detector-validation/background_flags.csv). Renders (local): `outputs/exp016/flags/`. Corpus per half: 10,000 PMC-OA background (all decodable), 3,600 positives, HN 532 (dev) / 552 (test) from 20 patients each. DB: 3,277 images (2,544 Figshare + 733 BDNeuro).

**Bake-off (dev, rule (i), 1 % budget):**

| Model | Stage-1 core recall | AUROC core vs HN | Throughput (raw PMC-OA, img/s) |
|---|---|---|---|
| SSCD | 1.000 (3,067/3,067) | **0.998** | 128 |
| DINOv2 ViT-S/14 | 0.994 | 0.898 | **203** |
| ResNet-50 | 0.995 | 0.875 | 181 |

- All three are within 1 recall point, so the pre-specified tie-break (the faster model) chose **DINOv2**.
- On test (reported once): SSCD 1.000 / AUROC 0.996; DINOv2 0.991 / 0.898; ResNet-50 0.994 / 0.873.

**Tuning (dev).**
- τ1 = 0.566 (bound by the recall target; rule-(i) background candidate rate 0.18 %).
- No (m, ν) grid point met the constraints: even the strictest point left 30 HN images verified. The fallback took the highest-recall point, m = 8, ν = 0.80.
- V-split was **not adopted**: it raised dev F8 recall from 0.07 to 0.998, but cost 2.32 embeddings per background image, above the 2.0 limit.

**Test (frozen detector).**
- **Core recall 0.967 (2,965/3,067), Wilson [0.960, 0.973].** By family:

| F1 | F2 | F3 (0.9/0.8/0.7) | F4 (192/128) | F5 | F6 | F7 | F9 | F8 (stress) |
|---|---|---|---|---|---|---|---|---|
| 1.000 | 1.000 | 0.84 (0.97/0.88/0.66) | 0.91 (1.00/0.82) | 0.988 | 1.000 | 0.993 | 0.908 | 0.080 |

- Stage-1 core recall: 0.976 with rule (i) and 0.976 with the union. Recall with rule (i) alone is 0.966, so rule (ii) does not drive the result (amendment 1, item 2).
- **HN false-match rate: 49/552 = 8.9 %, Wilson [6.8 %, 11.5 %].**
- Background verifications: 0/10,000 on test (dev: 2/10,000, labels pending).
- Identity of verified positives: 97.9 % matched to the source itself, 2.1 % to another DB image.
- Runtime: stage 1 4.9 s per 1,000 images, so a full scan projects to **2.5 h**; stage 2 10.3 s per 1,000 pairs.

**Baselines (test, core pooled recall; HN false matches; McNemar vs the detector, p < 1e-100 for all):**

| Baseline | Recall | F2 | F3 | HN false matches | Background flags |
|---|---|---|---|---|---|
| B1 pHash | 0.614 | 0.03 | 0.02 | 40 | 5 |
| B2 pHash + NCC | 0.598 | 0.01 | 0.00 | 0 | 0 |
| B3 B2 flip-aware | 0.728 | 1.00 | 0.00 | 0 | 0 |
| B4 64² dihedral corr | 0.774 | 1.00 | 0.00 | 0 | 0 |
| B5 ResNet-50 cos ≥ 0.95 | 0.504 | 0.94 | 0.21 | 71 | 0 |

**Gate:**

| Condition | Result |
|---|---|
| 1 Core recall ≥ 0.95, lower bound ≥ 0.90 | PASS |
| 2 HN false-match upper bound ≤ 1 % | **FAIL** (11.5 %) |
| 3 ≤ 2 false background flags per 10k | PASS provisionally (0 flags on test) |
| 4 Scan ≤ 6 h | PASS (2.5 h) |

### Diagnosis of the condition-2 failure (after the run; labels are Claude's by eye [I], not yet Kareem's)
The HN trap assumes that the DB holds no copy of an HN patient's slices. That assumption is broken in two ways.

The verified test HN images split into three groups:

| Group | Images | What they are |
|---|---|---|
| (a) | 21 | Matched a **"clean" BDNeuro DB image** with NCC ≥ 0.97 and 40–230 inliers. By eye (dev examples), these are the same slice, rotated by a small arbitrary angle and/or stretched, so the EXP-012 64² dihedral rule could not catch them. |
| (b) | 22 | Matched a Figshare image whose PID has the **same `MR…` base and a different final letter** (e.g. `MR049019G` ↔ `MR049019C`). By eye, these are near-identical slices, probably one patient under two IDs. |
| (c) | **6** | Other Figshare patients: weak matches (8–21 inliers, NCC 0.80–0.85). These are the real false matches. |

Exploratory follow-ups (not pre-specified):
- SIFT-verifying each of the 733 "clean" BDNeuro images against its 10 nearest Figshare images (SSCD) finds **263 of 733 with ≥ 50 inliers and NCC ≥ 0.97** [I, not checked by eye beyond 4 examples].
- If confirmed, EXP-012's "733 truly new images" set (crop32 0.845) is itself partly Figshare.
- Figshare has 9 `MR…` bases with several suffixes, some spread over different cvind folds (e.g. `MR024780B/D/E/G` in folds 0, 0, 3, 0) [V]. Whether a base is one patient is [U].
- The 2 dev background flags look like real PMC-OA copies by eye [I]: `dev_000` is a figure captioned "Predictions: {glioma_tumor: 50}" showing Figshare patient 100820's slice; `dev_001` is a coronal pituitary slice matching a BDNeuro image.

**Status: gate FAILED as pre-specified. STOP. The one allowed repair round has NOT been started**, because the main cause is a ground-truth flaw, not a detector weakness, and fixing it changes the protocol (Kareem decides).

### Amendment 2 (2026-12-06, after the test run, before any repair work): ground-truth audits and the one repair round
**Decided by Kareem** (answers to the A1 STOP): option A, with a human review of the ground truth (C); check BDNeuro before the repair; check all Figshare IDs precisely; "do the better" for panels. Reason: the diagnosis above shows that the HN trap counted real copies as false matches.

1. **Audit G1: the "clean" BDNeuro images vs all 3,064 Figshare slices.**
   - Each BDNeuro image is compared with its 10 nearest Figshare slices (SSCD, whitened, 8 orientations).
   - Each pair is SIFT-verified twice: with the similarity model of the detector, and with a full affine model, so stretched copies are caught.
   - Classes: *strong* (≥ 50 inliers, NCC ≥ 0.97, overlap ≥ 0.4), *none* (< 8 inliers or NCC < 0.80), *borderline* (the rest).
   - Kareem reviews every borderline pair, 20 random strong pairs and 20 random none pairs (nearest neighbour).
   - **A BDNeuro image is a "Figshare copy"** if it is strong (and the strong sample review finds no error) or if it is labelled a copy in the review. Figshare copies are removed from the DB. BDNeuro positives whose source was removed are dropped, and the number dropped is reported.
2. **Audit G2: Figshare patient IDs.**
   - Each Figshare slice is compared with its 10 nearest slices of other PIDs (same method).
   - Every PID pair with at least one pair at ≥ 12 inliers and NCC ≥ 0.85, plus every `MR…` base group, is rendered (best 3 slice pairs) for Kareem.
   - Kareem labels each PID pair "same subject / different / unsure".
   - **"Same subject" PIDs are merged into one subject group.** The group is used for the HN outcome and for identity (a match within a group counts as same patient). "Unsure" is reported as a bound.
3. **Corrected HN outcome.** A verified HN image is a false match only if its best verified DB match is a Figshare slice of another subject group or a BDNeuro image not removed by G1. It is reported for the original frozen detector and for the repaired one.
4. **The one repair round (dev only), unchanged in kind from the pre-spec:**
   - re-select (m, ν) with the same rule under the corrected ground truth;
   - V-split is replaced by a cheaper **gutter-only** V-split (no 2 × 2 grid), under the same adoption rule;
   - the embedder (DINOv2) and the τ1 rule are unchanged;
   - then **one** re-test on the test half.
   - Both the original and the repaired results are reported. If the gate still fails: STOP, no scan.
5. Background flags `dev_000` and `dev_001` are labelled by Claude at Kareem's request (dev only; not part of the gate). The paper's labels come from the blinded adjudication in EXP-017/A3.

### Audit results (2026-12-06, automatic; Kareem's review pending)
Files: [audit_summary.json](EXP-016-detector-validation/audit_summary.json), [audit_g1_bdneuro.csv](EXP-016-detector-validation/audit_g1_bdneuro.csv), [audit_g2_pairs.csv](EXP-016-detector-validation/audit_g2_pairs.csv), [audit_review_sheet.csv](EXP-016-detector-validation/audit_review_sheet.csv). Review page (local): `outputs/exp016/audit/review.html`.
- **G1:** of the 733 "clean" BDNeuro images, **330 are strong** Figshare matches, 30 borderline and 373 none.
- **G2:** 287 Figshare slice pairs across different PIDs pass the review rule (≥ 12 inliers, NCC ≥ 0.85). This gives 26 PID pairs to review: 18 from `MR…` base groups and 8 others, including 4 numeric-ID pairs such as 103257 ↔ 103837, with 22 passing slice pairs.
- Review: 96 items (G1: all 30 borderline + 20 random strong + 20 random none; G2: all 26 pairs), shuffled, with no scores shown.

### Kareem's review and the repair round (2026-12-06; labels committed before the repair run)
Files: [audit_review_labels.csv](EXP-016-detector-validation/audit_review_labels.csv) (96/96 labelled), [results_repair.json](EXP-016-detector-validation/results_repair.json), [thresholds_repair.json](EXP-016-detector-validation/thresholds_repair.json).

**Review vs the automatic classes.**
- G1: strong 20/20 copies, none 20/20 different, borderline 29/30 copies. With no error in the strong sample, the rule removes **359 of the 733 "clean" BDNeuro images (49 %) as Figshare copies**.
- G2: 9 PID pairs are "same subject", 1 unsure, 16 different. Kareem labelled `MR049019C/G` and 103257/103837 as different subjects, against Claude's eye guess.
- **5 subject groups span different cvind folds** [V folds; same subject by Kareem's labels]: 111710/97793, MR026175C/E, MR029209E+G/I, MR040240B/D and MR050687/C. Cheng's patient-wise folds therefore leak for about 170 slices.

**The original frozen detector under the corrected ground truth (test):**
- HN false matches 6/552 = 1.1 %, Wilson [0.5 %, 2.35 %] → condition 2 **still fails**;
- core recall 0.961 (2,582/2,688; 450 positives per half dropped because their source was removed).

**The repair round (dev only).**
- The τ1 rule is unchanged: τ1 = 0.561.
- (m, ν) re-selected: **m = 20, ν = 0.85**. 12 grid points met the constraints (zero corrected dev HN false matches, zero unconfirmed background flags).
- **Gutter-only V-split adopted**: dev F8 recall 0.07 → 0.87 at 1.18 embeddings per background image (≤ 2.0).

**The one re-test (test half):**
- Core recall **0.961 (2,582/2,688), Wilson [0.953, 0.967]**. Equal to the original by coincidence (+2 F3, +2 F4, −1 F9); checked by recomputation.
- HN false matches **0/552, Wilson [0, 0.69 %]**. 10 HN matches are same-subject slices (Kareem's labels), which are not false.
- Background flags: 0/10,000.
- Projected scan time: 2.53 h × 1.18 ≈ **3.0 h**.
- Per family: F1, F2, F6 1.000; F5 0.989; F7 0.994; **F8 panels 0.991** (was 0.08); F3 0.84 (0.97 / 0.85 / 0.69 at 90 / 80 / 70 %); F4 0.89 (192 px 1.00, 128 px 0.79); F9 0.883.
- Weakest: BDNeuro-sourced F3 (0.60) and F9 (0.62).
- **Gate: all four conditions PASS after the one pre-specified repair round.**

**How to report it (honesty):**
- the first test run failed (results.json);
- the ground truth was corrected afterwards (amendment 2, by human review), and the one repair round was tuned on dev only;
- both runs are reported.
- Limitation: G1 used the same SIFT verifier to propose copies. Every borderline case and a random sample of strong and none cases were checked by a human, with no disagreement in the samples.
- The family table in the first `results_repair.json` counted dropped positives as misses. It was fixed and the script re-run; the deterministic re-run gave identical thresholds and outcomes. Only the reporting changed.

**Consequences outside EXP-016 (to discuss; not done here):**
- (1) EXP-012's "733 truly new" BDNeuro images are 49 % Figshare copies, so the external results (crop32 0.845 etc.) must be recomputed on the 374 remaining images.
- (2) The cvind fold leakage (about 170 slices) needs a sensitivity check of the EXP-002/003 numbers from the stored predictions.
