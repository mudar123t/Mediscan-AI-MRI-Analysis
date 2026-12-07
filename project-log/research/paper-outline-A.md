# Paper outline (Track A): brain-tumour benchmark images in foundation-model training data

**Status:** DRAFT for the supervisor (session A6, 2026-12-07). Nothing here is submitted. Every number comes from the experiment logs named in brackets; open points are marked UNKNOWN or "to decide".
**For:** Cumali Türkmenoğlu (supervisor), Mudar Shawakh, İbrahim Gökdemir.
**Asks of the supervisor:** (1) Is the claim worth a paper, and at which venue? (2) Which of the optional additions (section 7) are needed before submission? (3) Authorship and affiliation.

## 1. Working title
"Are brain-tumour MRI benchmarks inside medical foundation-model training data? A validated copy detector, a PMC-OA scan and a controlled exposure test"

## 2. Claim in one paragraph
Public 2D brain-tumour MRI benchmarks are heavily copied between datasets, and medical foundation models are trained on literature figures and on these datasets. We built a copy detector for edited figures (flips, rotations, crops, rescaling, compression, overlays, multi-panel figures) and validated it with a pre-specified pass/fail gate. Scanning all 1.85 M figures of PMC-OA, we find that exposure through the literature is **rare** (0.65 % of Figshare slices, 18/233 patients; one caption in 44 credits a dataset). Using MedSAM, which documents Figshare as development data, against its unexposed parent SAM, three pre-specified difference-in-differences find **no measurable exposure effect** (bounded at about 3–4 Dice points). Copying *between* public datasets is a much larger problem than exposure through the literature (84 % of an "external" dataset are Figshare copies; 9–12 points of external balanced accuracy inflation).

## 3. Contributions (each with its evidence)
1. **Tool:** a two-stage, flip/rotation-aware, crop-tolerant, panel-aware copy detector with a pre-specified validation (synthetic copies in 10,000 PMC-OA figures, held-out hard-negative patients). Repaired detector: core recall 0.961 [0.953, 0.967], panels 0.991, hard-negative false matches 0/552 (CI 0–0.69 %), 0/10,000 background flags; the first test run failed and is reported. Baselines (pHash, Asare's pHash + NCC, flip-aware variant, 64² dihedral correlation, Uddin's ResNet-50 cosine) reach 0.50–0.77 core recall. [EXP-016]
2. **Measurement (RQ1):** PMC-OA scan (1,848,719 figures, 238,548 articles, 3.24 h on a 4 GB laptop GPU). 44 confirmed copies in 20 articles (2012–2022), PPV of stage 2 0.957. Figshare 20 slices (0.65 % [0.42, 1.01]) from 18 patients (7.7 % [4.9, 11.9]); 4 slices are from the dataset creators' own 2012 paper → 16 slices / 14 patients in 7 later articles; Nickparvar 18; BRISC 0. Lower bound: ≈ 286 [131, 613] missed copies estimated from the rejected sample. Direction of copying: Kaggle composites contain figures from 2014–2017 case reports (paper → dataset). Query-set audit reproduces Uddin & Ferdouse (Figshare in Nickparvar 98.6 %, in BRISC 93.2 %). [EXP-017]
3. **Effect test (RQ2):** MedSAM vs SAM ViT-B; E1 image exposure +0.001 [−0.039, +0.041], E2 annotation exposure +0.015 [−0.003, +0.031], P flip probe +0.001 [−0.038, +0.036]; Holm 1.00 / 0.28 / 1.00; MDE 0.058 / 0.024 / 0.052. Secondary: E2 by class glioma −0.028, meningioma +0.012, pituitary +0.075 (unadjusted). [EXP-018]
4. **Consequence for evaluation (supporting):** the same detector found 359 more Figshare copies in the 733 "clean" BDNeuro images; external balanced accuracy of the crop classifier 0.931 → 0.845 → 0.756 as copies were removed. [EXP-012, EXP-015, EXP-022]

## 4. Positioning (check every claim against these first)
| Work | What it does | Our difference |
|---|---|---|
| Xu, Wu & Ryu 2026, arXiv 2606.10066 (`xu2026contamination`) | VQA benchmarks vs PMC-OA, SigLIP near-neighbours, adjudication by eye; effect on answers below cross-model noise | Brain-tumour seg/cls benchmarks; flip/crop/panel-aware with pixel verification; validated recall and hard negatives; effect test on a segmentation FM with a parent-model control |
| Uddin & Ferdouse 2026, JIIM (`uddin2026leakage`) | Flip-aware audit of 7 brain-tumour datasets (ResNet-50 embeddings) | Dataset-vs-dataset only; we scan an FM corpus, validate the screen (their screen: core recall 0.504, 71 hard-negative matches on our suite) |
| Asare 2026, arXiv 2611.11793 (`asare2026benchmarking`) | pHash + NCC dedup, re-benchmark | Hash screen misses all mirrored copies (EXP-015) |
| Vangala et al. 2026 (`vangala2026scores`) | Contamination audit of Kaggle merges | Not about FM corpora |
| Jiménez-Sánchez et al. 2024, NeurIPS D&B ("Copycats", arXiv 2402.06353) | Governance and duplicates of datasets on Kaggle/HF | Not about FM corpora; not in references.bib yet (add if cited) |
| Kirchhoff et al. 2026 (arXiv 2611.10144) | Duplicates across 3D datasets | **[UNVERIFIED]**, snippet only: open the paper before citing |
| MedSAM (Ma et al. 2024, `ma2024segment`) | Documents Figshare as internal data (Suppl. Table 2) | Basis of the effect test |

Novelty statement to use (from our searches, Nov–Dec 2026): no earlier scan of an FM pretraining corpus for 2D brain-tumour benchmark images with an edit-aware, validated detector, and no controlled test of documented exposure on a medical segmentation FM. Re-run the novelty search right before submission.

## 5. Paper structure (target ~8 pages + supplement)
1. **Introduction:** benchmark copying in brain-tumour MRI; FMs trained on figures and datasets; RQ1/RQ2/RQ3.
2. **Related work:** table of section 4.
3. **Data:** Figshare, Nickparvar, BRISC, BDNeuro (licences, versions, DOIs from EXP-017 query-set table); PMC-OA revision `1d2296e9…`.
4. **Copy detector and validation:** pipeline; bake-off (SSCD / DINOv2 / ResNet-50, tie-break); injected-copy suite; gate; first failure, ground-truth correction, repair round. *Fig. 1* pipeline sketch (to draw); *Table 1* recall per family vs baselines (EXP-016 results.json, results_repair.json).
5. **PMC-OA scan:** compute, candidates, review protocol (blinded, decoys, rejected sample), intra-rater κ 0.959. *Table 2* exposure per source (counts_reviewed.json); *Fig. 2* example pairs (render only from articles whose licence allows reuse; to check) and year histogram (early_articles.json, matches_reviewed.csv).
6. **Exposure effect:** design (E1, E2, P; SAM control; cluster bootstrap; Holm); *Fig. 3* forest plot (fig_exp018_forest.png); *Table 3* (results.json).
7. **Consequences for evaluation:** BDNeuro three-stage audit and the 0.931 → 0.845 → 0.756 drop (EXP-022); recommendation: edit-aware screening before any "external" test.
8. **Limitations:** one rater (same-evening re-label); lower-bound counts (stretched copies); PMC-OA covers papers to ~2022 [I]; MedSAM weaker than SAM in our pipeline (0.797 vs 0.945); unknown 80/10/10 case split (dilution ≤ 20 %); U clusters are a proxy for subjects; one FM corpus only.
9. **Release:** see `release-plan-A.md` (code, thresholds, ID lists; no images).

## 6. Venue (to decide with the supervisor)
| Option | Fit | Effort | Note |
|---|---|---|---|
| NeurIPS Datasets & Benchmarks track | Best fit for a validated tool + audit + released ID lists | Highest; reviewers will ask for more corpora (A7) and a second rater | Deadline 2027: UNKNOWN, check the call |
| MICCAI workshop (data-centric / FM topics) | Good fit for the current scope | Low–medium; short format | Which workshops run in 2027 and their deadlines: UNKNOWN |
| MIDL (short paper) | Good fit for the negative effect result + tool | Low | Deadline: UNKNOWN |
Recommendation [I]: a workshop or MIDL short paper with the current results, and an extended version (more corpora, second rater) for a D&B track if the supervisor wants a larger paper.

## 7. Before submission (optional additions; none is needed for the thesis)
- **Second rater** (İbrahim or another person) on the 529-item sheet; report inter-rater κ (planned, not done).
- **A7 (optional):** scan ROCOv2 / MedICaT with the same frozen pipeline (one session each).
- Recover stretched copies (the exploratory affine variant failed its gate; a non-similarity model would need a new pre-spec).
- Check licences of the articles before showing any figure crop in the paper.
- Re-run the novelty search; open Kirchhoff et al. 2026 if it will be cited.

## 8. Open questions for the supervisor
1. Venue and timeline.
2. Is the negative effect result (bounded null) enough as the main result, or should the paper lead with the tool?
3. Authorship order and affiliation; whether the thesis may be cited as a preprint source.
