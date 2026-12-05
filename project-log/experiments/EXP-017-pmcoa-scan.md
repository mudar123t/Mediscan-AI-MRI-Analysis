# EXP-017: How many brain-tumour benchmark images are inside PMC-OA? (prevalence scan, RQ1)

**Status:** PRE-SPECIFICATION, **APPROVED by Kareem 2026-12-06**, with amendments 1–3 below, which were made before any data were seen. Frozen by the commit that records this line. Drafted in session A0 ([plan-A-B.md](../plan-A-B.md)); pre-spec commit `a880a53`. It runs only if [EXP-016](EXP-016-detector-validation.md) passes its gate. Later changes go in "Amendments", dated, before the results are seen.
**Sessions:** A2 (scan, stage 1) and A3 (verification, adjudication, analysis). **Branch:** `research/a-fm-exposure`. **Seed:** 17.

## Question
Which share of the images (and, for Figshare, of the patients) of four public 2D brain-tumour benchmarks appears in PMC-OA, exactly or transformed? PMC-OA is the figure corpus used to pretrain PMC-CLIP and a documented proxy for the PubMed Central figure corpora behind other medical FMs. Which papers republished the images?

## Corpus
- Hugging Face `axiong/pmc_oa`, pinned to revision `1d2296e9c022a24e82a47e524d53f0915b98c926` [V, HF API 2026-12-06]:
  - `images.zip`: 22,746,087,463 bytes [V], 1,848,719 JPEG entries [V, cheap-checks probe];
  - `pmc_oa.jsonl`: fields `image`, `caption`, `alignment_type`, `alignment_score` [V, first lines read]. Image names have the form `PMC<id>_Fig<n>_<k>.jpg`, which gives the article and figure.
- **Storage (Kareem, A0):** C: had 26.5 GB free at A0 (27 GB measured), and Kareem will free more before A2.
  - If ≥ 35 GB is free when A2 starts, download `images.zip` once (resumable; check its size and the LFS SHA-256 from the HF API).
  - Otherwise stream it with HTTP range requests (measured at 10.4 MB/s, about 36 min in total).
  - In both cases, keep the corpus embeddings locally in fp16 (`outputs/exp017/`, git-ignored; about 1.9 GB for SSCD 512-d, plus tiles if V-split is adopted) so that later query sets (A7) need no new pass.
  - The zip may be deleted after A3; it can be downloaded again.

## Query sets (Kareem, A0: Figshare + BDNeuro + BRISC + Nickparvar)
| Set | Source | Images | Status |
|---|---|---|---|
| Figshare (Cheng) | local `.mat`, DOI 10.6084/m9.figshare.1512427, CC BY 4.0 | 3,064 (233 patients) | ready |
| BDNeuro-MRI v7 | local zip, DOI 10.17632/zwr4ntf94j.7 | 5,154 tumour images | ready |
| BRISC 2025 v3 | Mendeley Data DOI 10.17632/c7dj4pwhcv.3, CC BY 4.0 [V]; paper Fateh et al. 2026, Sci Data, DOI 10.1038/s41597-026-06753-y | 6,000 classification images (5,000 train / 1,000 test; glioma 1,401, meningioma 1,635, pituitary 1,757, no tumour 1,207) [V, zip listing] | downloaded 2026-12-06 to `dataset/external/brisc2025_v3/brisc2025.zip`; SHA-256 `ce4f4699…f7a6f216` matches Mendeley [V] |
| Nickparvar "Brain Tumor MRI Dataset" | Kaggle (needs Kareem's login) | 7,023 (4 classes) [secondary sources, U] | Kareem downloads; licence reported as CC0 by secondary sources [U] |

- All images are included, also "no tumour", because a copy of any benchmark image counts as exposure. They are rendered as native-resolution grayscale and embedded in 8 orientations.
- **Attribution to the original source.** Before the scan, the EXP-016 detector is run on each of BDNeuro, BRISC and Nickparvar against Figshare (and on BRISC against Nickparvar). Each query image gets a `canonical_source`: Figshare if it is a copy of a Figshare slice, otherwise the earliest set that contains it (order Figshare, Nickparvar, BRISC, BDNeuro). A PMC hit is counted once per canonical image, so Figshare copies inside the composites are not counted twice. This query-vs-query mapping is reported as a by-product and compared with Uddin & Ferdouse 2026, who found Figshare 99.1 % in Nickparvar, 93.8 % in BRISC and 79.0 % in BDNeuro [V].

## Pipeline (frozen from EXP-016: code commit, embedder, whitening, τ1, K, (m, ν), panel variant)
- **A2, stage 1:**
  - chunks of 10,000 zip entries; each chunk writes its embeddings and a candidate file, plus a done-marker;
  - an auto-retry wrapper with `pipefail` (GPU-reliability rule); plugged in, sleep disabled;
  - a corpus image is recorded if its maximum cosine is ≥ τ_rec = τ1 − 0.05 (for a sensitivity analysis), with its top 5 DB matches and orientations; per-query top-10 lists are kept as running heaps.
  - Output: `outputs/exp017/candidates.parquet`.
  - **STOP** after A2 (plan).
- **A3, stage 2:** automatic pixel verification of all candidates at ≥ τ1 or in a top-10 list. The score columns are hidden from the adjudication sheets.
- **A3, human adjudication (two raters: Kareem and İbrahim, independently):**
  - pairs shown: all stage-2-verified pairs, plus a random sample of 10 % (at most 300) of the candidates that failed stage 2 (to estimate stage-2 misses), plus 10 % decoys (DB–corpus pairs with a known HN-type non-match). The rows are shuffled; raters see neither scores, nor which pairs are decoys, nor the pair's origin;
  - labels: *same image (possibly edited)* / *same patient, different slice* / *different* / *unsure*;
  - disagreements are settled by discussion; Cohen's κ is reported before discussion;
  - **confirmed copy** = *same image* after discussion;
  - if there are more than 1,000 verified pairs, the raters label a random sample of 300 plus all pairs within 10 % of a stage-2 threshold, and prevalence uses the PPV estimated from the sample (with a CI).
- **Tracing (A3):** PMC ID → publication year and journal via the Europe PMC REST API (metadata only); keyword scan of captions for "figshare", "Cheng", "Kaggle", "BraTS", "Br35H", "SARTAJ" and "BRISC" (was the source credited?).

## Outcomes
- **Primary (RQ1):** for each canonical source, the number and share of its images with ≥ 1 confirmed copy in PMC-OA (95 % Wilson interval); for Figshare, also the number of exposed patients out of 233.
- **Secondary:**
  - the transform breakdown (identity, dihedral, crop, panel, overlay) and the class breakdown;
  - the number of distinct PMC articles and figures, and publication years;
  - the share of hits whose caption credits a dataset;
  - the number of near-slice (same-patient) matches;
  - the estimated stage-2 miss rate (from the sampled failed candidates);
  - a prevalence bound corrected with the EXP-016 recall;
  - sensitivity at τ_rec;
  - the query-vs-query overlap table (attribution step);
  - inter-rater κ.

## Decision rule for A3 → A4 (reading stated in advance; Kareem may revise it at the A3 STOP before A4)
- **Few:** fewer than 20 Figshare patients exposed [I, provisional cut-off]. A PMC-OA-based exposed-vs-unexposed study would be under-powered. A4 then uses the documented exposure (MedSAM was developed on Figshare, Suppl. Table 2) and the perturbation probe. RQ1 is reported as a count plus the validated tool ("clean bill of health" if it is zero).
- **Many:** ≥ 20 exposed patients. A4 designs the PMC-CLIP (or similar) exposed-vs-unexposed comparison, with a proper power calculation.
- Either outcome is reported. A zero count is a result, not a failure.

## Compute
- Stage 1: about 2–3 h on the RTX 3050 [I, from the 251 img/s probe; to be re-estimated from EXP-016's measured throughput]. **Announced with a time estimate and started only on Kareem's go.**
- DB embedding: about (3,064 + 5,154 + ~6,000 + 7,023) × 8 ≈ 170k images: minutes.
- Stage 2: CPU, on candidates only; minutes to about 1 h [I].
- Split across computers by zip-entry range is possible (plan, "Running sessions on another computer").

## Ethics and release
- Only IDs are released (PMC figure names, query image IDs, transforms, scores); no images are redistributed.
- Neutral, corpus-level reporting with no accusations against individual papers. FM and corpus authors are contacted before publication [I].

## Limits (stated in advance)
- PMC-OA stands in for PMC-15M (BiomedCLIP), which is not public. Exposure there is inferred, not measured.
- The PMC-OA collection date (and so its coverage of papers after 2015) is not yet known [U]; it is checked in A2 from the PMC ID range and the dataset paper.
- Errors in the sub-figure split can cut or merge panels; EXP-016 F8 only estimates the effect.
- BRISC and Nickparvar facts (sizes, licences, provenance) are from secondary sources until downloaded.
- Recall below 100 % (EXP-016) means the prevalence is a lower bound.

## Amendments
1. **2026-12-06, A3 → A4 rule (Kareem: "do the better for the results").** The fixed cut-off "≥ 20 exposed Figshare patients" is replaced by a power rule. Reason: a fixed count ignores the variance and the size of the unexposed pool.
   - At the A3 STOP, before any FM is run on exposed images, compute the **minimum detectable effect (MDE)**: 80 % power, two-sided α = 0.05, patient-cluster bootstrap design.
   - Inputs: the confirmed exposed patients (E) and the class-matched unexposed pool (U). The per-patient variance comes from our own stored EXP-003 out-of-fold predictions (CNN, not FM). This uses no FM result, so no effect data are seen.
   - The PMC-OA-based exposed-vs-unexposed arm goes to A4 only if the MDE is ≤ 5 points of balanced accuracy (≤ 0.05 Dice for segmentation) [I: a judgment, roughly the size of the gaps that decide FM-vs-CNN rankings].
   - Otherwise A4 uses only the documented-exposure arm (MedSAM; Figshare in its development data) and the perturbation probe. The MDE is reported either way.
2. **2026-12-06, raters (Kareem: "we will see if needed").** Two raters stay the plan. If İbrahim is not available, Kareem labels everything alone. He then re-labels a blinded random 20 % sample (at least 50 pairs) at least one day later. Intra-rater κ replaces inter-rater κ, and single-rater adjudication is stated as a limitation.
3. **2026-12-06, BRISC facts verified** (table above): licence, version, size and checksum read from the Mendeley API and the downloaded zip. Nickparvar is still pending Kareem's Kaggle download.
