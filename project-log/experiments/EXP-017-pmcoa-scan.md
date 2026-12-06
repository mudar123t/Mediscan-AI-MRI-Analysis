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
4. **2026-12-06, session A2, written before the query-set audit results and before the scan (Kareem delegated the decision: "do what is better").** It fixes the detector, the query DB and the run details. No threshold is tuned on scan data.
   - **Frozen detector = the repaired EXP-016 detector** (`EXP-016-detector-validation/thresholds_repair.json`, gate passed after the one repair round):
     - stage 1: DINOv2 ViT-S/14 (timm `vit_small_patch14_dinov2.lvd142m`, 384-d), whitening fitted on the EXP-016 PMC-OA whitening sample (10,000 images, eigenvalue floor 1 %); **τ1 = 0.5615**, so **τ_rec = τ1 − 0.05 = 0.5115**; rule (i) top 5 DB images; rule (ii) top 10 corpus images per DB image (exact merge over chunks);
     - **gutter-only V-split**: the whole image plus its gutter regions, for images with a longer side ≥ 400 px or an aspect ratio ≥ 1.5 (no 2 × 2 grid);
     - stage 2 (A3): rule (a) 64² dihedral correlation ≥ 0.96 on the whole image; rule (b) similarity SIFT, m = 20 inliers, NCC ≥ ν = 0.85, overlap ≥ 0.40.
     - This replaces the SSCD numbers in "Storage" above: DINOv2 raw embeddings in fp16 take about 1.85 M × 1.18 units × 768 B ≈ 1.7 GB.
   - **Query DB composition and the attribution audit** (this makes "Attribution to the original source" concrete):
     - **Figshare:** all 3,064 slices (including the EXP-016 hard-negative patients).
     - **BDNeuro:** only the **374 truly clean images** (the 733 of EXP-012 minus the 359 Figshare copies found by the EXP-016 G1 audit and Kareem's review).
     - **Nickparvar, BRISC (and the 374 BDNeuro):** each image is compared with **every earlier set** in the order Figshare → Nickparvar → BRISC → BDNeuro (BDNeuro vs Figshare is not repeated; EXP-016 G1 did it). Method = EXP-016 amendment-2 G1: the 10 nearest images of the reference set by SSCD (whitened with the EXP-016 sample; reference in 8 orientations), each pair SIFT-verified with a similarity and an affine model. Classes as in G1: *strong* = ≥ 50 inliers, NCC ≥ 0.97, overlap ≥ 0.40; *none* = < 8 inliers or NCC < 0.80 or overlap < 0.40; *borderline* = the rest.
     - **Rule:** strong → a copy: attributed to the canonical image of its match (Figshare if the match is a Figshare slice or a copy of one) and **not used as a separate query**; borderline (against any earlier set, with no strong match) → **excluded from the query DB** and listed for review in A3 (no human review now); none → kept as its own canonical image. A strong match to an excluded image is also excluded.
     - Implementation note: the verification of one query stops at its first strong pair (in SSCD order; the affine fit is tried only if the similarity fit is not strong). This cannot change the class, only which of several equivalent strong references is recorded.
     - **Check in A3:** the human review adds 20 random *strong* pairs per audited set (unlike EXP-016 G1, no strong sample is reviewed before the scan). If the review finds errors among them, the affected attributions are corrected at counting time; the scan itself is not repeated, because a copy dropped from the DB still has its original in the DB.
     - Limits: PMC copies of excluded (borderline) images can be found only through their near-duplicate in the DB, so prevalence for those images is a lower bound; within-set duplicates (e.g. the same Nickparvar image in Training and Testing) stay in the DB and are merged at counting time in A3.
     - Outputs: `EXP-017-pmcoa-scan/attribution.csv` (every audited image: class per reference set, status, canonical image), `attribution_summary.json` (also the query-vs-query table to compare with Uddin & Ferdouse 2026), `query_db.csv` (the scan DB). Code: `scripts/audit_exp017_querysets.py`, `src/mediscan/dedup/querysets.py`.
   - **Facts checked at A2:** C: had 101 GB free, so `images.zip` is **downloaded** (not streamed), with its LFS SHA-256 checked against the HF API (`2cc53148…`); `pmc_oa.jsonl` (454,568,741 bytes, SHA-256 checked) is downloaded too for A3. The Kaggle Nickparvar download holds **7,200 JPEGs** (Training 4 × 1,400, Testing 4 × 400) [V, local], not the 7,023 of secondary sources; its licence is still [U]. The HF repo also holds `checkpoint.pt` (2.39 GB, probably the PMC-CLIP weights [I]), which matters for A4.
   - **Run details:** chunks of 10,000 zip entries in central-directory order (185 chunks), each writing raw fp16 unit embeddings, chunk candidates and a done-marker; JPEG decoding in 8 threads with one chunk of prefetch (it changes speed, not outputs); undecodable entries are counted and skipped; the process asks Windows not to sleep; `scripts/run_exp017_scan.sh` retries with `pipefail` until every chunk is done, then merges. Candidates go to `outputs/exp017/candidates.csv.gz` (CSV instead of parquet, to avoid a new dependency) with the cosine, rules (i)/(ii)/τ_rec, the best corpus region and the DB orientation. A summary goes to `EXP-017-pmcoa-scan/scan_summary.json`, including the PMC ID range (for the "collection date" limit).

5. **2026-12-06, session A3, written and committed before stage 2 is run (no stage-2 result seen).** It fills in details of A3 that the pre-spec leaves open. Nothing in the frozen detector changes.
   - **Stage 2 (frozen, as in the EXP-016 repair test):** for each pair, rule (a) = max over the 8 orientations of the 64² Pearson correlation of the **whole** corpus image with the DB image ≥ 0.96; rule (b) = similarity-SIFT on the whole corpus image (longer side capped at 1,024 px) against the DB image at 256 px, as stored and flipped, with m = 20, ν = 0.85, overlap ≥ 0.40. DB images are rendered exactly as in the scan (`querysets.py`). A corpus image is **verified** if any of its pairs passes; its match is the passing pair with the highest score (`run_exp016.decide`).
   - **Main set** = the `stage2` pairs (94,753). **Sensitivity at τ_rec:** the other recorded pairs (cosine in [τ_rec, τ1) and not in a top-10 list; 48,207) are verified the same way and reported separately; they are not reviewed by eye, and their copy count is the automatic count times the PPV of the main review.
   - **Review sheet** (one shuffled, blinded page; item IDs carry no origin; scores and origin hidden): (1) every verified corpus image, shown with its match (if more than 1,000, a random 300 plus every image whose best pair passes by a small margin only (the pre-spec's "within 10 % of a threshold", made concrete for passing pairs): not corr ≥ 0.98 and not (inliers ≥ 22 and NCC ≥ 0.935); the PPV from the random 300 is then applied to the rest); (2) a random 10 % (at most 300) of the **candidate images** with no verified pair, each shown with its highest-cosine DB image; (3) decoys, 10 % of (1)+(2) (at least 20): two Figshare slices of **different subjects** (subject groups from EXP-016 amendment 2, unsure pairs excluded) with the same class, B = the nearest DINOv2 neighbour of A among those slices; (4) the 88 excluded query images, each with its best borderline reference; (5) 20 random *strong* attribution pairs per audited set (Nickparvar, BRISC, BDNeuro). Seed 17. Each item shows A, B and A warped onto B (affine SIFT fit, else the best orientation), as in the EXP-016 review.
   - **Labels:** *same image (possibly edited)* / *same patient, different slice* / *different* / *unsure*. For (4) and (5), *same image* means the attribution copy is confirmed.
   - **Counting:** a PMC image is a confirmed copy of its shown DB image. A confirmed copy of a DB image counts for that image's canonical image (`attribution.csv`). **Within-set duplicates** are merged with rule (a) between DB images of the same set (corr ≥ 0.96, connected components), for both the numerators and the denominators. Denominators per canonical source = the DB images of that source after merging. Figshare patients: also reported as subject groups (the 9 same-subject PID pairs merged).
   - **Stage-2 miss rate** = *same image* share among the sampled failed candidates (Wilson). **Recall-corrected bound** = count / EXP-016 test core recall (0.961; with its lower bound 0.953 for the upper value).
   - **MDE (amendment 1):** E = exposed Figshare patients (after review; a provisional value from the automatic matches may be shown at the STOP, labelled provisional), U = the other Figshare patients. The per-patient correctness comes from the stored EXP-003 out-of-fold test logits of the **ResNet-18 full-image** arm (closest to an FM on whole images; crop32 reported alongside). SE of the E − U difference in balanced accuracy by a patient-cluster bootstrap (2,000 resamples, class-matched by resampling patients within class); MDE = (1.96 + 0.84) × SE.
   - **Tracing:** Europe PMC REST API (`/search?query=PMCID:PMC…&resultType=lite`), metadata only (year, journal, title), for each article with a confirmed copy (provisionally: with a verified image). Caption keywords as in the pre-spec, case-insensitive, plus "Kaggle" variants ("kaggle.com") and "Nickparvar".
   - **Transform breakdown** (descriptive, from the best pair): *whole-image* (rule a passes) vs *local only* (rule b only); flipped or not; the dihedral orientation of rule (a); scale of the SIFT fit; overlap < 0.9 (crop) ; corpus image matched through a gutter region in stage 1 (panel).

6. **2026-12-06 23:15, session A3, EXPLORATORY (post hoc, after the review; not part of the frozen primary analysis). Kareem: "if it is better and cheap go for it".** Written and committed before the variant is run on any pair.
   - **Variant b′:** rule (b) with an **affine** SIFT fit (`local_verify(affine=True)`, as in the G1 audit) instead of a similarity fit, **NCC ≥ 0.75**, inliers ≥ 20, overlap ≥ 0.40. Motivation: two of the six labelled stage-2 misses look stretched along one axis, one intensity-edited [I].
   - **Gate on labelled pairs only (cheap):** run b′ on the shown pair of the 300 labelled failed candidates, the 46 verified pairs and the 35 decoys. Go on only if b′ passes ≥ 3 of the 6 labelled misses, ≤ 3 of the 294 labelled *different* failed pairs and 0 of the 35 decoys.
   - **If the gate passes:** run b′ on the top-3 stage-2 pairs (by stage-1 cosine) of every failed candidate image (14,287 images; about 40 min CPU [I]). New hits (images that pass b′ and are not in the 300-sample) go to a second blinded review (all if ≤ 300, else a random 300), with 10 % decoys. Reported as an exploratory upper-side estimate beside the frozen counts; the primary RQ1 numbers stay the frozen, reviewed ones.
   - If the gate fails, the miss estimate (≈ 286 [131, 613]) is reported as is.

## Results, part 1: query-set attribution audit (session A2, 2026-12-06; code `4043e6d`)
Files: [attribution.csv](EXP-017-pmcoa-scan/attribution.csv), [attribution_summary.json](EXP-017-pmcoa-scan/attribution_summary.json), [query_db.csv](EXP-017-pmcoa-scan/query_db.csv). Runtime 34 min (SSCD embedding 18 min; 19,948 verification tasks, 110,652 SIFT fits, 15 min on 8 CPU workers). Automatic classes only; no human review yet (A3 reviews all 88 excluded images plus 20 random strong pairs per set).

| Set (images) | Copy (of an earlier set) | Excluded (borderline / chain) | Kept in the DB |
|---|---|---|---|
| Nickparvar (7,200) | 4,992 (all of Figshare) | 30 / 0 | 2,178 (1,800 of them "notumor") |
| BRISC (6,000) | 5,197 | 24 / 3 | 776 (774 "no_tumor") |
| BDNeuro truly clean (374) | 338 (336 via Nickparvar, 2 via BRISC) | 31 / 0 | **5** |

- **Scan DB: 6,023 images** = Figshare 3,064 + Nickparvar 2,178 + BRISC 776 + BDNeuro 5.
- **Figshare coverage** (distinct Figshare slices with a strong copy): Nickparvar 3,022/3,064 = **98.6 %**, BRISC 2,857/3,064 = **93.2 %**. Uddin & Ferdouse 2026 report 99.1 % and 93.8 % [V, see the pre-spec]; our numbers agree within about 0.6 points.
- **Checks of the copy class (not by eye):** the copy's class label agrees with the Figshare slice's class for 99.7 % (Nickparvar) and 99.9 % (BRISC) of copies; median NCC 0.998, median inliers about 240.
- **Many-to-one:** 4,992 Nickparvar copies map to 3,022 Figshare slices (1,754 slices have 2–5 Nickparvar copies). These copies are not byte-identical: they include the same slice in `Training` and `Testing` (a train/test leak inside Nickparvar) and files named `*-aug-*` (augmented copies) [V, file names and SHA-1].
- **New finding [V, automatic; to be confirmed by the A3 sample review]:** of the 374 BDNeuro images that EXP-016 found to be "truly clean" with respect to Figshare, **336 are strong copies of Nickparvar images that are not Figshare copies** (mostly glioma and meningioma, i.e. the non-Figshare part of the Kaggle composite) and 31 more are borderline. Only 5 BDNeuro images are new with respect to all three other sets. This matters for the planned EXP-012 recompute: the 374 images are new to Figshare-trained models (so they remain a valid external test for our models), but they are not new to the public Kaggle data.
- Every Nickparvar "notumor" image (1,800) and 774/1,207 BRISC "no_tumor" images are kept: Figshare has no tumour-free slices.

## Results, part 2: stage-1 scan (session A2, 2026-12-06 15:13–18:29; code `4043e6d`)
Files: [scan_summary.json](EXP-017-pmcoa-scan/scan_summary.json); local (git-ignored): `outputs/exp017/candidates.csv.gz` (142,960 rows, 2.7 MB), raw fp16 unit embeddings `outputs/exp017/chunks/` (1.9 GB), `outputs/exp017/scan.log`.
- **Coverage:** all 1,848,719 entries embedded; **0 undecodable**; 2,209,496 units (1.195 per image, as projected from EXP-016's 1.18).
- **Runtime:** 3.24 h of chunk time (52–89 s per 10k chunk; slower stretches came from CPU load, not the GPU, which ran at 75 °C without throttling), within the 3.5–4 h approved; no retry was needed.
- **Stage-1 output (no pixel verification yet):**
  - images with max cosine ≥ τ1 (0.5615): **9,183** (0.50 %; EXP-016's dev background rate was 0.18 % with a smaller, tumour-only DB, so the larger DB with tumour-free images draws more lookalikes [I]); ≥ τ_rec (0.5115): 19,691;
  - **stage-2 candidates (rule i ∪ rule ii): 14,333 images, 94,753 pairs**; 8,206 images come only from rule (ii);
  - candidate images by DB set: Nickparvar 9,324, Figshare 5,090, BRISC 3,514, BDNeuro 32 (an image can match several sets);
  - descriptive only: 258 images have max cosine ≥ 0.7, 21 ≥ 0.8, 4 ≥ 0.9; 13.4 % of stage-2 pairs come from a gutter region, and all 8 orientations occur (identity 30,086; left-right flip 24,313; …).
  - None of these is a confirmed copy: EXP-016 showed that most stage-1 candidates fail stage 2. Counts of copies come only from A3.
- **Corpus facts for the limits section:** 238,548 distinct PMC articles; PMC IDs from PMC212319 to PMC9436625 [V]. PMC IDs near 9.4 M were assigned around 2022 [I, not checked], so the corpus probably covers papers up to about 2022.
- **Next (A3):** stage-2 verification of the 94,753 pairs (CPU; EXP-016 measured 10.3 s per 1,000 pairs, so about 16 min [I]), then the blinded human review (verified pairs + 10 % of failed candidates + decoys + the 88 excluded query images + 20 strong attribution pairs per set).

## Results, part 3: stage 2, review sheet, tracing — PROVISIONAL (session A3, 2026-12-06; code `1ff0e02`)
Automatic matches only; **no human label yet**, so every count below is provisional ("verified", not "confirmed"). Files: [counts_provisional.json](EXP-017-pmcoa-scan/counts_provisional.json), [matches_provisional.csv](EXP-017-pmcoa-scan/matches_provisional.csv) (IDs only). Local: `outputs/exp017/stage2/verify.csv.gz` (all 142,960 pairs), `europepmc.json`, `captions.json`, `dup_edges.csv`; review page `outputs/exp017/review/` (key `review_key.csv`, SHA-256 prefix `ebc428efd5329b5e`; raters must not open it).
- **Stage 2** (frozen rule): 142,960 pairs verified in ≈ 57 min (CPU, 8 workers; the 16 min estimate was too low because the corpus-side SIFT dominates). **200 verified pairs in the main set = 46 PMC images** (1 more image at τ_rec only). All 46 pass via rule (b) (local SIFT); none via rule (a). 6 matched through a flipped DB image, 9 with overlap < 0.9 (crop); SIFT scale 0.78–1.51 (10–90 %). 31 images verify against one DB image; four (two articles) against 26–45 near-identical Nickparvar "notumor" images.
- **Review sheet** (529 shuffled, blinded items): 46 verified (all, < 1,000), 300 failed candidates (10 % of 14,287 capped at 300), 35 decoys, 88 excluded query images, 60 strong attribution pairs. **Deviation (decoys):** Figshare PIDs with the same MR base (e.g. MR049453 / MR049453B) are treated as one subject, because the first draft paired such slices; this is stricter than amendment 5.
- **Deviation found (within-set merge), not yet decided:** amendment 5's merge (rule a between DB images) links **neighbouring slices**: all 96 Figshare rule-(a) edges fail the G1 strong SIFT test (e.g. Figshare rows 2–3–4), and it chains Nickparvar "notumor" images (component of 81). Three modes are reported; the proposed main is **strong** (rule-(a) edge kept only if G1 strong), pending Kareem. Of 20,662 Nickparvar rule-(a) edges, 10,996 are strong (3 checked by eye: re-saved copies [I]).

| Source (canonical images: strong / none / rule a) | PMC images | Articles | Exposed canonical images, strong merge | none | rule a (amendment 5) |
|---|---|---|---|---|---|
| Figshare (3,064 / 3,064 / 2,969) | 21 | 8 | 20 = 0.65 % [0.42, 1.01] | same | 19 = 0.64 % |
| Nickparvar (684 / 2,178 / 531) | 24 | 14 | 20 = 2.9 % [1.9, 4.5] | 21 = 0.96 % [0.63, 1.47] | 20 = 3.8 % |
| BRISC (771 / 776 / 768) | 0 | 0 | 0 | 0 | 0 |
| BDNeuro (4 / 5 / 4) | 1 | 1 | 1 | 1 | 1 |

- **Figshare patients:** 18/233 = 7.7 % [4.9, 11.9] (provisional). Recall-corrected Figshare images: ≈ 20.8–21.0.
- **Articles:** 21 distinct (all found in Europe PMC); years 2012 (1), 2014 (2), 2015 (1), 2017 (2), 2020 (1), 2021 (5), 2022 (9). Journals led by Comput Math Methods Med (3), Comput Intell Neurosci (2), Healthcare (Basel) (2).
- **Direction of copying [I, not checked]:** the 2012 Figshare match (PMC3513975) predates the 2015 Figshare release, and the 2014–2015 Nickparvar matches predate the Kaggle set; these papers may be *sources* of the benchmark images rather than republications. To check after the review (authors vs Cheng et al.).
- **Caption credit:** 1/46 captions names a dataset ("Kaggle"/"SARTAJ"); none names Figshare or Cheng.
- **MDE (amendment 1), provisional E = 18 patients:** ResNet-18 full 0.209 (SE 0.074), crop32 0.164 → far above 0.05. Unless the review changes E a lot, the PMC-OA exposed-vs-unexposed arm is **not** powered; A4 would use the documented-exposure arm (MedSAM) and the perturbation probe.
- **Still to do (A3 second half):** human labels (Kareem, İbrahim or single-rater fallback), κ, adjudication; reviewed counts (`--step count --final`), stage-2 miss rate, attribution corrections.

## Results, part 4: human review (session A3, 2026-12-06; one rater, Kareem; decisions [ADR-0014](../decisions/ADR-0014-a3-review-decisions.md))
Files: [review_labels_rater1.csv](EXP-017-pmcoa-scan/review_labels_rater1.csv) (529 items, all labelled), [counts_reviewed.json](EXP-017-pmcoa-scan/counts_reviewed.json), [matches_reviewed.csv](EXP-017-pmcoa-scan/matches_reviewed.csv). İbrahim did not label → **single-rater fallback (amendment 2)**; the intra-rater re-label (106 items, `outputs/exp017/relabel/review.html`, ≥ 1 day later) is pending, so κ is not yet available. The review page did not quote labels containing a comma in its CSV; the file was re-read by splitting on the first comma (no label lost; 529/529) and the page is fixed.

| Review part | n | same image | same patient | different |
|---|---|---|---|---|
| Verified (stage 2) | 46 | 44 | 1 | 1 |
| Failed candidates (random 10 %, capped) | 300 | **6** | 0 | 294 |
| Decoys (different subjects) | 35 | 0 | 1 | 34 |
| Excluded query images (88) | 88 | 87 | 0 | 1 |
| Strong attribution pairs | 60 | 58 | 1 | 1 |

- **PPV of stage 2:** 44/46 = 0.957 [0.855, 0.988]. Decoys called the same image: 0/35 (upper bound 9.9 %).
- **Stage-2 miss rate:** 6/300 = 2.0 % [0.9, 4.3] of the 14,287 failed candidate images → **about 286 [131, 613] copies missed** (estimate; more than the 44 confirmed). 5 of the 6 are tumour-free Nickparvar/BRISC images and 1 is Figshare. By eye [I, Claude, not a rater]: two look like copies **stretched along one axis** (R0446, R0450), which the similarity-SIFT rule cannot align, one is an intensity-edited copy (R0346: 65 inliers, NCC 0.78 < ν); R0392 and R0174 look different to Claude and R0092 is unclear. The confirmed counts are therefore a **clear lower bound**, mainly for the tumour-free images.
- **Attribution check:** strong pairs confirmed Nickparvar 20/20, BRISC 20/20, BDNeuro 18/20 (0.90 [0.70, 0.97]; one same patient, one different). Excluded images: 87/88 are copies (BDNeuro 30/31, BRISC 27/27, Nickparvar 30/30), so the borderline class was almost always a copy; `bdneuro:train/pituitary/pituitary_train_00146.jpg` is new (not in the DB, so its PMC exposure is unknown). The "336/374 BDNeuro images are Nickparvar copies" finding holds at about 90 % precision (sample of 20).
- **Confirmed copies (strong merge, ADR-0014):** 44 PMC images in **20 articles** (2012–2022):

| Source (canonical images) | PMC images | Articles | Exposed canonical images |
|---|---|---|---|
| Figshare (3,064) | 21 | 8 | **20 = 0.65 % [0.42, 1.01]**; **18/233 patients = 7.7 % [4.9, 11.9]** (glioma 11, meningioma 6, pituitary 3 slices) |
| Nickparvar (684 after strong merge; 2,178 without) | 22 | 13 | 18 = 2.6 % [1.7, 4.1] (no merge: 19 = 0.87 % [0.56, 1.36]) |
| BRISC (771) | 0 | 0 | 0 |
| BDNeuro, new images (4) | 1 | 1 | 1 |

- Recall-corrected Figshare images (EXP-016 core recall): ≈ 20.8–21.0; the stage-2 miss estimate is the larger correction.
- Transforms (best pair): all 44 via rule (b); 6 flipped; 8 cropped (overlap < 0.9); SIFT scale 0.76–1.51 (10–90 %); none through a gutter region.
- Caption credit: 1/44 names a dataset ("Kaggle", "SARTAJ"); none names Figshare or Cheng.
- **MDE (amendment 1), E = 18 confirmed patients:** 0.209 (ResNet-18 full), 0.164 (crop32) ≫ 0.05 → **A3 → A4: documented-exposure arm (MedSAM) + perturbation probe** (ADR-0014). The PMC-OA arm could not reach 0.05 even if all 233 patients were exposed [I, SE ∝ 1/√n_E].
- **Pending:** intra-rater κ (re-label ≥ 1 day later). Open (Kareem): whether to run an **exploratory, post-hoc** stage-2 variant (affine SIFT, lower ν) on the failed candidates to recover stretched/edited copies, clearly labelled as not pre-specified, with its new hits reviewed by eye; and checking the direction of copying for the 2012–2015 articles.

## Results, part 5: intra-rater agreement, exploratory variant, direction of copying (session A3, 2026-12-06 evening)
- **Intra-rater κ (amendment 2):** Kareem re-labelled the 106-item blinded, re-shuffled sample ([relabel_labels_rater1.csv](EXP-017-pmcoa-scan/relabel_labels_rater1.csv); key `outputs/exp017/relabel/relabel_key.csv`). Agreement 104/106 = 0.981, **Cohen's κ = 0.959** (4-class and same-vs-not identical). The two changes are exactly the two items where the first label had overturned an automatic attribution (R0379 excluded BDNeuro pituitary, R0310 strong BDNeuro meningioma: *different* → *same image*); the first labels are kept for counting (pre-specified), and the two are reported as uncertain. **Deviation:** the re-label was done the same evening (~2 h later), not ≥ 1 day later as amendment 2 asks; new IDs and order limit, but do not remove, recall bias.
- **Exploratory variant b′ (amendment 6): gate FAILED.** On the labelled pairs ([bprime_gate.csv](EXP-017-pmcoa-scan/bprime_gate.csv)) b′ passed 1/6 labelled misses (R0346; needed ≥ 3), 1/294 labelled *different* failed pairs, 0/35 decoys, and 46/46 verified pairs (incl. both rejected ones). The stretched-looking misses (R0446, R0450) are not recovered by an affine fit either. Not run on the failed candidates; the stage-2 miss estimate (≈ 286 [131, 613]) stands. Runtime ≈ 1 min.
- **Direction of copying ([early_articles.json](EXP-017-pmcoa-scan/early_articles.json), Europe PMC core metadata):** all 6 matched articles from before 2020 were checked.
  - **PMC3513975 (2012, Comput Math Methods Med, doi 10.1155/2012/280538), 4 Figshare slices:** Huang, **Yang W**, Yu, Lu, **Feng Q**, Chen, Southern Medical University. Yang Wei and Feng Qianjin are co-authors of Cheng et al. 2015 [V, references.bib] → this is very probably the **dataset creators' own earlier paper (an origin, not a republication)** [I]. Without it, the Figshare copies in later papers are 16 slices from 14 patients in 7 articles (2020–2022) [V, matches_reviewed.csv].
  - **Nickparvar, 5 articles 2014–2017** (case reports and reviews: Oncol Lett 2014, Case Rep Emerg Med 2014, PLoS One 2015 (Nanfang Hospital), Sci Rep 2017, Med Sci 2017): they predate the Kaggle composite (built 2020–21 from SARTAJ/Br35H [secondary, U]), so the copying went **paper → Kaggle dataset** [I]. Kaggle benchmark images thus include figures taken from published case reports.
