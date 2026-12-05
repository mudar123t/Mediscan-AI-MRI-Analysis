# Open brainstorm: the most valuable next contribution (2026-12-05)

- **Author:** research-strategist agent (Claude), for Kareem and the supervisor.
- **Inputs read:** `project-log/HANDOFF.md`, `ideas/idea-matrix.md`, `research/research-summary.md`, `research/2026-12-05-data-integrity-novelty-check.md`, `experiments/EXP-012`, `EXP-014`, `EXP-010` (excerpts), `data/processed/figshare_256/metadata.csv` (columns only, plus one read-only check, see §4.5).
- **Web work:** about 35 searches (mostly "extended" mode) and about 25 pages opened (arXiv abstracts or HTML, GitHub, Zenodo, Frontiers, PMC). Each reference in §6 says whether I opened it.
- **Labels:** **[V]** = verified from a source I opened or from the team's files; **[I]** = my inference; **[U]** = unknown. "Not found" always means "not found in my searches". It does not mean "nobody has done it".
- **Scope note:** This is an idea document. No code, model or log was changed. HANDOFF.md and CHANGELOG.md were **not** updated, because the brief allowed only this file to be written.

---

## 1. Executive summary

**Top recommendation: "Upstream leakage". Measure whether the standard 2D brain-tumour MRI benchmarks are already inside the pretraining data of the medical foundation models that the field now uses as baselines, and whether that exposure inflates their scores.**

In plain language: the field has learned (in 2026, from several groups) that public brain-tumour datasets leak into their own test splits and into "external" datasets such as BDNeuro. The team found this independently, including the mirrored copies that hash-based audits miss. The next, unexamined place for the same copies to hide is the **pretraining corpora of foundation models**: MedSAM, SAM-Med2D, BiomedCLIP-style models trained on PubMed Central figures, and others. Papers that publish "foundation model vs CNN" benchmarks on Figshare or Kaggle (for example Asare 2026, which includes foundation models) assume that the FM never saw those images. Nobody I could find has checked that for brain-tumour benchmarks.

**Why this one:**
1. **It is new.** The closest works are a contamination audit of medical **VQA** benchmarks against PMC-OA (Xu et al. 2026), file-path overlap checks in 3D brain-MRI FM papers, and a 3D duplicate study of 1,034 public datasets (Kirchhoff et al. 2026, NeurIPS E&D). None of them audits 2D brain-tumour classification or segmentation benchmarks against FM corpora at the image level with flip, crop and rescale invariance, and none measures the effect of exposure on downstream scores. [V for the existence of those works; I/"not found" for the gap]
2. **It uses the team's actual strengths:** a dihedral-invariant duplicate detector that already found 2,296 mirrored copies that pHash-style screens missed (EXP-012) [V]; patient IDs that let any match be traced back to a Figshare patient [V]; a verified-clean 733-image external set [V]; and the MedSAM experiment (EXP-011), whose validity depends on the same question [I].
3. **Its outcome is useful either way.** A positive finding changes how FM benchmarks are reported. A negative finding ("no measurable exposure in corpora X and Y") is a citable clean bill of health with a reusable tool.
4. **It is feasible.** The main open corpus (PMC-OA figures, about 1.85 M figures, 22 GB) fits on the laptop's 37 GB free disk [V size from Xu et al.'s search snippet; I opened the abstract, not the size table]. Larger corpora need a university server or about USD 20–60 of cloud storage and egress [I, rough].

**Runner-up proposals** (§4): (B) conformal referral that stays valid for patients, classes and failed segmentations, using the team's own segmentation-failure detector; (C) a provenance-certified clinical test cohort with a reader study (highest long-term value, needs a hospital); (D) a cross-modality screen of "new" clinical 2D datasets for transformed copies of older public data; (E) a location- and plane-stratified "where vs what" hard-case evaluation, narrowed because a 2026 manuscript already covers most of the shortcut angle.

**Important side finding for the thesis (must act on it):** a 2026 GitHub repository with a manuscript submitted to *Journal of Neuroscience Methods* (Farhan, "Reducing tumor-independent shortcut learning", §2) reports, on Figshare with patient-level folds: a tumour-reliance score; about two-thirds of above-chance accuracy surviving when the tumour is replaced by healthy tissue; head outline alone reaching up to 58 % balanced accuracy; and **input restriction to a segmentation-based ROI window with a context margin plus abstention**. It also external-tests on BraTS and BDNeuro after near-duplicate removal ("47 % to 100 % of images in public collections were near duplicates of Figshare"). This overlaps the team's crop32 and context-margin findings and the BDNeuro audit. It is not peer-reviewed yet, but it should be cited and positioned against in the thesis [V, repository page opened; numbers as stated there].

---

## 2. The state of the field, late 2026 (short)

**Data integrity is now a crowded topic for 2D brain-tumour MRI.**
- Vangala et al. (arXiv 2610.00421, Sep 2026): 28.8 % of the dominant corpus's test split has a near-twin in training; 95.5 % of traceable test images share a patient with training; file-header features alone separate tumour from no-tumour at 0.959 balanced accuracy [V].
- Asare (arXiv 2611.11793, Nov 2026): 36 % of test images have a near-duplicate in training; accuracy falls from 94.5–95.6 % to 90.3–91.7 % on clean images; external BDNeuro accuracy is 77.6–95.0 % on 1,675 non-duplicate images. Shortcut tests: removing the background costs only 0.4–1.3 points, while removing the brain leaves 25.8–40.3 % accuracy; the source dataset can be predicted from the embeddings with 82.3–86.4 % accuracy. No flip-invariant screen and no plane analysis [V, HTML sections 3.3, 3.11, 4.10 read through a fetch].
- Li & Oluwadare (arXiv 2611.28161): on Figshare, patient overlap inflates balanced accuracy by +0.032 to +0.046 [search snippet of the abstract only, U].
- Farhan (GitHub, manuscript submitted 2026): see §1; shortcut reliance and input restriction on Figshare, plus external BraTS/BDNeuro [V repository].
- Copycats (Jiménez-Sánchez et al., NeurIPS 2024 D&B): governance and duplication of medical datasets on Kaggle and Hugging Face [V abstract].
- Kirchhoff et al. (arXiv 2611.10144, NeurIPS 2026 E&D): 565k 3D images from 1,034 public datasets; a lower bound of 118k duplicate pairs; proposes a provenance metadata profile (MAP). 3D only [V abstract].

**Foundation models (FMs) and contamination.**
- Medical VQA: Xu, Wu & Ryu (arXiv 2606.10066) audit SLAKE, PathVQA, VQA-RAD and OmniMedVQA against PMC-OA. About 19.8 % of SLAKE-En images have an unusually close neighbour under SigLIP-B-16 (4.2 % under SO400M); most flags are same-view images of different patients, not copies [V abstract].
- Brain-MRI FMs: Luu & Tuchinov (arXiv 2610.13027) state that pretraining data "are not fully documented", so overlap can only be excluded for known datasets [V]. Pang et al. (arXiv 2606.08164) is a preprocessing cost study; I did not confirm an overlap audit in its abstract [V abstract].
- MedSAM (Ma et al. 2024): the full training list is in supplementary tables 1–4, which I could not open. Figshare is not cited in the main text or the references [V main text; U whether Figshare is in training].
- SA-Med2D-20M (arXiv 2311.11969): no Figshare, SARTAJ or Br35H row in the appendix table; there is a 2D "braimMRI" tumour row of unknown origin [V table text; U origin].
- **Gap:** no image-level audit of 2D brain-tumour benchmarks against FM corpora, and no measurement of exposure effects, found [I, "not found" in four targeted searches].

**Uncertainty, conformal prediction and deferral.**
- Brain-tumour type with segmentation-guided ROI, conformal referral and shift: Nguyen et al. 2026, IEEE Access [V in the team's files, `novelty-recheck-2026-12-04.md`].
- MC-dropout triage: Sharma 2026 (arXiv 2607.16317) [V in the team's files].
- Conformal prediction for clustered (patient) data: Dunn, Wasserman & Ramdas (JASA 2023, arXiv 1809.07441) [V]. Conformal prediction for **seg→cls cascades conditioned on upstream segmentation quality**: not found [I]. CASCADE CP (arXiv 2605.20468) is about two-stage *tabular* Parkinson's dosing, not imaging [V].

**Datasets and clinical realism.**
- BRISC (Sci Data 13, 361, 2026; arXiv 2506.14318): 6,000 T1-CE images in 4 classes, with masks and a **plane label for each image**, "collated from multiple public datasets" [V abstract]. If BRISC contains Figshare images, its plane labels can be transferred to Figshare through the team's matcher [I].
- No public, patient-level, multi-centre T1-CE cohort that has glioma, meningioma and pituitary tumours *from the same sites* was found. MOTUM (67 patients) covers high-grade glioma and metastases only [search snippet, U]. The BraTS 2025 Lighthouse tasks (PED, MEN, MEN-RT, MET) are segmentation tasks with per-task preprocessing [search snippets, U].
- Pituitary 3D open data: Pandit et al., Sci Data 2025, 136 patients, T1-CE [search snippet; I could not open the page, U].

---

## 3. Long list of candidate ideas (one line each, with verdict)

| # | Idea | Verdict | Why |
|---|---|---|---|
| 1 | **Upstream leakage:** audit FM pretraining corpora for 2D brain-tumour benchmark images, then measure the effect of exposure on FM scores | **KEPT, #1** | Not found; uses the team's matcher and traceability; cheap core; positive or negative outcome both publishable |
| 2 | Re-audit the Kaggle composite (Figshare + SARTAJ + Br35H) | KILLED | Done by Vangala, Asare, Li & Oluwadare, BRISC-related work and Mia et al. (see the team's 2026-12-05 novelty check) |
| 3 | BDNeuro duplicate paper on its own | KILLED as a paper | Asare and the Farhan repository came first; keep it as a confirming note or letter with the mirrored-copy and patient-traceability details |
| 4 | Cross-modality screen of "claimed-original" clinical 2D datasets (Mendeley, Data in Brief, Kaggle) for transformed copies of canonical sets | **KEPT, #4** | Copycats covers re-uploads and governance; Kirchhoff covers 3D collections; transformed copies inside *new data papers* across modalities were not found |
| 5 | Benchmark of duplicate detectors for invariance (flip, rotation, crop, rescale, windowing) on medical images | MERGED into #1/#4 | Needed as tooling; too small alone; Truong et al. (ISBI 2024) benchmark embeddings without an invariance focus [V abstract] |
| 6 | Patient-clustered, segmentation-aware, shift-aware conformal referral for the seg→cls cascade | **KEPT, #2** | Fixes the team's own measured failures (meningioma coverage 0.78, collapse under shift); conditioning on upstream quality not found |
| 7 | Better router criterion (non-AURC τ1) | KILLED | Averaging already matches or beats the router (EXP-014); further routing work has low value |
| 8 | nnU-Net or a stronger segmenter | KILLED as a contribution | Not novel; a higher Dice would not change any research answer |
| 9 | Multi-task seg+cls | KILLED | Very common, with no reliable gain (team's Phase 4: Ferreira 2024 and others) |
| 10 | SAM or MedSAM variants as a quality signal | KILLED | EXP-011 is negative; prompt-jitter uncertainty is published (UR-SAM; team's Phase 4) |
| 11 | Tumour-erased / tumour-only / head-outline shortcut decomposition on Figshare | **RESHAPED → #5** | Largely covered by the Farhan repository (and partly by Asare's background/brain removal and an unreviewed GitHub ablation); what remains is **plane** and **anatomical-location** stratification with radiologist labels |
| 12 | Imaging plane as a shortcut (pituitary over-represented in some planes?) | MERGED into #5 | Plane not analysed in Asare or Farhan; my quick check suggests location alone is weak (§4.5) |
| 13 | Location-matched hard-case benchmark (sellar/parasellar meningioma vs pituitary adenoma; extra-axial glioma) | MERGED into #5 | No location-stratified evaluation found; the team's EXP-010 noted a sellar-meningioma failure example |
| 14 | Provenance-certified multi-class clinical test cohort (Turkey) with a reader study on referral | **KEPT, #3** | Fills the gap that BDNeuro was supposed to fill; no comparable public cohort found; needs a hospital, ethics approval and radiologists |
| 15 | Open-set test (metastasis, lymphoma, abscess) on public data | RESHAPED → part of #3 | On public data each class comes from a different source and preprocessing (BraTS-METS skull-stripped, etc.), so open-set results would measure source, not pathology [I, see Vangala's source-label confound] |
| 16 | 3D pan-tumour classification across BraTS sub-challenges | KILLED | Same source/preprocessing confound as #15 [I] |
| 17 | IDH/MGMT prediction from MRI | KILLED for this team | Different data and task, 3D multi-sequence, crowded field [I, not searched in depth] |
| 18 | Diffusion counterfactuals (same anatomy, different tumour type) to probe classifiers | PARKED | Heavy; tumour transplantation in the Farhan repository already gives a cheaper counterfactual |
| 19 | Grounded 2D report generation with an LLM | PARKED | Hard to measure; 3D versions exist (team's Phase 4: BTReport) |
| 20 | Memorisation of public brain-tumour images by closed VLMs (GPT-5, Gemini) | MERGED into #1 as an optional arm | Training data closed, so only behavioural evidence (seen vs perturbed images) is possible; GPT-5 brain-MRI reasoning has been evaluated (arXiv 2508.10865, search snippet) |
| 21 | Meta-regression of reported accuracies in the literature against split protocol and external testing | KEPT as a minor option | The MDPI 2026 systematic review counts studies but gives no pooled estimate [search snippet, U]; cheap; good thesis background, weaker as a paper |
| 22 | Re-test publicly released brain-tumour checkpoints (Hugging Face, GitHub) on verified-clean data | MERGED into #3/#1 | A good add-on experiment; small on its own |
| 23 | Patient-level aggregation of slice predictions | MERGED into #2 | Small; natural inside clustered conformal |
| 24 | Synthetic-data memorisation and privacy | KILLED | Known area; no link to the team's assets [I] |
| 25 | Federated or multi-site training | KILLED | No multi-site data |
| 26 | Edge quantisation / mobile deployment | KILLED | Very common (team's Phase 4) |
| 27 | Segmentation-first vs full-image classification across domains (skin, breast US, chest X-ray) with controlled mask degradation | PARKED | Not found as a controlled multi-domain study; the team's EXP-004 protocol transfers directly; but it moves away from brain MRI, and the Farhan repository already makes the ROI-restriction point for brain MRI |

---

## 4. Top proposals

### 4.1 Proposal A (rank 1): Upstream leakage. Are brain-tumour MRI benchmarks inside the foundation models we evaluate?

**Idea and research questions**
- **RQ1 (prevalence):** What fraction of images from the standard 2D brain-tumour benchmarks appears in the documented pretraining corpora of open medical foundation models? Benchmarks: Figshare/Cheng, SARTAJ, Br35H, the Kaggle composite, BRISC and BDNeuro. Corpora: PMC-OA figures; SA-Med2D-20M; MedSAM's listed training sets; BiomedParseData; MedTrinity-25M where downloadable. Copies count whether they are exact, mirrored or rotated, or cropped and rescaled panels inside compound paper figures.
- **RQ2 (effect):** Do FMs score higher on benchmark images that were in their pretraining data than on matched images that were not? Matching uses class, plane, tumour size and source. Tasks: zero-shot classification (CLIP-type models), linear probe or kNN on frozen features, and box-prompted segmentation (MedSAM / SAM-Med2D Dice).
- **RQ3 (practice):** What should an "exposure statement" for FM benchmark results contain, and how much does it change published FM-vs-CNN comparisons when applied?

**Why it is new (novelty check)**
- Queries run (all extended mode): "medical foundation model pretraining data contamination downstream benchmark overlap brain tumor MRI"; "audit test set leakage into pretraining corpus medical imaging foundation models duplicate detection BiomedCLIP RadImageNet …"; "'pretraining' 'contamination' medical image segmentation foundation model evaluation datasets overlap SAM-Med2D MedSAM …"; "image-level duplicate audit foundation model pretraining corpus vs downstream benchmark radiology near-duplicate BiomedCLIP PMC-OA …"; "membership inference self-supervised vision encoder medical images … seen vs unseen"; plus dataset-list lookups for MedSAM, SA-Med2D-20M, MedTrinity-25M and BiomedParse.
- Closest works and how this differs:
  - Xu et al. 2026 (arXiv 2606.10066): medical **VQA** benchmarks vs PMC-OA, using embedding nearest neighbours with a natural-image null. Most flags were "same-view images of different patients". It does not cover 2D tumour classification or segmentation benchmarks, uses no flip, crop or pixel verification, and does not measure the effect on task scores [V abstract; the adjudication detail is from a search snippet].
  - Kirchhoff et al. 2026 (arXiv 2611.10144): duplicates **among** 1,034 public 3D datasets with perceptual hashing; no FM-corpus-vs-benchmark effect study; 3D only [V].
  - Luu & Tuchinov 2026 and Triad-type 3D brain FMs: documentation-based exclusion of known overlaps, not image-level audits [V for Luu; Triad from a search snippet only].
  - Asare 2026: benchmarks FMs on brain-tumour data and audits train/test duplicates, but not FM pretraining exposure [V].
- **Verdict:** I did not find an image-level, transformation-invariant audit of 2D brain-tumour benchmarks against FM corpora, nor an exposure-effect measurement for them [I]. Brain tumour is a good first case because the Figshare patient IDs allow patient-level traceability, which no other popular 2D benchmark offers [V that Figshare has PIDs].

**Why it matters**
- FMs are becoming the default baseline and feature extractor. If benchmark images sit in their pretraining data, "FM beats CNN" claims on these benchmarks are biased in the same way the 2026 audits showed for train/test splits [I].
- Who benefits: authors and reviewers of FM benchmark papers; FM builders (who can deduplicate before release); dataset maintainers. Expected change: an "exposure statement" next to FM results, analogous to the decontamination reports now standard in LLM evaluation [I].
- For the team, it turns a field-crowded topic (dataset leakage) into a new direction where they have a head start (mirror-aware matching and patient traceability).

**Connection to the team's work**
- Reuses: the EXP-009/EXP-012 duplicate pipeline (8 dihedral transforms; correlation ≥ 0.96 ⇒ copy; 2,296/2,297 flagged pairs at ≥ 0.99) [V]; Figshare PIDs, so matches can be traced to patients [V]; the 733 clean BDNeuro images as a non-exposed control set [V]; MedSAM inference code (EXP-011) [V].
- It also tests whether the team's own EXP-011 (MedSAM as a second opinion) could have been favoured by exposure. The answer would sharpen an existing thesis result rather than replace it [I].

**Method and experimental design**
1. **Detector (extends EXP-012):**
   - Stage 1, candidate retrieval: embedding nearest neighbours (DINOv2 or SigLIP features) over all corpus images and over **sub-panels** of compound figures (panel detection by simple connected-region or whitespace splitting, then sliding windows) [I].
   - Stage 2, verification: dihedral-group normalised cross-correlation at multiple scales, plus local keypoint matching with RANSAC (to handle crops, rescaling, JPEG, intensity windowing and text overlays).
   - Decision: a pre-registered threshold, with manual adjudication of a stratified sample by two people blinded to the source.
2. **Detector validation:**
   - A synthetic injected-copy suite: insert known transformed copies of Figshare images (mirror, rotation, crop 50–100 %, rescale, gamma, JPEG, arrows and text overlays, collage into a multi-panel figure) into a PMC-OA subset. Report recall and precision per transform type with CIs.
   - Baselines: pHash with a Hamming threshold (as in Asare), thumbnail NCC, embedding-NN thresholds (as in Xu et al.), and the identity-only correlation from EXP-009.
3. **Prevalence (RQ1):**
   - For each benchmark × corpus pair: the fraction of benchmark images with a verified copy, with Wilson CIs; for Figshare, also the number of **patients** exposed.
   - The transform breakdown (exact, mirrored, cropped panel …) and the provenance of each hit (which paper or figure, or which corpus source).
4. **Effect (RQ2):**
   - Within each benchmark, compare the exposed set E with a matched unexposed set U (matched on class, plane, tumour area and source dataset; patient-disjoint).
   - Metrics: FM zero-shot accuracy (BiomedCLIP-type), linear probe and kNN (frozen FM features; probe trained on a third disjoint set), and MedSAM / SAM-Med2D Dice with the same box prompts as EXP-011.
   - Primary estimand: Δ = score(E) − score(U), with a patient-cluster bootstrap CI.
   - Control 1: the same Δ for a model that is certainly unexposed (an ImageNet-only backbone, or DINOv2 if its data are documented as non-medical; to verify). This rules out "E images are simply easier".
   - Control 2: a **placebo exposure**, where Δ is computed for a random pseudo-E set. Its Δ should be about 0.
5. **Pre-stated reading:** if the CI of Δ for an FM excludes 0 and the control models' Δ includes 0, exposure inflates FM scores. If the CI includes 0 with a margin narrower than ±2 points, report "no measurable inflation at this power" [I, the threshold to be fixed in a pre-registration file, as the team did for EXP-012/014].
6. **Optional arm:** a behavioural memorisation probe for closed VLMs (seen vs mirrored vs locally perturbed copies). It is clearly labelled as indirect evidence.

**Data, models and compute needed**
- **Corpora:**
  - PMC-OA figures, about 22 GB (fits locally) [size from a search snippet of Xu et al., U until checked].
  - SA-Med2D-20M: size [U], probably hundreds of GB to TB; needs a university server or cloud storage (rough estimate USD 20–60 for temporary storage and egress, or free on a university cluster) [I].
  - MedSAM training sets: rebuild from supplementary tables 16–17 links [V that the links exist there; their content U].
  - BiomedParseData (Hugging Face; partly hosted) [search snippet].
- **Benchmarks:** Figshare (local), the Kaggle composite, BRISC, BDNeuro (already used), SARTAJ and Br35H (public).
- **Models:** BiomedCLIP or PMC-CLIP (public weights [I]), MedSAM (already used), SAM-Med2D, DINOv2 (control).
- **Compute:** embedding about 2–5 M images (or panels) with a ViT-B on the RTX 3050 is roughly 10–40 GPU-hours [I, rough; it must be measured with a probe, as the team usually does]. Verification is CPU-bound, but only on candidates. Per the team's GPU-reliability rule, long jobs need resumable chunks and an auto-retry loop.
- **People:** two students; ideally one radiologist for 2–4 hours of adjudication of ambiguous matches.

**Risks, failure modes, what a negative result still teaches**
- *Corpora incompletely documented or not released* (e.g. BiomedCLIP's PMC-15M is not public [I]). Mitigation: use PMC-OA as a documented proxy and state it as a limitation; Xu et al. use the same proxy.
- *Low prevalence* (for example, a few dozen Figshare panels in PMC figures). That still yields a concrete, citable count and a validated tool; RQ2 then has low power, and this must be reported honestly.
- *False positives from anatomical similarity* (brain slices look alike; Xu et al. saw this). Mitigation: pixel-level verification plus human adjudication; never claim copies from embedding similarity alone.
- *Ethics and tone:* report corpus-level facts, not accusations; contact FM authors before publication [I].
- Negative result: "These FMs' brain-tumour scores are not explained by exposure", plus an open, invariance-tested matcher. Both are useful.

**Publication potential and effort**
- Venues: MICCAI 2027 main track (if RQ2 shows an effect) or a MICCAI data-centric or uncertainty workshop; MIDL 2027; NeurIPS 2027 Datasets & Benchmarks; journals *Medical Image Analysis* or *Radiology: Artificial Intelligence* (with a radiologist co-author). Deadlines [U].
- Effort: about 8–12 weeks for two students (detector + validation 3 weeks; corpus scanning 2–3 weeks; effect study 2–3 weeks; writing 2 weeks) [I].

---

### 4.2 Proposal B (rank 2): Conformal referral that stays valid for patients, classes and failed segmentations

**Idea and research question.** In a seg→cls cascade, can conformal referral keep its coverage (a) for every class, (b) at patient level, and (c) on slices where segmentation failed or the image is shifted? The proposed means: calibrate conditionally on the team's own segmentation-failure detector (`ens:disagree`, AUROC 0.899) and respect patient clustering.

**Why it is new.**
- Queries: "conformal prediction clustered data patients multiple slices exchangeability hierarchical medical imaging"; "conformal prediction cascaded pipeline segmentation then classification upstream segmentation quality conditional coverage Mondrian".
- Closest works:
  - Dunn et al. (JASA 2023): two-layer hierarchical CP, demonstrated on a sleep study, not on imaging [V].
  - Nguyen et al. 2026: slice-level CP and deferral on Figshare, not conditioned on segmentation quality, not patient-clustered [V team's novelty recheck].
  - Breast-ultrasound device-conditional CP (IOP 2026): notes patient clustering [search snippet, U].
- CP conditioned on **upstream segmentation quality** in an imaging cascade was not found [I]. Novelty is moderate: the components are known, and the combination and the cascade framing are new.

**Why it matters.** Referral is what a deployed system would use. The team's own results show its two practical failures:
- coverage for meningioma of 0.75–0.78 at α = 0.1 [V EXP-006, EXP-014];
- collapse under shift: router coverage 0.40 at noise severity 3, 0.34 at blur severity 3 [V EXP-014 (b)].

A method that tells a clinician "this answer set is valid *even though the segmentation looks wrong*" turns the router research's best by-product (the failure detector) into a useful component.

**Connection to the team's work.** Everything needed is stored: per-slice calibrated probabilities for crop, full and average (EXP-006/014), the `ens:disagree` scores (EXP-005), the 13 shift conditions (EXP-008) and the 733 external images (EXP-012). Most of the study is CPU post-hoc, like EXP-014.

**Method and experimental design**
- **Scores:** LAC (current), APS, RAPS on the averaged classifier.
- **Calibration variants:**
  1. marginal (current baseline);
  2. class-conditional Mondrian;
  3. Mondrian on `ens:disagree` tertiles;
  4. class × disagreement;
  5. patient-clustered calibration (Dunn et al. CDF pooling and repeated subsampling; one score per patient per subsample);
  6. localised / weighted CP with disagreement and an image-quality proxy as covariates, for shift.
- **Evaluation:**
  - worst-group coverage gap (classes, disagreement bins, patients);
  - mean set size;
  - referral rate;
  - accuracy on answered slices;
  - all under clean data, each of the 13 shifts, and the 733 external images.
  - Patient-cluster bootstrap CIs; a pre-registered primary metric (worst-group coverage gap at α = 0.1).
- **Success:** worst-group coverage within 2–3 points of the target in distribution, with a referral increase of ≤ 5 points over marginal LAC; under shift, a smaller coverage loss than marginal CP at an equal referral budget [I, thresholds to be fixed before running].
- **Failure is informative:** if no variant holds coverage under shift, this quantifies the limit of post-hoc CP in cascades and motivates test-time recalibration.

**Data, models, compute.** Existing outputs only; CPU; a few hours of runtime. Optional: new shift types (motion, bias field) with new GPU inference (≈ 1–2 h, per the EXP-008 cost [I]).

**Risks.**
- Small calibration bins: a validation fold has about 600 slices [I, 3,064/5]. Meningioma × high-disagreement bins may hold only tens of slices, which gives wide quantiles. Mitigation: pool folds for calibration with nested resampling, or use fewer bins.
- Patient-level CP needs a defined patient-level target (majority set, or a union of sets).

**Publication and effort.** UNSURE workshop at MICCAI 2027 (uncertainty), or a short paper at MIDL; it could also be a strong final chapter section. About 3–5 weeks [I].

---

### 4.3 Proposal C (rank 3 now, potentially rank 1 long term): A provenance-certified clinical test cohort with a reader study

**Idea and research question.**
- Build a small, independent, **multi-class** T1-CE cohort from one or two Turkish hospitals through the supervisor. It would contain glioma, meningioma and pituitary adenoma from the *same* sites, plus "other" lesions (metastasis, lymphoma, abscess, other sellar or parasellar masses) and normal scans.
- Certify its independence: a transformation-invariant duplicate check against all known public sets, and an exposure check against FM corpora (reuses A).
- Use it to answer: (1) How do public-benchmark-trained models perform (the team's averaged system plus released public checkpoints)? (2) Does conformal referral help radiologists in a reader study (with vs without AI and referral flags)?

**Why it is new.**
- Queries: "new multi-center brain tumor MRI dataset 2026 glioma meningioma pituitary patient IDs …"; "open-set brain tumor classification MRI unknown tumor types metastasis lymphoma OOD 2026".
- No public cohort with all three classes from the same sites and with patient IDs was found. Public "new" sets turn out to be copies (BDNeuro) or lack patient IDs (Mendeley sets) [V for BDNeuro; search snippets for the others]. Open-set evaluation with real unseen tumour types (lymphoma, etc.) was not found [I].

**Why it matters.** It removes the source-label confound that makes public multi-source evaluations unreliable (Vangala; Asare's source prediction at 82–86 %) [V]. It is also the only way to measure the clinically relevant question (performance on the real differential diagnosis). The reader study would provide human-AI evidence, which the field lacks for this task [I].

**Connection.** It reuses the full pipeline, the demo app (it could serve as the reader-study interface), the conformal referral (B) and the matcher (A).

**Method.**
- Retrospective consecutive sampling (e.g. 2018–2025), pre-operative T1-CE with histopathology as the reference standard; slice selection protocol defined *before* looking at model outputs.
- Two radiologists draw masks on the selected slices.
- Analyses:
  - patient-level and slice-level balanced accuracy with CIs;
  - open-set AUROC for "other" lesions (MSP, energy, ensemble disagreement, CP set size);
  - reader study: crossover design, 3+ readers, washout ≥ 4 weeks; primary endpoint reader balanced accuracy; secondary endpoints time and confidence.
- Report according to CLAIM 2024 [V team's Phase 4 cites CLAIM].

**Data, models, compute.** Ethics approval (months [U]); 200–500 patients [I]; 3–5 radiologists; de-identification (DICOM scrubbing); storage of about 10–50 GB [I]. Release under a data-use agreement if the hospital allows; otherwise release only the evaluation protocol.

**Risks.** Ethics delays; small numbers of pituitary or "other" cases; radiologist time. Negative result: still the first honest independent estimate for the field's most-used benchmark task.

**Publication and effort.** A dataset paper in *Scientific Data*, plus a clinical evaluation in *Radiology: AI*, *European Radiology* or *Neuroradiology*. Effort 6–12 months; beyond the thesis timeline, but a natural co-publication with the supervisor [I].

---

### 4.4 Proposal D (rank 4): The "mirror test". Screen claimed-original clinical image datasets across modalities for transformed copies of canonical public sets

**Idea.** BDNeuro was presented as new clinical data, yet about 77 % of its tumour images are direct or mirrored copies of Figshare [V EXP-012]. Is this pattern common? Systematically screen recently published "new" 2D clinical datasets on Mendeley Data, in *Data in Brief* and on Kaggle against the canonical public sets of their modality:
- brain MRI: Figshare, SARTAJ, Br35H;
- chest X-ray: the pediatric pneumonia set, NIH ChestX-ray14, …;
- dermoscopy: ISIC/HAM10000;
- breast ultrasound: BUSI;
- retina: APTOS/EyePACS.

Use the dihedral-, crop- and rescale-invariant matcher from A, and build a provenance graph.

**Why it is new.**
- Queries: "recycled medical imaging datasets Mendeley Kaggle new dataset contains copies … flipped rotated duplicates survey across modalities"; "newly published clinical image dataset found to contain copies of existing public dataset Data in Brief Mendeley …".
- Copycats studies re-uploads and governance on platforms [V]. Kirchhoff covers 3D collections [V]. Asare and Farhan cover brain-tumour sets only [V]. A cross-modality screen of *claimed-original* 2D data papers, with transformation-invariant matching, was not found [I].

**Why it matters.** "External validation" on a recycled dataset is internal validation in disguise. EXP-012 shows the size of the effect: balanced accuracy 0.931 → 0.845 (crop32) once mirrored copies are removed [V]. Journals and repositories could adopt the screen at submission.

**Connection.** The same tool as A. The team already has one fully documented case study (BDNeuro, traced to 229 of 233 patients) [V].

**Method.**
- Sampling frame: datasets published 2022–2026 that claim original clinical acquisition, chosen by keyword queries with a pre-registered list.
- Screening: per-dataset prevalence of copies by transform type.
- Impact: for each contaminated dataset, find papers that used it as an external test and estimate how much their claims depend on it.
- Ethics: COPE-style contact with dataset authors before publication; report facts with evidence images.

**Data and compute.** Downloads of perhaps 50–200 GB in total [I]; CPU-dominated; GPU for embeddings.

**Risks.** Legal or reputational sensitivity; datasets withdrawn mid-study; the Farhan manuscript may publish part of the brain section first. Negative result ("rare outside brain MRI") is still informative.

**Publication and effort.** NeurIPS 2027 Datasets & Benchmarks, *Patterns*, *Scientific Data* (comment), or a *Lancet Digital Health* correspondence. Effort 6–10 weeks [I].

---

### 4.5 Proposal E (rank 5): "Where vs what". Location- and plane-stratified hard-case evaluation

**Idea and research question.** The 3-class Figshare task can be partly solved from where the tumour is (sella → pituitary; dural, extra-axial → meningioma; intra-axial → glioma). That is clinically legitimate, unlike skull outline or imaging plane. The questions: how do models perform on **location-ambiguous** cases (sellar or parasellar meningioma vs pituitary adenoma; extra-axial-looking glioma)? And is the imaging plane used as a shortcut?

**Why it is narrowed (novelty check).**
- Queries: Figshare plane shortcut; tumour occlusion / "tumor removed" counterfactual; mask shape-and-location-only classification; "context only / tumor-free / lesion removed retrained …"; parasellar meningioma vs pituitary hard cases.
- The general shortcut question is largely covered:
  - the Farhan repository (tumour reliance ρ = 0.35; head outline up to 58 %; tumour transplantation; ROI restriction) [V repository];
  - Asare (background and brain removal) [V];
  - an unreviewed one-fold GitHub ablation (tumour hidden, retrained: 0.897 vs 0.916 full) [V repository].
- **Not found:** plane-stratified analysis, or a location-stratified hard-case subset with radiologist labels.

**A quick read-only check I ran [V, my own check, not a logged experiment].** A gradient-boosting model on the tumour bounding-box coordinates only (from `metadata.csv`; the team's patient-disjoint folds; no image pixels) reaches pooled balanced accuracy **0.601** (centroid only: 0.558; chance 0.333). Per-class recall: meningioma 0.26, glioma 0.74, pituitary 0.80. Script: `C:\Users\shawa\AppData\Local\Temp\claude\80be603f624bee99\b06c6664-3c05-46cb-bfa9-1ffeb83dd588\scratchpad\loc_only.py`.
- Reading [I]: 2D coordinates mixed across three planes carry some signal but far from the models' 0.94. This is consistent with Farhan's finding that skull and slice context (not just position) carries most of the tumour-independent signal.
- Plane labels are needed. They could come from BRISC's per-image plane labels via the team's matcher, if BRISC contains Figshare images [I], or from about 3 hours of manual labelling [I].

**Connection.** The EXP-010 attribution split (crop 70 % on tumour plus border vs full 22 %) and the noted sellar-meningioma failure [V]; GT masks; trained models; the averaging system.

**Method.**
- Label the plane for all 3,064 slices.
- A radiologist labels anatomical compartments for about 300 slices (sellar, parasellar, convexity, intraventricular, deep).
- Report:
  - plane-only and plane+location classifiers;
  - per-stratum balanced accuracy for crop, full and average;
  - accuracy on a location-matched hard subset;
  - performance under plane-balanced resampling.
- Compare with Farhan's ρ metric for continuity.

**Compute.** CPU plus existing outputs; at most a few GPU hours for retrained plane-only CNNs.

**Risks.** The hard subset may be tiny (tens of slices) and give wide CIs. The novelty margin is thin if Farhan's paper adds plane analysis.

**Publication and effort.** A workshop paper or a short journal article; a strong thesis "limitations and validity" section. 3–4 weeks plus about 10 hours of radiologist time [I].

---

## 5. Honest ranking and final recommendation

| Rank | Proposal | Novelty | Field value | Fit with team assets | Cost / risk | Best venue |
|---|---|---|---|---|---|---|
| 1 | **A. Upstream leakage into FM corpora** | High (not found) | High | Very high (matcher, PIDs, clean set, MedSAM code) | Medium; storage for large corpora | MICCAI / MIDL / NeurIPS D&B / MedIA |
| 2 | B. Clustered, segmentation-aware conformal referral | Moderate | Medium | Very high (all outputs stored) | Low | UNSURE@MICCAI, MIDL short |
| 3 | C. Provenance-certified clinical cohort + reader study | High as a resource | **Highest long term** | High | High (ethics, radiologists, months) | Sci Data + Radiology: AI |
| 4 | D. Cross-modality "mirror test" of claimed-original datasets | Moderate–high | High | High (same tool as A) | Medium; ethically sensitive | NeurIPS D&B / Patterns |
| 5 | E. Where vs what (plane/location hard cases) | Low–moderate (narrowed by Farhan) | Medium | High | Low | Workshop / thesis section |

**Final recommendation [I]:**
1. **Main contribution: A.** It is the only candidate that is clearly new, builds on something the team does better than the 2026 competitors (mirror-aware matching plus patient traceability), and gives a publishable result whether the answer is yes or no. Start with the cheapest decisive step: PMC-OA (22 GB) vs Figshare + BDNeuro + BRISC, with the synthetic injected-copy suite to validate the detector. That alone answers "is there any exposure?" in about 3–4 weeks.
2. **Quick companion within the thesis timeline: B.** It is CPU-only on stored outputs, fixes the two weaknesses the thesis already reports (meningioma coverage and shift), and gives the router's best by-product a new use.
3. **Supervisor-level, long-term: C.** It is the most valuable for the field, but only if the supervisor can secure a hospital partner and ethics approval. Tool A gives it the independence certificate.
4. D and E are good follow-ups; D shares A's tooling and can be spun out once the matcher is validated.

**Immediate actions independent of the choice:**
- (i) Cite and position against the Farhan repository/manuscript in the thesis (ROI restriction with context margin, tumour reliance, BDNeuro and Mendeley duplicates). It overlaps crop32, EXP-004 and the BDNeuro audit.
- (ii) Cite Asare as already planned.
- (iii) Optionally add one sentence to the EXP-011 discussion: whether Figshare is in MedSAM's training data is unknown [U].

---

## 6. References (with links; "opened" = I opened the page in this session)

| # | Reference | Link | Status |
|---|---|---|---|
| 1 | Asare A. Benchmarking CNNs, Vision Transformers, and Foundation Models for Explainable Brain Tumor MRI Classification … arXiv 2611.11793, Nov 2026 | https://arxiv.org/abs/2611.11793 (HTML: https://arxiv.org/html/2611.11793) | opened (abstract + HTML sections; the last 63k characters not read) |
| 2 | Vangala BP et al. Scores That Hold, Benchmarks That Leak … arXiv 2610.00421, Sep 2026 | https://arxiv.org/abs/2610.00421 | opened (abstract) |
| 3 | Farhan (GitHub). Reducing tumor-independent shortcut learning in brain tumor MRI classification; manuscript submitted to J. Neurosci. Methods, 2026 | https://github.com/Farhan191091/Reducing-tumor-independent-shortcut- | opened (README); not peer-reviewed |
| 4 | Amirhossein2003-4 (GitHub). brain-tumor-classification (tumour-hidden / tumour-only ablation, 1 fold) | https://github.com/Amirhossein2003-4/brain-tumor-classification | opened; unreviewed |
| 5 | Basak R. Mitigating Shortcut Learning in Brain Tumour MRI Classification. Zenodo, Aug 2026, doi 10.5281/zenodo.21903347 | https://zenodo.org/records/21903347 | opened; preprint |
| 6 | Xu BC, Wu L, Ryu A. Measuring Pretraining Contamination in Public Medical Vision-Language Benchmarks. arXiv 2606.10066 | https://arxiv.org/abs/2606.10066 | opened (abstract); corpus size (1.85 M figures, 22 GB) from a search snippet of the HTML |
| 7 | Kirchhoff Y et al. Dataset Collections: Challenges of Large-Scale Data Aggregation in 3D Medical Image Datasets. arXiv 2611.10144 (NeurIPS 2026 E&D) | https://arxiv.org/abs/2611.10144 | opened (abstract) |
| 8 | Jiménez-Sánchez A et al. Copycats: the many lives of a publicly available medical imaging dataset. NeurIPS 2024 D&B; arXiv 2402.06353 | https://arxiv.org/abs/2402.06353 | opened (abstract) |
| 9 | Luu MSK, Tuchinov BN. Dataset-Specific Encoding of Image Content Underlies Cross-Dataset Failure in Brain MRI Foundation Models. arXiv 2610.13027 | https://arxiv.org/html/2610.13027v1 | opened |
| 10 | Pang J et al. How Much MRI Preprocessing Is Enough? arXiv 2606.08164 | https://arxiv.org/abs/2606.08164 | opened (abstract) |
| 11 | Phuntsho K et al. Adaptation of Foundation Models in Medical Image Analysis … arXiv 2603.14271 | https://arxiv.org/abs/2603.14271 | opened (abstract only; the leakage statements quoted by search were not visible there, so they are not used) |
| 12 | Ma J et al. Segment anything in medical images (MedSAM). Nat Commun 2024; doi 10.1038/s41467-024-44824-z | https://pmc.ncbi.nlm.nih.gov/articles/PMC10803759/ | opened (main text; supplementary not opened) |
| 13 | Ye J et al. SA-Med2D-20M Dataset. arXiv 2311.11969 | https://arxiv.org/html/2311.11969 | opened (appendix table searched) |
| 14 | Truong T, Khun Jush F, Lenga M. Benchmarking Pretrained Vision Embeddings for Near- and Duplicate Detection in Medical Images. ISBI 2024; arXiv 2312.07273 | https://arxiv.org/abs/2312.07273 | opened (abstract) |
| 15 | Dunn R, Wasserman L, Ramdas A. Distribution-Free Prediction Sets for Two-Layer Hierarchical Models. JASA 2023; arXiv 1809.07441 | https://arxiv.org/abs/1809.07441 | opened (abstract) |
| 16 | Diaz-Rincon R et al. CASCADE Conformal Prediction … arXiv 2605.20468 | https://arxiv.org/abs/2605.20468 | opened (abstract) |
| 17 | Fateh A et al. BRISC: Annotated Dataset for Brain Tumor Segmentation and Classification. Sci Data 13, 361 (2026); arXiv 2506.14318 | https://arxiv.org/abs/2506.14318 | opened (abstract) |
| 18 | Do Synthetic Brain MRIs Reliably Improve Tumour Classification? A StyleGAN2-ADA Class-Plane Augmentation Study on BRISC 2025. arXiv 2605.23094 | https://arxiv.org/abs/2605.23094 | opened (abstract) |
| 19 | Tamil Priya D, Jagadeesan S. Classifier gating for brain tumor segmentation in MRI. Front Neurol 17 (2026); doi 10.3389/fneur.2026.1942005 | https://www.frontiersin.org/journals/neurology/articles/10.3389/fneur.2026.1942005/full | opened |
| 20 | Naser Moghadasi M, Ghaderi F. A Later Test Set Is Not a New Domain … arXiv 2609.10357 (time series; analogy only) | https://arxiv.org/abs/2609.10357 | opened (abstract) |
| 21 | Nguyen et al. Uncertainty-Aware Brain-Tumor Type Classification From MRI … IEEE Access 2026; doi 10.1109/ACCESS.2026.3729887 | https://doi.org/10.1109/ACCESS.2026.3729887 | verified in the team's files (`references.bib`, novelty recheck); not reopened by me |
| 22 | Sharma 2026. Monte Carlo Dropout Uncertainty … Brain Tumor MRI Triage. arXiv 2607.16317 | https://arxiv.org/abs/2607.16317 | verified in the team's files; not reopened |
| 23 | Hira et al. BDNeuro-MRI, Mendeley Data, doi 10.17632/zwr4ntf94j.7 | https://data.mendeley.com/datasets/zwr4ntf94j/7 | verified in the team's files; not reopened |
| 24 | Cheng J. Brain tumor dataset. figshare, doi 10.6084/m9.figshare.1512427 | https://figshare.com/articles/dataset/brain_tumor_dataset/1512427 | verified in the team's files; not reopened |
| 25 | Li X, Oluwadare S. Duplicate- and Patient-Overlap Leakage in Brain MRI Tumor Classification. arXiv 2611.28161 | https://arxiv.org/abs/2611.28161 | **[UNVERIFIED]**: search-result abstract only |
| 26 | Pandit et al. Mapping Pituitary Neuroendocrine Tumors: An Annotated MRI Dataset … Sci Data 2025; doi 10.1038/s41597-024-04218-8 | https://doi.org/10.1038/s41597-024-04218-8 | **[UNVERIFIED]**: page blocked (redirect / captcha) |
| 27 | Meningioma-SEG-CLASS (TCIA) | https://wiki.cancerimagingarchive.net/x/mQawC | **[UNVERIFIED]**: search snippet only |
| 28 | MOTUM multi-centre brain tumour MRI dataset | https://www.ncbi.nlm.nih.gov/pmc/articles/PMC11255278/ | **[UNVERIFIED]**: search snippet only |
| 29 | MedTrinity-25M. arXiv 2408.02900 | https://arxiv.org/abs/2408.02900 | **[UNVERIFIED]**: search snippet only |
| 30 | BiomedParseData (Hugging Face) | https://huggingface.co/datasets/microsoft/BiomedParseData | **[UNVERIFIED]**: search snippet only |
| 31 | Performance of GPT-5 in Brain Tumor MRI Reasoning. arXiv 2508.10865 | https://arxiv.org/abs/2508.10865 | **[UNVERIFIED]**: search snippet only |
| 32 | Systematic review, Diagnostics 16(17):2806 (2026), brain-tumour segmentation and grading | https://www.mdpi.com/2075-4418/16/17/2806 | **[UNVERIFIED]**: search snippet only |
| 33 | "Data Leakage and Unverified Provenance in Public Brain Tumor MRI Datasets: A Systematic Audit" (PubMed 42977830) | https://pubmed.ncbi.nlm.nih.gov/42977830/ | **[UNVERIFIED]**: page blocked (cookie wall); title from a search snippet |
| 34 | Yagis E et al. Effect of data leakage in brain MRI classification using 2D CNNs. Sci Rep 2021; doi 10.1038/s41598-021-01681-w | https://doi.org/10.1038/s41598-021-01681-w | verified in the team's files; not reopened |

---

## 7. Follow-up check by the main session (2026-12-05)
The Farhan repository README was opened again (https://github.com/Farhan191091/Reducing-tumor-independent-shortcut-, HTTP 200). Confirmed there [V]:
- Authors: Farhan Shahriar, Raufu Umme Rhidi, Ferdaus Anam Jibon, Obaidul Haque (IUBAT). "Manuscript submitted to Journal of Neuroscience Methods (2026)". No arXiv or DOI link.
- Figshare with "5 patient level folds" plus a held-out test of 35 patients.
- ROI-m: "the classifier sees only a square window with context margin m (0.2, 0.6 or 1.5)"; it abstains when no tumour is found. Reported: BraTS AUC up to 0.971; cost "2 to 5 points of cross validation macro F1". No balanced accuracy per ROI model is given.
- Baseline tumour reliance ρ = 0.35 ("about two thirds of above chance accuracy survives hiding the tumor"); head outline alone "up to 58 %" balanced accuracy.
- External: BraTS 2023, BDNeuro v8 and Mendeley "after near duplicate screening (227 and 1,108 images)"; "47% to 100% of images ... were near duplicates of Figshare".
- **Mirrored or flipped copies are not mentioned.** Our EXP-012 B / EXP-015 finding is therefore not covered by this README.
Not verified: reference 33 (PubMed 42977830, "Data Leakage and Unverified Provenance in Public Brain Tumor MRI Datasets") was blocked for the agent. It must be opened before any novelty claim for proposal A or D.
The bbox-only check in §4.5 (0.601) is a read-only agent check, not a logged experiment [I].
