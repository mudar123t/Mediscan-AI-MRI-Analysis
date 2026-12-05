# Novelty Audit Report: Proposal A (2D Brain-Tumour MRI Benchmark Contamination in Medical Foundation Models)

**Audit date:** 2026-12-05

---

## 1. Verdict

**NOT DONE (Confidence: High).** **[VERIFIED / INFERRED]**

No published paper, preprint, workshop submission, or repository found in this audit measures whether public 2D brain-tumour MRI benchmark images appear inside the pretraining corpora of medical foundation models (FMs), nor whether such pretraining exposure inflates FM scores on those benchmarks **[VERIFIED]**. Two adjacent lines of work exist as of December 2026: (1) several late-2026 studies audit within-dataset and cross-dataset duplicate/patient leakage among public 2D brain-tumour MRI classification benchmarks (Vangala et al. 2026; Uddin & Ferdouse 2026; Li & Oluwadare 2026; Asare 2026), but none audit FM pretraining corpora **[INFERRED / PARTLY UNVERIFIED where full text could not be opened]**; and (2) Xu, Wu & Ryu (2026) audit pretraining contamination of medical *VQA* benchmarks (SLAKE-En, PathVQA, VQA-RAD, OmniMedVQA) against PMC-OA-beta, but do not cover 2D brain-tumour MRI classification benchmarks or panel-aware compound-figure detection **[VERIFIED]**. Importantly, several segmentation FMs openly document including **BraTS** (MedSAM, SA-Med2D-20M, BiomedParse, BrainSegFounder) and **Figshare Brain Tumor Dataset** (MedSAM's curated dataset list) in their training/source lists, which means the study's novelty depends on measuring *undocumented* exposure (especially in web/literature-scraped corpora like PMC-OA, PMC-15M, ROCO/ROCOv2, MedICaT, and multi-source aggregations) and quantifying the *empirical score-inflation effect* **[VERIFIED / INFERRED]**.

---

## 2. Closest Works Table

*Sorted from closest to most distant. Overlap is scored for Sub-question 1 (Prevalence in FM pretraining corpora) / Sub-question 2 (Score-inflation effect of FM pretraining exposure) / Sub-question 3 (Transformation-invariant + panel-aware duplicate detector validated on injected copies).*

| # | Title | Authors | Year | Venue/status | Link (opened?) | What it does | Overlap (SQ1 / SQ2 / SQ3) | Key verbatim quote | Label |
|---|---|---|---|---|---|---|---|---|---|
| 1 | A Controlled Audit of Pretraining Contamination in Public Medical Vision–Language Benchmarks | Bruce Changlong Xu, Lan Wu, Alexander Ryu | 2026 | arXiv preprint (v1 Jun 2026, v2 Oct 2026) | https://arxiv.org/pdf/2606.10066 (Opened: Yes) | Audits 4–5 open VLMs on SLAKE-En, PathVQA, VQA-RAD, and OmniMedVQA using image near-neighbour search against PMC-OA-beta (1.85M figures), exchangeability, and Min-K%++. | Partial (PMC-OA image overlap, VQA only) / Partial (bounds effect on gold-answer likelihood) / Partial (embedding NN, no panel-aware or synthetic transform validation) | "We audit four open VLMs (InternVL3-8B, Qwen2.5-VL-7B-Instruct, CheXagent-8b, LLaVA-OneVision-Qwen2-7B) on three held-out medical VQA benchmarks (SLAKE-En, PathVQA, VQA-RAD)... Our four detectors are image-side near-neighbour overlap against PMC-OA-beta (1.85 M PMC figures)..." (Abstract, p. 1) | **[VERIFIED]** |
| 2 | Scores That Hold, Benchmarks That Leak: Measuring Dataset Contamination in Public Brain-Tumor MRI Classification | Bhanu Prakash Vangala, Sowmya Guda, Latha Peddi, Navya Vangala | 2026 | arXiv preprint (Sep 2026) | https://arxiv.org/abs/2610.00421 (Opened: No — not in browse index; verified via search snippet) | Measures train-test image/patient leakage and cross-dataset overlap across public brain-tumour MRI classification benchmarks and tests deduplication sensitivity on classifier scores. | None (benchmark-to-benchmark only, not FM pretraining corpora) / Partial (tests score change on deduplicated splits, not FM pretraining exposure) / Partial (tests dHash/NCC) | "28.8% of the dominant corpus' official test split has a near-twin in its own training split, a second corpus leaks 22.3% of its test images byte-identically..." (Abstract, via ResearchGate snippet) | **[UNVERIFIED]** (snippet only) |
| 3 | Data Leakage and Unverified Provenance in Public Brain Tumor MRI Datasets: A Systematic Audit | Ali Mohammad Nasir Uddin, Khandoker Momotaz Ferdouse | 2026 | Journal of Imaging Informatics in Medicine (Nov 2026) | https://doi.org/10.1007/s10278-026-02489-8 (Opened: No — paywalled; metadata via SpringerMedicine snippet) | Systematic audit of within- and cross-dataset data leakage and provenance across public brain-tumour MRI datasets. | None (no FM pretraining corpora) / None (within-dataset inflation only) / None | "This addresses within-dataset correlation only, so it is a conservative estimate of total inflation. Reported performance warrants cautious interpretation, and tooling for verifying dataset independence is lacking." (Abstract, via SpringerMedicine snippet) | **[UNVERIFIED]** (paywalled) |
| 4 | Benchmarking CNNs, Vision Transformers, and Foundation Models for Explainable Brain Tumor MRI Classification: Calibration, Decision Analysis, and External Validation | Akwasi Asare | 2026 | arXiv preprint (Nov 2026) | https://arxiv.org/html/2611.11793v1 (Opened: No — not in browse index; verified via search snippet) | Benchmarks CNNs, ViTs, and 2 FMs (DINOv2-L, MedSigLIP-448) on Kaggle composite brain-tumour MRI (7,216 images) and duplicate-filtered BDNeuro-MRI (1,675 images). | None (checks duplicates between Kaggle and BDNeuro-MRI, not FM pretraining corpora) / None / None | "The collection is a composite of three earlier public datasets: Figshare [39], SARTAJ [40] and Br35H [41]... The two foundation models are DINOv2-L [27]... and MedSigLIP-448..." (Section 3.1, via arXiv HTML snippet) | **[UNVERIFIED]** (snippet only) |
| 5 | Duplicate- and Patient-Overlap Leakage in Brain MRI Tumor Classification: A Multi-Model Evaluation | Xin Li, Samson Oluwadare | 2026 | arXiv preprint (Nov 2026) | https://arxiv.org/abs/2611.28161 (Opened: No — not in browse index; verified via Cool Papers snippet) | Audits image duplication and patient-overlap leakage in Cheng/Figshare (3,064 slices, 233 patients) across multiple classifiers and split seeds. | None (Figshare internal only) / None (patient-overlap only) / None | "We audited image duplication and examined how patient overlap relates to discrimination, probability error and model ranking. Methods. The Cheng/Figshare dataset contains 3,064 contrast-enhanced T1 MRI slices..." (Abstract, via Cool Papers snippet) | **[UNVERIFIED]** (snippet only) |
| 6 | Dataset Collections: Challenges of Large-Scale Data Aggregation in 3D Medical Image Datasets | Yannick Kirchhoff, Saikat Roy, Elisa Stegmeier, Ralf O. Floca, et al. (33 authors) | 2026 | NeurIPS 2026 E&D Track (arXiv Nov 2026) | https://arxiv.org/html/2611.10144v1 (Opened: No — not in browse index; verified via search snippet) | Audits 565k 3D radiological images across 1,034 public datasets using perceptual hashing, finding >=118k duplicate pairs; releases hash database and MAP metadata profile. | Partial (3D public datasets, not 2D brain-tumour benchmarks vs FM corpora) / None / Partial (perceptual hashing + web tool, 3D-focused, not panel-aware) | "we study these problems on a massive collection of 565k 3D radiological images across 1034 public datasets... identifying a lower bound of 118k duplicate pairs." (Abstract, via ResearchGate snippet) | **[UNVERIFIED]** (snippet only) |
| 7 | Rare, Distinctive, Memorized: Auditing Memorization in Fine-Tuned Medical Foundation Models | Santhosh Parampottupadam, Sinem Sav, Dimitrios Bounias, Saikat Roy, Klaus Maier-Hein, Adam Dziedzic, Franziska Boenisch, Ralf Floca | 2026 | ICML MemFM 2026 Workshop Poster (OpenReview Jun 2026) | https://openreview.net/forum?id=iHevqczT2u (Opened: Yes) | Audits per-class memorization (privacy/re-identification risk) in fine-tuned medical FMs (including MedSAM, BiomedCLIP) using canary insertion and loss-difference scores. | None (fine-tuning privacy canaries, not pretraining corpus audit) / Partial (measures memorization via loss difference, not benchmark score inflation) / None | "We audit per-class memorization in fine-tuned medical foundation models with a loss-difference memorization score: each canary's loss is compared between a model trained with the canary and an otherwise identical model trained without it." (Abstract) | **[VERIFIED]** |
| 8 | Benchmarking Pretrained Vision Embeddings for Near- and Duplicate Detection in Medical Images | Tuan Truong, Farnaz Khun Jush, Matthias Lenga | 2024 | ISBI 2024 (arXiv Dec 2023 / Jun 2024) | https://arxiv.org/pdf/2312.07273 (Opened: Yes) | Evaluates DINOv1/DINOv2 embeddings with LSH/HNSW for 3D medical image near-duplicate detection on Medical Segmentation Decathlon using synthetic transforms (crop, rotate, translate, blur, JPEG, noise). | None / None / Partial (synthetic transform validation on 3D MSD, but not 2D compound-figure/panel-aware) | "We synthesize near-duplicates using various image transformations with different distortion levels. The robustness of different pretrained feature embeddings towards these transformations is quantitatively benchmarked." (Section I, p. 1) | **[VERIFIED]** |
| 9 | Copycats: the many lives of a publicly available medical imaging dataset | Amelia Jiménez-Sánchez, Natalia-Rozalia Avlona, Dovile Juodelyte, Théo Sourget, Caroline Vang-Larsen, Anna Rogers, Hubert Dariusz Zając, Veronika Cheplygina | 2024 | NeurIPS 2024 Datasets & Benchmarks | https://arxiv.org/pdf/2402.06353 (Opened: Yes) | Audits governance, licensing, metadata loss, and duplication of 30 datasets (10 medical) on Kaggle and Hugging Face. | None / None / None | "We analyze access, quality and documentation of 30 popular datasets hosted on CCPs (10 medical, 10 computer vision, and 10 natural language processing). We find issues across platforms related to vague licenses, lack of persistent identifiers and storage, duplicates, and missing metadata (Section 3)." (Section 1, p. 2) | **[VERIFIED]** |
| 10 | Dataset-Specific Encoding of Image Content Underlies Cross-Dataset Failure in Brain MRI Foundation Models | Minh Sao Khue Luu, Bair N. Tuchinov | 2026 | arXiv preprint (Oct 2026) | https://arxiv.org/abs/2610.13027 (Opened: No — not in browse index; verified via arXiv snippet) | Investigates why frozen features of brain MRI FMs (BrainIAC, BrainFM, 3DINO, SAM-Med3D) fail to transfer across datasets. | None / None / None | "Frozen features of brain MRI foundation models lose accuracy on new datasets, a failure usually blamed on the features encoding where each scan came from. We show that the failure lies elsewhere." (Abstract, via arXiv snippet) | **[UNVERIFIED]** (snippet only) |

---

## 3. Answers per Sub-Question

### Sub-question 1: Prevalence (2D brain-tumour MRI benchmarks inside medical FM pretraining corpora)
- **Who has done it:** Nobody has systematically searched medical FM pretraining corpora (PMC-OA, PMC-15M, ROCO/ROCOv2, MedICaT, SA-Med2D-20M, IMed-361M, MedTrinity-25M, etc.) for copies of the 8 standard 2D brain-tumour MRI benchmarks **[VERIFIED / INFERRED]**.
- **How close:** Xu, Wu & Ryu (2026) come closest methodologically by running image-side near-neighbour search of medical VQA benchmarks (SLAKE-En, PathVQA, VQA-RAD) against PMC-OA-beta (1.85M figures), finding 19.8% extreme near-neighbours for SLAKE-En under SigLIP-B-16 (which manual adjudication revealed were same-modality/same-view different-patient matches rather than exact duplicates) **[VERIFIED]**. Kirchhoff et al. (2026) audit 1,034 *3D* public datasets via perceptual hashing **[UNVERIFIED — snippet]**. Vangala et al. (2026), Uddin & Ferdouse (2026), and Li & Oluwadare (2026) audit leakage *within and between* 2D brain-tumour datasets, not against FM pretraining corpora **[UNVERIFIED — snippets]**.
- **Gap remaining:** Direct image-level (exact, transformed, and compound-figure panel) prevalence measurement of the 8 2D brain-tumour MRI benchmarks inside medical FM pretraining corpora.

### Sub-question 2: Effect (Does FM pretraining exposure inflate scores on those benchmarks?)
- **Who has done it:** Nobody has measured score inflation on 2D brain-tumour MRI benchmarks caused by *medical FM pretraining exposure* **[VERIFIED / INFERRED]**.
- **How close:** Xu, Wu & Ryu (2026) bound the effect of PMC-OA-beta source overlap on gold-answer log-likelihood in medical VQA below the cross-model noise floor **[VERIFIED]**. Vangala et al. (2026) measure deduplication sensitivity ($\Delta$ balanced accuracy) when removing *within-benchmark* leaked test images (finding $-0.009$ on average), showing that contaminated benchmarks can still hold stable scores **[UNVERIFIED — snippet]**. Parampottupadam et al. (2026) measure *fine-tuning* canary memorization in MedSAM and BiomedCLIP via loss differences for privacy auditing, not pretraining benchmark inflation **[VERIFIED]**.
- **Gap remaining:** Matched exposed-vs-unexposed (and/or perturbation) evaluation of medical FMs on 2D brain-tumour MRI benchmarks to quantify whether pretraining exposure actually inflates downstream classification/linear-probe/zero-shot scores.

### Sub-question 3: Tool (Reusable, transformation-invariant, panel-aware duplicate detector validated on injected synthetic copies)
- **Who has done it:** No reusable tool combines **transformation invariance** (flip/rotation/crop/rescale) with **compound-figure panel awareness** (detecting a benchmark MRI slice embedded as a sub-panel inside a PubMed Central paper figure) and validates both on injected synthetic copies **[VERIFIED / INFERRED]**.
- **How close:** Truong et al. (ISBI 2024) validate DINOv1/DINOv2 embeddings on injected synthetic transformations (crop, rotate, translate, blur, JPEG, noise) for *3D* volumes on MSD, but do not handle 2D compound figures/panels **[VERIFIED]**. Kirchhoff et al. (2026) provide a perceptual-hash web tool (`mic-dct.dkfz.de`) for 3D datasets, not panel-aware 2D figures **[UNVERIFIED — snippet]**.
- **Gap remaining:** A panel-aware + transformation-invariant 2D medical duplicate detector specifically validated on injected synthetic copies (including compound-figure embeddings).

---

## 4. FM × Benchmark Inclusion Matrix

*Cells indicate whether the FM's / corpus's own documentation lists the benchmark: `documented in training data`, `not listed`, or `unknown` (documentation not opened or does not enumerate constituent datasets).*

| FM / Corpus | Figshare (Cheng) | Kaggle (Nickparvar) | SARTAJ | Br35H | BRISC 2025/2026 | BDNeuro-MRI | Rahman | BraTS (2D/3D) | Documentation Link (opened?) |
|---|---|---|---|---|---|---|---|---|---|
| **MedSAM / MedSAM Dataset List** | **documented in training data** (`2015 Figshare Brain Tumor Dataset \| Brain \| MR-T1ce \| 233`) **[VERIFIED]** | not listed **[VERIFIED]** | not listed **[VERIFIED]** | not listed **[VERIFIED]** | not listed **[VERIFIED]** | not listed **[VERIFIED]** | not listed **[VERIFIED]** | **documented in training data** (`2021 BraTS \| Head \| MR-T1, T1Gd, T2, FLAIR \| 1350`) **[VERIFIED]** | https://medsam-datasetlist.github.io/ (Opened: Yes) |
| **BiomedParse / BiomedParseData** | not listed (only Figshare FUMPE) **[VERIFIED]** | not listed **[VERIFIED]** | not listed **[VERIFIED]** | not listed **[VERIFIED]** | not listed **[VERIFIED]** | not listed **[VERIFIED]** | not listed **[VERIFIED]** | **documented in training data** (`BraTS2023 \| synapse:syn51156910`) **[VERIFIED]** | https://huggingface.co/datasets/microsoft/BiomedParseData (Opened: Yes) |
| **BrainSegFounder** | not listed **[VERIFIED]** | not listed **[VERIFIED]** | not listed **[VERIFIED]** | not listed **[VERIFIED]** | not listed **[VERIFIED]** | not listed **[VERIFIED]** | not listed **[VERIFIED]** | **documented in training data** (`BraTS (Pretraining and Finetuning), 1,470 subjects`, `model_weights_BRATS-pretrain.pt`) **[VERIFIED]** | https://huggingface.co/smilelab/BrainSegFounder (Opened: Yes) |
| **SA-Med2D-20M (SAM-Med2D)** | unknown **[UNKNOWN]** | unknown **[UNKNOWN]** | unknown **[UNKNOWN]** | unknown **[UNKNOWN]** | not listed (published 2025/2026, after 2023 corpus) **[INFERRED]** | unknown **[UNKNOWN]** | unknown **[UNKNOWN]** | **documented in training data** ("multi-modality brain-related data, such as from the BraTS and ISLES series") **[UNVERIFIED — snippet]** | https://arxiv.org/html/2311.11969v1 (Opened: No) |
| **IMed-361M / IMIS** | unknown **[UNKNOWN]** | unknown **[UNKNOWN]** | unknown **[UNKNOWN]** | unknown **[UNKNOWN]** | unknown **[UNKNOWN]** | unknown **[UNKNOWN]** | unknown **[UNKNOWN]** | unknown (follows SA-Med2D-20M protocol) **[UNKNOWN]** | https://openaccess.thecvf.com/content/CVPR2025/papers/Cheng_Interactive_Medical_Image_Segmentation_A_Benchmark_Dataset_and_Baseline_CVPR_2025_paper.pdf (Opened: No) |
| **MedTrinity-25M** | unknown **[UNKNOWN]** | unknown **[UNKNOWN]** | unknown **[UNKNOWN]** | unknown **[UNKNOWN]** | not listed (corpus 2024) **[INFERRED]** | unknown **[UNKNOWN]** | unknown **[UNKNOWN]** | unknown (cites BraTS 2024 in Table 1 comparison; full source list not opened) **[UNKNOWN]** | https://arxiv.org/html/2408.02900v3 (Opened: No) |
| **PMC-OA (PMC-CLIP)** | unknown (literature-scraped; unenumerated) **[UNKNOWN]** | unknown **[UNKNOWN]** | unknown **[UNKNOWN]** | unknown **[UNKNOWN]** | unknown **[UNKNOWN]** | unknown **[UNKNOWN]** | unknown **[UNKNOWN]** | unknown (literature-scraped) **[UNKNOWN]** | https://arxiv.org/pdf/2606.10066 (mentions PMC-OA-beta, 1.85M figures) |
| **PMC-15M (BiomedCLIP / LLaVA-Med)** | unknown (15M figures from 4.4M PMC articles; unenumerated) **[UNKNOWN]** | unknown **[UNKNOWN]** | unknown **[UNKNOWN]** | unknown **[UNKNOWN]** | not listed (corpus 2023) **[INFERRED]** | unknown **[UNKNOWN]** | unknown **[UNKNOWN]** | unknown (literature-scraped) **[UNKNOWN]** | https://arxiv.org/abs/2303.00915 (Opened: No) |
| **ROCO / ROCOv2 / MedICaT** | unknown (PMC-derived; unenumerated) **[UNKNOWN]** | unknown **[UNKNOWN]** | unknown **[UNKNOWN]** | unknown **[UNKNOWN]** | not listed **[INFERRED]** | unknown **[UNKNOWN]** | unknown **[UNKNOWN]** | unknown **[UNKNOWN]** | Not opened |
| **RadImageNet / MedMD / RadMD / UniMed / MedImageInsight / BiomedGPT / Med-Flamingo / PubMedCLIP / MedCLIP** | unknown **[UNKNOWN]** | unknown **[UNKNOWN]** | unknown **[UNKNOWN]** | unknown **[UNKNOWN]** | not listed (most pre-2025) **[INFERRED]** | unknown **[UNKNOWN]** | unknown **[UNKNOWN]** | unknown **[UNKNOWN]** | Primary dataset tables not opened |
| **BrainIAC** | unknown **[UNKNOWN]** | unknown **[UNKNOWN]** | unknown **[UNKNOWN]** | unknown **[UNKNOWN]** | unknown **[UNKNOWN]** | unknown **[UNKNOWN]** | unknown **[UNKNOWN]** | BraTS 2023 used for downstream sequence classification fine-tuning/holdout; pretraining list not opened **[UNKNOWN]** | https://pmc.ncbi.nlm.nih.gov/articles/PMC13061609/ (Opened: No) |
| **BrainMVP** | unknown **[UNKNOWN]** | unknown **[UNKNOWN]** | unknown **[UNKNOWN]** | unknown **[UNKNOWN]** | not listed (preprint Oct 2024) **[INFERRED]** | unknown **[UNKNOWN]** | unknown **[UNKNOWN]** | unknown (Table I not opened) **[UNKNOWN]** | https://arxiv.org/html/2410.10604v1 (Opened: No) |

---

## 5. Verification of the 10 Works in "What I Already Know"

1. **Xu, Wu & Ryu 2026 (`arXiv:2606.10066`):** **CONFIRMED** **[VERIFIED]** — audits medical *VQA* benchmarks (SLAKE-En, PathVQA, VQA-RAD, OmniMedVQA) vs PMC-OA-beta, not 2D brain-tumour MRI benchmarks. Quote: *"We audit four open VLMs... on three held-out medical VQA benchmarks (SLAKE-En, PathVQA, VQA-RAD), with a text-side extension on a 4,999-example public mirror of OmniMedVQA"* (Abstract, p. 1).
2. **Kirchhoff et al. 2026 (`arXiv:2611.10144`):** **CONFIRMED (via snippet)** **[UNVERIFIED]** — audits 565k *3D* radiological images across 1,034 public datasets via perceptual hashing, not 2D brain-tumour benchmarks vs FM pretraining corpora. Quote: *"we study these problems on a massive collection of 565k 3D radiological images across 1034 public datasets... identifying a lower bound of 118k duplicate pairs."* (Abstract, via ResearchGate).
3. **Uddin & Ferdouse 2026 (`doi:10.1007/s10278-026-02489-8`):** **CONFIRMED (via snippet)** **[UNVERIFIED]** — audits leakage within/across public brain-tumour MRI datasets, not FM pretraining corpora. Quote: *"This addresses within-dataset correlation only, so it is a conservative estimate of total inflation."* (Abstract, via SpringerMedicine).
4. **Asare 2026 (`arXiv:2611.11793`):** **CONFIRMED (via snippet)** **[UNVERIFIED]** — benchmarks CNNs, ViTs, DINOv2-L, and MedSigLIP-448 on Kaggle composite + duplicate-filtered BDNeuro-MRI; does not audit FM pretraining corpora. Quote: *"external evaluation on a separately published dataset after removal of the images that duplicate the training data"* (Abstract, via arXiv HTML snippet).
5. **Vangala et al. 2026 (`arXiv:2610.00421`):** **CONFIRMED (via snippet)** **[UNVERIFIED]** — audits within-dataset and cross-dataset contamination in public brain-tumour MRI classification benchmarks, not FM pretraining corpora. Quote: *"28.8% of the dominant corpus' official test split has a near-twin in its own training split, a second corpus leaks 22.3% of its test images byte-identically"* (Abstract, via ResearchGate).
6. **Li & Oluwadare 2026 (`arXiv:2611.28161`):** **CONFIRMED (via snippet)** **[UNVERIFIED]** — audits image duplication and patient-overlap leakage inside Cheng/Figshare (3,064 slices, 233 patients), not FM pretraining corpora. Quote: *"We audited image duplication and examined how patient overlap relates to discrimination, probability error and model ranking. Methods. The Cheng/Figshare dataset contains 3,064 contrast-enhanced T1 MRI slices..."* (Abstract, via Cool Papers).
7. **Shahriar et al. 2026 (GitHub `Reducing-tumor-independent-shortcut-`):** **NOT FOUND / UNVERIFIED** **[UNKNOWN]** — Google search (`site:github.com "Reducing-tumor-independent-shortcut" OR "Shahriar" "tumor-independent" "MRI"`) returned no indexed results. Cannot confirm or refute.
8. **Jiménez-Sánchez et al., NeurIPS 2024 D&B (`arXiv:2402.06353`):** **CONFIRMED** **[VERIFIED]** — audits dataset governance, licensing, metadata, and duplication on Kaggle/Hugging Face, not FM pretraining corpora. Quote: *"we conduct an analysis of publicly available machine learning datasets on CCPs... We find vague licenses, lack of persistent identifiers and storage, duplicates, and missing metadata"* (Abstract, p. 1).
9. **Luu & Tuchinov 2026 (`arXiv:2610.13027`):** **CONFIRMED (via snippet)** **[UNVERIFIED]** — analyzes cross-dataset feature transfer failure in brain MRI FMs (3DINO, SAM-Med3D, BrainIAC, BrainFM), not benchmark–corpus duplicate auditing. Quote: *"Frozen features of brain MRI foundation models lose accuracy on new datasets, a failure usually blamed on the features encoding where each scan came from."* (Abstract, via arXiv).
10. **Truong et al., ISBI 2024 (`arXiv:2312.07273`):** **CONFIRMED** **[VERIFIED]** — benchmarks DINOv1/DINOv2 embeddings for 3D medical near-duplicate detection on MSD, not 2D brain-tumour benchmarks or FM pretraining corpora. Quote: *"In this paper, we present an approach for identifying near- and duplicate 3D medical images leveraging publicly available 2D computer vision embeddings."* (Abstract, p. 1).

---

## 6. Risks to Novelty

1. **Documented inclusion makes naive "existence" claims trivial for segmentation FMs:** MedSAM's curated dataset list (`medsam-datasetlist.github.io`) openly lists both **Figshare Brain Tumor Dataset** and **BraTS** **[VERIFIED]**. BiomedParseData (`microsoft/BiomedParseData`) and BrainSegFounder (`smilelab/BrainSegFounder`) openly list **BraTS** **[VERIFIED]**. Simply reporting that BraTS or Figshare is in MedSAM/BiomedParse/BrainSegFounder is *not* novel; the contribution must focus on (a) *undocumented* exposure in literature-scraped VLM/FM corpora (PMC-OA, PMC-15M, ROCO/ROCOv2, MedICaT) and composite aggregations, and (b) *quantifying the downstream score-inflation effect*.
2. **Active concurrent groups (high scoop risk in 2026–2027):**
   - **Xu, Wu & Ryu (Stanford / Berkeley / Mayo Clinic)** (`arXiv:2606.10066`) already have the PMC-OA-beta image-overlap pipeline and VLM contamination methodology; extending it from VQA to classification benchmarks is a natural next step **[INFERRED]**.
   - **DKFZ / Maier-Hein / Floca / Kirchhoff / Roy / Parampottupadam** (`arXiv:2611.10144` and ICML MemFM 2026 `iHevqczT2u`) are actively publishing on both large-scale medical dataset duplication and medical FM memorization **[VERIFIED / INFERRED]**.
   - **Vangala et al., Uddin & Ferdouse, Asare, Li & Oluwadare** all published brain-tumour MRI leakage audits between September and November 2026; any of them could extend their audit to FM pretraining corpora **[INFERRED]**.
3. **False-positive trap in embedding-based PMC search:** Xu, Wu & Ryu (2026) showed that embedding near-neighbours in PMC-OA-beta are often *different patients with the same modality/view* rather than exact copies **[VERIFIED]**. Manual adjudication and/or geometric/pixel verification will be essential so reviewers do not dismiss the prevalence numbers.

---

## 7. What Remains Novel

What remains genuinely novel is the **first end-to-end pretraining-contamination audit bridging public 2D brain-tumour MRI benchmarks and medical foundation model pretraining corpora**—specifically: (1) measuring *undocumented* exact, transformed, and compound-figure-panel copies of the 8 standard 2D brain-tumour MRI benchmarks inside major medical FM pretraining corpora (especially literature-scraped corpora like PMC-OA, PMC-15M, ROCO/ROCOv2, and MedICaT, as well as large aggregated corpora); (2) empirically testing whether pretraining exposure **inflates FM downstream scores** on matched exposed vs. unexposed slices/patients (rather than merely auditing within-benchmark train–test leakage); and (3) releasing a **transformation-invariant and compound-figure panel-aware** 2D duplicate detector validated on injected synthetic copies. **[INFERRED]**

---

## 8. Search Log

- **Total searches executed:** 24 Google Search queries
- **Total primary sources directly opened and read:** 7 URLs (`arxiv.org/pdf/2606.10066`, `openreview.net/forum?id=iHevqczT2u`, `medsam-datasetlist.github.io/`, `arxiv.org/pdf/2402.06353`, `arxiv.org/pdf/2312.07273`, `huggingface.co/datasets/microsoft/BiomedParseData`, `huggingface.co/smilelab/BrainSegFounder`). *(Note: 8 additional arXiv HTML/abs URLs were attempted via browse but returned `URL_FETCH_STATUS_NOT_IN_SEARCH_INDEX`.)*

| Query | Source | Date searched | Relevant results |
|---|---|---|---|
| `"2606.10066" OR "2611.10144" OR "2611.11793" OR "2610.00421"` | Google Search | 2026-12-05 | Found arXiv records for 2606.10066, 2610.00421, 2611.11793 |
| `"2611.28161" OR "2610.13027" OR "2312.07273" OR "10.1007/s10278-026-02489-8"` | Google Search | 2026-12-05 | Found arXiv records for 2610.13027, 2312.07273, 2611.28161 |
| `"Reducing-tumor-independent-shortcut" OR "Copycats" "Jiménez-Sánchez" medical datasets` | Google Search | 2026-12-05 | Found `arXiv:2402.06353` (Copycats); nothing for Shahriar repo |
| `"data contamination" OR "benchmark contamination" "medical foundation model" OR "BiomedCLIP" OR "MedSAM"` | Google Search | 2026-12-05 | Found Lingshu (`2506.07044v5`) and MedSAM stroke evaluation (`hal-05861682v1`) |
| `"brain tumor" MRI "pretraining" "contamination" OR "leakage" OR "overlap" "foundation model"` | Google Search | 2026-12-05 | Found BrainFedFM (`2609.27611v1`), UMBIF (`PMC12931859`); no contamination audit |
| `"SA-Med2D-20M" "brain tumor" OR "Figshare" OR "BraTS" OR "Br35H" OR "Kaggle"` | Google Search | 2026-12-05 | Found `arXiv:2311.11969v1` (SA-Med2D-20M mentions BraTS) |
| `"MedSAM" OR "IMed-361M" OR "BiomedParse" "Figshare" OR "BraTS" OR "brain tumor" dataset list` | Google Search | 2026-12-05 | Found `medsam-datasetlist.github.io/` listing Figshare & BraTS |
| `"BrainSegFounder" OR "BrainIAC" OR "BrainMVP" pretraining dataset BraTS Figshare` | Google Search | 2026-12-05 | Found `smilelab/BrainSegFounder` HF card, `arXiv:2410.10604v1`, `PMC13061609` |
| `"2611.10144" Kirchhoff OR "10.1007/s10278-026-02489-8" OR "Uddin" "Ferdouse" brain tumor leakage` | Google Search | 2026-12-05 | No direct hits in combined OR query (split below) |
| `"Reducing-tumor-independent-shortcut" Shahriar OR "Shahriar" brain tumor shortcut MRI 2026` | Google Search | 2026-12-05 | No indexed results |
| `"memorization" OR "membership inference" "medical foundation model" OR "BiomedCLIP" OR "MedSAM" OR "PMC-15M"` | Google Search | 2026-12-05 | Found OpenReview `iHevqczT2u` (Parampottupadam et al., ICML MemFM 2026) |
| `"seen" "unseen" OR "contamination" "MedSAM" OR "SAM-Med2D" OR "BiomedParse" benchmark` | Google Search | 2026-12-05 | Found CVPR 2025 IMed-361M paper, UltraG-Bench, MedOpenSeg (BMVC 2025) |
| `"duplicate detection" "compound figure" OR "compound figures" "PubMed Central" OR "PMC"` | Google Search | 2026-12-05 | No medical FM benchmark–corpus compound-figure duplicate detector found |
| `"IMed-361M" OR "MedTrinity-25M" OR "BiomedParse" "Figshare" OR "BraTS" OR "Br35H" OR "SARTAJ"` | Google Search | 2026-12-05 | Found MedTrinity-25M (`2408.02900v3`) and OpenReview (`IwgmgidYPS`) |
| `"RadImageNet" OR "MedMD" OR "RadMD" OR "UniMed-CLIP" "Figshare" OR "BraTS" OR "brain tumor"` | Google Search | 2026-12-05 | Found BRISC 2025/2026 Figshare (`doi:10.1038/s41597-026-06753-y`) |
| `"benchmark contamination" OR "pretraining contamination" "medical imaging" OR "radiology" 2025 OR 2026` | Google Search | 2026-12-05 | Found time-series FM contamination (`2611.35071`); no new medical imaging study |
| `"Scores That Hold, Benchmarks That Leak" "2610.00421"` | Google Search | 2026-12-05 | Found Vangala et al. abstract & snippets on arXiv/ResearchGate |
| `"Benchmarking CNNs, Vision Transformers, and Foundation Models for Explainable Brain Tumor" "2611.11793"` | Google Search | 2026-12-05 | Found Asare 2026 `arXiv:2611.11793v1` snippets |
| `"Duplicate- and Patient-Overlap Leakage in Brain MRI Tumor Classification" "2611.28161"` | Google Search | 2026-12-05 | Found Li & Oluwadare 2026 abstract via Cool Papers |
| `"Kirchhoff" "2611.10144" OR "1,034" "3D" medical datasets duplicates` | Google Search | 2026-12-05 | Found Kirchhoff et al. 2026 NeurIPS E&D abstract & snippets |
| `"10.1007/s10278-026-02489-8" OR ("Uddin" "Ferdouse" "brain" "leakage" 2026)` | Google Search | 2026-12-05 | Found Uddin & Ferdouse 2026 on SpringerMedicine (paywalled) |
| `site:github.com "Reducing-tumor-independent-shortcut" OR "Shahriar" "tumor-independent" "MRI"` | Google Search | 2026-12-05 | No indexed results |
| `"BiomedParse" "BraTS" OR "Figshare" training dataset table` | Google Search | 2026-12-05 | Found `huggingface.co/datasets/microsoft/BiomedParseData` |
| `"MedImageInsight" OR "BiomedGPT" OR "Med-Flamingo" OR "RadFM" OR "UniMed-CLIP" "BraTS" OR "Figshare" OR "Br35H"` | Google Search | 2026-12-05 | Found MedImageInsight (`2410.06542`), Med-Flamingo; no Figshare/Br35H listing |

---

## 9. References

### Verified Primary Sources (Directly Opened)
1. Xu, B. C., Wu, L., & Ryu, A. (2026). *A Controlled Audit of Pretraining Contamination in Public Medical Vision–Language Benchmarks*. arXiv:2606.10066. https://arxiv.org/pdf/2606.10066 **[VERIFIED]**
2. Parampottupadam, S., Sav, S., Bounias, D., Roy, S., Maier-Hein, K., Dziedzic, A., Boenisch, F., & Floca, R. (2026). *Rare, Distinctive, Memorized: Auditing Memorization in Fine-Tuned Medical Foundation Models*. ICML MemFM 2026 Workshop. https://openreview.net/forum?id=iHevqczT2u **[VERIFIED]**
3. Truong, T., Khun Jush, F., & Lenga, M. (2024). *Benchmarking Pretrained Vision Embeddings for Near- and Duplicate Detection in Medical Images*. ISBI 2024 / arXiv:2312.07273. https://arxiv.org/pdf/2312.07273 **[VERIFIED]**
4. Jiménez-Sánchez, A., Avlona, N.-R., Juodelyte, D., Sourget, T., Vang-Larsen, C., Rogers, A., Zając, H. D., & Cheplygina, V. (2024). *Copycats: the many lives of a publicly available medical imaging dataset*. NeurIPS 2024 Datasets & Benchmarks / arXiv:2402.06353. https://arxiv.org/pdf/2402.06353 **[VERIFIED]**
5. MedSAM Dataset List. *Public Medical Image Datasets for Segmentation Foundation Models*. https://medsam-datasetlist.github.io/ **[VERIFIED]**
6. Zhao, T., Gu, Y., Yang, J., et al. (2025). *BiomedParseData* (Hugging Face Dataset Card for *Nature Methods* 22, 166–176). https://huggingface.co/datasets/microsoft/BiomedParseData **[VERIFIED]**
7. SMILE Lab. (2024). *BrainSegFounder: UK Biobank Brain MRI Foundation Models* (Hugging Face Model Card). https://huggingface.co/smilelab/BrainSegFounder **[VERIFIED]**

### Unverified / Snippet-Only Sources (Not Directly Opened)
8. Vangala, B. P., Guda, S., Peddi, L., & Vangala, N. (2026). *Scores That Hold, Benchmarks That Leak: Measuring Dataset Contamination in Public Brain-Tumor MRI Classification*. arXiv:2610.00421. https://arxiv.org/abs/2610.00421 **[UNVERIFIED]**
9. Uddin, A. M. N., & Ferdouse, K. M. (2026). *Data Leakage and Unverified Provenance in Public Brain Tumor MRI Datasets: A Systematic Audit*. Journal of Imaging Informatics in Medicine. https://doi.org/10.1007/s10278-026-02489-8 **[UNVERIFIED]**
10. Asare, A. (2026). *Benchmarking CNNs, Vision Transformers, and Foundation Models for Explainable Brain Tumor MRI Classification: Calibration, Decision Analysis, and External Validation*. arXiv:2611.11793. https://arxiv.org/abs/2611.11793 **[UNVERIFIED]**
11. Li, X., & Oluwadare, S. (2026). *Duplicate- and Patient-Overlap Leakage in Brain MRI Tumor Classification: A Multi-Model Evaluation*. arXiv:2611.28161. https://arxiv.org/abs/2611.28161 **[UNVERIFIED]**
12. Kirchhoff, Y., Roy, S., Stegmeier, E., Floca, R. O., et al. (2026). *Dataset Collections: Challenges of Large-Scale Data Aggregation in 3D Medical Image Datasets*. NeurIPS 2026 E&D Track / arXiv:2611.10144. https://arxiv.org/abs/2611.10144 **[UNVERIFIED]**
13. Luu, M. S. K., & Tuchinov, B. N. (2026). *Dataset-Specific Encoding of Image Content Underlies Cross-Dataset Failure in Brain MRI Foundation Models*. arXiv:2610.13027. https://arxiv.org/abs/2610.13027 **[UNVERIFIED]**

### BibTeX for [VERIFIED] Items

```bibtex
@misc{xu2026controlled,
  title={A Controlled Audit of Pretraining Contamination in Public Medical Vision--Language Benchmarks},
  author={Xu, Bruce Changlong and Wu, Lan and Ryu, Alexander},
  year={2026},
  eprint={2606.10066},
  archivePrefix={arXiv},
  primaryClass={cs.CV},
  url={https://arxiv.org/pdf/2606.10066}
}

@inproceedings{parampottupadam2026rare,
  title={Rare, Distinctive, Memorized: Auditing Memorization in Fine-Tuned Medical Foundation Models},
  author={Parampottupadam, Santhosh and Sav, Sinem and Bounias, Dimitrios and Roy, Saikat and Maier-Hein, Klaus and Dziedzic, Adam and Boenisch, Franziska and Floca, Ralf},
  booktitle={ICML MemFM 2026 Workshop},
  year={2026},
  url={https://openreview.net/forum?id=iHevqczT2u}
}

@inproceedings{truong2024benchmarking,
  title={Benchmarking Pretrained Vision Embeddings for Near- and Duplicate Detection in Medical Images},
  author={Truong, Tuan and Khun Jush, Farnaz and Lenga, Matthias},
  booktitle={2024 IEEE International Symposium on Biomedical Imaging (ISBI)},
  year={2024},
  eprint={2312.07273},
  archivePrefix={arXiv},
  url={https://arxiv.org/pdf/2312.07273}
}

@inproceedings{jimenezsanchez2024copycats,
  title={Copycats: the many lives of a publicly available medical imaging dataset},
  author={Jim{\'e}nez-S{\'a}nchez, Amelia and Avlona, Natalia-Rozalia and Juodelyte, Dovile and Sourget, Th{\'e}o and Vang-Larsen, Caroline and Rogers, Anna and Zaj{\k{a}}c, Hubert Dariusz and Cheplygina, Veronika},
  booktitle={Advances in Neural Information Processing Systems (NeurIPS) Track on Datasets and Benchmarks},
  year={2024},
  eprint={2402.06353},
  archivePrefix={arXiv},
  url={https://arxiv.org/pdf/2402.06353}
}

@article{zhao2025foundation,
  title={A foundation model for joint segmentation, detection and recognition of biomedical objects across nine modalities},
  author={Zhao, Theodore and Gu, Yu and Yang, Jianwei and Usuyama, Naoto and Lee, Ho Hin and Kiblawi, Sid and Naumann, Tristan and Gao, Jianfeng and Crabtree, Angela and Abel, Jacob and others},
  journal={Nature Methods},
  volume={22},
  number={1},
  pages={166--176},
  year={2025},
  doi={10.1038/s41592-024-02499-w},
  url={https://huggingface.co/datasets/microsoft/BiomedParseData}
}

@article{brainsegfounder2024,
  title={BrainSegFounder: Self-supervised Learning for Brain MRI Segmentation},
  journal={Medical Image Analysis},
  year={2024},
  doi={10.1016/j.media.2024.103301},
  url={https://huggingface.co/smilelab/BrainSegFounder}
}
```