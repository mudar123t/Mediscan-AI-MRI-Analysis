# Gemini Deep Research prompt: novelty check for proposal A (2026-12-05)

Purpose: an independent second check that proposal A has not already been done, before any work starts. Copy everything between the two lines into Gemini Deep Research. The prompt contains no personal details.

---

## ROLE
You are a meticulous research auditor. Your only job is to find out whether a planned study has **already been done, fully or partly**, by anyone. Finding prior work is a success, not a failure. Do not be optimistic. When in doubt, report the closest work and let me judge.

## THE PLANNED STUDY (what must be checked)
We plan to measure whether **public 2D brain-tumour MRI benchmark images are inside the pretraining data of medical foundation models (FMs)**, and whether that exposure **inflates the FMs' scores** on those benchmarks.

Concretely:
1. **Prevalence.** Take the standard 2D brain-tumour MRI benchmarks:
   - Figshare / Cheng et al. 2015/2017 (3,064 T1-CE slices, 233 patients);
   - the Kaggle "Brain Tumor MRI Dataset" by Masoud Nickparvar;
   - SARTAJ (Kaggle);
   - Br35H;
   - BRISC 2025/2026;
   - BDNeuro-MRI (Mendeley Data);
   - Rahman (Bangladesh);
   - 2D slices of BraTS when used as a classification benchmark.

   Search for copies of these images (exact, mirrored, rotated, cropped, rescaled, or as a panel inside a compound paper figure) in the **pretraining corpora** of medical FMs. Examples:
   - PMC-OA (PMC-CLIP), PMC-15M (BiomedCLIP / LLaVA-Med), ROCO / ROCOv2, MedICaT;
   - SA-Med2D-20M (SAM-Med2D), MedSAM / MedSAM2 training data, IMed-361M / IMIS;
   - BiomedParse data, MedTrinity-25M, RadImageNet;
   - MedMD / RadMD (RadFM), UniMed (UniMed-CLIP), MedImageInsight, BiomedGPT, Med-Flamingo, PubMedCLIP, MedCLIP;
   - any brain-MRI FM (for example BrainSegFounder, BrainIAC, BrainMVP, and others you find).
2. **Effect.** Test whether FMs score higher on benchmark images (or patients) that were in their pretraining data than on images that were not, for example by matched exposed vs unexposed subsets, or by perturbation tests.
3. **Tool.** A reusable, transformation-invariant (flip/rotation/crop/rescale) and panel-aware duplicate detector for checking benchmark–corpus overlap, validated on injected synthetic copies.

## WHAT I ALREADY KNOW (verify these too; do not just repeat them)
These works are close but, as far as I know, **do not** do the planned study. For each one, open it and confirm or refute that it does not audit FM pretraining corpora for brain-tumour benchmarks:
- Xu, Wu & Ryu 2026, arXiv 2606.10066: pretraining contamination of medical **VQA** benchmarks vs PMC-OA.
- Kirchhoff et al. 2026, arXiv 2611.10144: duplicates across 1,034 public **3D** datasets.
- Uddin & Ferdouse 2026, J Imaging Inform Med, doi 10.1007/s10278-026-02489-8: leakage audit of 7 brain-tumour datasets; no FM corpora.
- Asare 2026, arXiv 2611.11793: benchmarks CNNs/ViTs/FMs on brain-tumour MRI, with duplicate checks between datasets.
- Vangala et al. 2026, arXiv 2610.00421: contamination in public brain-tumour MRI classification.
- Li & Oluwadare 2026, arXiv 2611.28161: duplicate and patient-overlap leakage.
- Shahriar et al. 2026 (GitHub "Reducing-tumor-independent-shortcut-", manuscript submitted): shortcut learning, duplicate-screened external tests.
- Jiménez-Sánchez et al., NeurIPS 2024 D&B ("Copycats"): duplication of medical datasets on Kaggle / Hugging Face.
- Luu & Tuchinov 2026, arXiv 2610.13027: brain-MRI FMs; pretraining data "not fully documented".
- Truong et al., ISBI 2024, arXiv 2312.07273: pretrained embeddings for medical duplicate detection.

## SEARCH SCOPE (search all of these)
- **Sources:**
  - arXiv, medRxiv, bioRxiv, Research Square, SSRN, TechRxiv;
  - PubMed / PMC, Europe PMC, Google Scholar, Semantic Scholar, IEEE Xplore, ACM DL, SpringerLink, ScienceDirect, MDPI, Frontiers;
  - OpenReview (including rejected or withdrawn submissions), CVF open access;
  - proceedings of MICCAI 2023–2026 and its workshops (UNSURE, FAIMI, DART, MedAGI, Data Curation), MIDL, ISBI, NeurIPS (including Datasets & Benchmarks), ICLR, ICML, CVPR / ICCV / ECCV workshops;
  - journals: MedIA, IEEE TMI, Radiology: AI, Nature Machine Intelligence, Scientific Data, Patterns, npj Digital Medicine.
- **Grey literature:** GitHub repositories and issues, Hugging Face dataset and model cards (look for "contamination", "decontamination", "overlap" or "deduplication" sections), Papers with Code, Kaggle discussions, theses (ProQuest, university repositories), technical blogs.
- **Also check the FMs' own papers and dataset cards.** For each FM / corpus listed above, find out whether it **documents** including any of the benchmarks above (for example a training-dataset table that lists "Figshare brain tumor" or "Brain Tumor MRI Dataset (Kaggle)"). Report the exact table or line.
- **Related topics, to catch work done under another name:**
  - "benchmark contamination" / "data contamination" / "test-set leakage" / "train-test overlap" / "memorization" for medical vision or vision-language FMs in any organ (chest X-ray, pathology, dermatology), because a general method may already cover brain MRI;
  - "membership inference" on medical FMs;
  - "exposure" or "seen vs unseen" evaluation of MedSAM / SAM-Med2D;
  - "duplicate detection compound figures PubMed Central".
- **Dates:** everything up to today, with special care for 2025–2026.
- **Languages:** English first; also report relevant Chinese, Turkish or other non-English work if you find it.

## RULES (non-negotiable)
1. **No fabrication.** Never invent a paper, author, title, number, DOI or quote. If you cannot open a source, say so and mark it **[UNVERIFIED]**.
2. **Every claim needs a working link that you actually opened** (DOI, arXiv abs page, publisher page or repository). Give the exact URL.
3. **Quote, don't paraphrase,** for the key claim of each close work: one or two short verbatim quotes with the section or page.
4. **Label every statement:** **[VERIFIED]** (seen in an opened source), **[INFERRED]** (your reasoning) or **[UNKNOWN]**.
5. **"Not found" is not "does not exist."** When you find nothing, list the exact queries and sources you used.
6. Prefer primary sources over summaries, news posts or AI-generated pages.
7. Distinguish clearly between:
   - (a) a study that **does** the planned work;
   - (b) one that does **part** of it (which part);
   - (c) one that is only **related**.
8. Do not stop early. Search until new queries stop producing new relevant results, and report how many searches and how many sources you opened.

## OUTPUT FORMAT
Deliver **one Markdown document** with the file name `gemini-A-novelty-report.md`. If your interface exports to Google Docs, keep the same structure so I can download it as Markdown (.md); a .docx export is acceptable as a fallback. Use exactly these sections:

1. **Verdict (first line):** one of `NOT DONE` / `PARTLY DONE` / `ALREADY DONE`, with a confidence level (high / medium / low) and 3–5 sentences explaining why.
2. **Closest works table:** columns
   `# | Title | Authors | Year | Venue/status | Link (opened?) | What it does | Overlap with our sub-question 1/2/3 (none/partial/full) | Key verbatim quote | Label`.
   Sort by closeness.
3. **Answers per sub-question:** Prevalence / Effect / Tool. For each: who has done it, how close, and what gap remains.
4. **FM × benchmark inclusion matrix:** rows are the FMs / corpora; columns are the benchmarks. Cells: `documented in training data` (cite the line), `not listed`, or `unknown`, plus a link to the FM's data documentation.
5. **Verification of the 10 works in "What I already know":** one line each: confirmed / refuted, with a quote.
6. **Risks to novelty:** concurrent work, preprints under review, groups likely to publish this soon (for example the authors above), and anything that would make the study trivial (for example if an FM openly lists Figshare in its training set).
7. **What remains novel:** a precise one-paragraph statement of the remaining gap, if any.
8. **Search log:** a table with columns `Query | Source | Date searched | Relevant results`. Include the total number of searches and of sources opened.
9. **References:** full list with links, plus BibTeX for every [VERIFIED] item.

Keep the language plain and precise. Tables over prose. No marketing tone.

---

## Notes for us (not part of the prompt)
- When the report comes back, put it in `project-log/research/` and log it.
- Before trusting any claim in it, check every closest work (rank 1–5) by opening the link ourselves; Gemini can still make mistakes.
