# Novelty check: data-integrity audit of public brain-tumor MRI datasets (2026-12-05)

**Question (Kareem chose "idea 1"):** is a flip-invariant duplicate audit of public brain-tumor MRI datasets (the Kaggle composite, BDNeuro) a new contribution?
**Method:** 6 web searches (extended), and one paper read in full through a fetch agent (arXiv 2611.11793).

## Result: largely already done (Oct–Nov 2026)
| Source | What it reports | Status |
|---|---|---|
| Asare, arXiv 2611.11793 v1 (9 Nov 2026) | Screens **BDNeuro-MRI** against the Kaggle composite (Figshare + SARTAJ + Br35H). Method: pHash with Hamming ≤ 6, then NCC ≥ 0.95 on 56×56 thumbnails. 4,266 of 5,941 images (71.8 %) are verified near-duplicates; "BDNeuro-MRI was not independent of the training data". External set = 1,675 non-duplicate images. | **Opened.** Abstract and Sections 1–3 read verbatim. The 71.8 % / 4,266 and the "not independent" wording come from the agent's summary of Sections 4.13 and 5; **verify verbatim before citing numbers**. No flip-invariant screening and no per-source (Figshare) breakdown in the parts read. |
| Vangala et al., arXiv 2610.00421 (already in our references as vangala2026scores) | Contamination of public brain-tumor MRI corpora: 28.8 % of the dominant corpus's test split has a near-twin in training; patient-level leakage; a source-label confound. | Already cited in the thesis |
| arXiv 2611.28161 | Duplicate- and patient-overlap leakage, multi-model evaluation | [UNVERIFIED] search result only |
| Mia et al., EJCSIT, Nov 2026 | 36.25 % of the official Kaggle test images have an exact or near duplicate in training | [UNVERIFIED] search result only |
| BRISC 2025 benchmark, MDPI Information 17/11/1175 | 439 cross-split near-duplicate pairs | [UNVERIFIED] search result only |
| Blogs / GitHub audits (ledarrow.dev; several repositories) | 23 % exact and 63 % near duplicates in the Kaggle test split | Not citable (not peer-reviewed) |

## What is still ours [I]
- **Mirrored copies.** Our BDNeuro audit found that 2,296 of the 3,978 copies are left–right mirrored, so they are invisible to a plain hash. In the parts of Asare we read, no flip-invariant check is described.
- **Traceability.** We screened against Figshare, which has patient IDs, so the copies trace back to Figshare patients (229 of 233). Asare screened against the composite, which has no patient IDs.
- The count differs (our 77 % vs their 72 %) but is consistent. The methods differ (flip-invariant correlation vs pHash + NCC), and so do the reference sets.

## Consequences
1. **Thesis correction needed.** The BDNeuro finding is currently presented as ours alone. It must cite Asare (2026) as an independent, earlier report, with our study described as a confirmation that adds the mirrored-copy and patient-traceability details. First verify Asare's numbers verbatim. Add the reference to references.bib.
2. A new audit of the Kaggle composite would repeat at least four existing works, so it is **not recommended** as a main contribution.
