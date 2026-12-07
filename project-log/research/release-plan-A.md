# Release plan (Track A): code and match lists, no images

**Status:** DRAFT plan (session A6, 2026-12-07). Nothing has been released by this plan. Kareem decides; items marked "to decide" are open.
**Rule (plan-A-B, A6):** images are not redistributed. Only code, frozen parameters and identifier lists are released.

## 1. What is released
| Item | Path in the repo | Content | Notes |
|---|---|---|---|
| Detector library | `src/mediscan/dedup/` | orientations, injection, embedding, search, gutter split, verification, baselines, PMC-OA streaming | MIT, as the repo |
| Exposure library | `src/mediscan/exposure/`, `src/mediscan/medsam.py` | sets, geometry, perturbations, DiD + cluster bootstrap + Holm | MIT |
| Scripts and configs | `scripts/run_exp016.py`, `repair_exp016.py`, `audit_exp016_groundtruth.py`, `audit_exp017_querysets.py`, `run_exp017_scan.py`/`.sh`, `run_exp017_verify.py`, `run_exp018.py`/`.sh`, `configs/exp018.yaml` | end-to-end reproduction | paths come from configs |
| Tests | `tests/test_dedup*.py`, `test_exp017.py`, `test_exposure.py` | 54 tests | data/GPU tests skip |
| Frozen thresholds | `EXP-016-detector-validation/thresholds_repair.json` | τ1, (m, ν), panel variant | the scan used these |
| PMC-OA match list | `EXP-017-pmcoa-scan/matches_reviewed.csv` | PMC ID, PMC-OA image name, dataset name + index, class, transform, scores | IDs and numbers only |
| Query-set attribution | `EXP-017-pmcoa-scan/attribution.csv`, `query_db.csv` | dataset file names → canonical source | file names of public datasets only |
| Review labels | `review_labels_rater1.csv`, `relabel_labels_rater1.csv` | item ID → label | no images |
| Effect results | `EXP-018-medsam-exposure-effect/results.json` | all estimates and CIs | |
| BDNeuro audit lists | `EXP-016-detector-validation/audit_g1_bdneuro.csv` and the EXP-012/015/022 lists | BDNeuro file names → Figshare index | lets others drop the copies |

Most of these files are **already in the public repo** on branch `research/a-fm-exposure` (pushed 2026-12-07) [V: git]. The release step is mainly packaging and documentation.

## 2. What is NOT released
- Any image: benchmark slices, PMC-OA figures, side-by-side review renders (`outputs/exp016/flags/`, `outputs/exp017/review/`), overlays.
- PMC-OA embeddings (`outputs/exp017/chunks/`, 1.9 GB): derived from figures whose article licences vary; also large. Re-creatable with the scripts.
- The review key files (`review_key.csv`, `relabel_key.csv`) only after the paper is accepted (they reveal which items were decoys) — **to decide**.
- `docs/` (thesis drafts with student IDs) and `defense-prep/`.

## 3. Licences to respect (from the logs; re-check at release)
- Figshare (Cheng et al.): CC BY 4.0 [V]. BRISC v3: CC BY 4.0 [V]. BDNeuro v7: CC BY 4.0 [per SHARING.md].
- Nickparvar (Kaggle): licence reported as CC0 by secondary sources **[UNVERIFIED]**: check the Kaggle page before naming files.
- PMC-OA (`axiong/pmc_oa`): figure licences follow each article; we release only article IDs and image names [I].
- MedSAM / SAM weights: Apache-2.0; not redistributed (downloaded from Hugging Face).

## 4. Steps (when Kareem says go)
1. Merge `research/a-fm-exposure` into `main` through a reviewed PR (Kareem decides; never force-push).
2. Add `docs`-free README section "Copy detector and match lists": what each file is, how to reproduce A1–A5, compute needed (≈ 3–4 h GPU for the scan), and the "no images" rule.
3. Scan the release diff for images, absolute paths and personal data (`git ls-files | grep -iE '\.(png|jpg|jpeg)$'` beyond `images/`; grep for `C:/Users`).
4. Tag a release (e.g. `v2.0-trackA`, **to decide**) and attach nothing but a zip of the ID lists and `results.json` files with SHA-256.
5. Optional, **to decide**: archive the tag on Zenodo for a DOI to cite in the paper.
6. Cite the datasets (DOIs in EXP-017) and PMC-OA / PMC-CLIP (`lin2023pmcclip`) in the README.

## 5. Open decisions
- Merge to `main` now or after the supervisor reads the paper outline.
- Tag name and Zenodo DOI.
- Whether to publish the review keys.
