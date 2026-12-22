# EXP-024: Image-level vs patient-level split, same classifier and recipe

**Status:** PRE-SPECIFICATION, written 2026-12-22 and committed before any training run. Kareem's instructions of 2026-12-22 (step 2).
**Branch:** `exp/id-audit-split`.
**Not novel.** The effect is known:
- Yagis et al. 2021 [@yagis2021effect];
- Badža & Barjaktarović 2020 [@badza2020classification], on this dataset: record-wise 96.56 % vs subject-wise 88.48 %;
- Li & Oluwadare 2026 (arXiv 2611.28161, preprint), on the same cvind folds: +0.032 to +0.046 balanced accuracy over 4 CNNs.

This experiment measures the effect in our own pipeline.

## Question
How much higher does balanced accuracy look when slices, not patients, are split into folds, with everything else equal?

## Arms
- **A (patient split): EXP-003 `exp003_r18_full`, reused, not retrained.** ResNet-18 (ImageNet), full image, cvind folds. Balanced accuracy 0.928 [0.903, 0.948].
- **B_s (image split), split seeds s ∈ {1, 2, 3}:**
  - For every class c and cvind fold k, let n_kc be the number of class-c slices in fold k.
  - The class-c slices are shuffled with `numpy.random.default_rng(s)`, and n_kc of them go to image fold k.
  - Each image fold therefore has exactly the slice count and class counts of cvind fold k, but patients cross folds.
- **Same rotation as A:** test fold k, validation fold (k + 1) mod 5, training the other three.
- **Same recipe:** `configs/exp003_r18_full.yaml` unchanged. Training seed 0, deterministic, 60 epochs, AdamW lr 3e-4, cosine schedule, early stopping (patience 15) on validation balanced accuracy, AMP.
  - Only `run_name`, `paths.splits` and a new key `split_unit: image` differ.
  - `split_unit: image` keeps the row-partition check and skips the patient-disjoint check.

## Code changes (minimal)
- `mediscan.data.splits`: `load_split(..., check_patients=True)` plus `assert_row_partition`.
- `scripts/train_cls.py`: reads `split_unit` (default `patient`; unchanged behaviour).
- New: `scripts/make_image_splits.py` (writes `data/splits_image_s{s}/figshare_fold{k}.json`, git-ignored with `data/`; their SHA-256 hashes are logged) and `configs/exp024_r18_full_imgsplit_s{1,2,3}.yaml`.
- A test that the image splits match the cvind fold sizes and class counts and partition all rows.

## Outcomes
- **Primary:** pooled out-of-fold balanced accuracy of each B_s, and the difference B_s − A.
  - CI: paired patient-cluster bootstrap with 2,000 resamples, seed 0, as `scripts/eval_cls.py`. Patients are resampled, and the same draw is used for both arms.
  - Summary: the mean of the three differences, with its CI from the same resamples.
- **Secondary:**
  - accuracy;
  - per-class recall (meningioma in particular; Li & Oluwadare saw it rise);
  - ECE (raw, and after per-fold temperature scaling on validation);
  - exposure: the share of test slices whose patient ID also has slices in that fold model's training split.

## Expectation and reading
- Expected: B > A by about 0.03–0.05, from the literature. Any outcome is reported, including none or a negative one.
- Nothing in the delivered system depends on this result. It supports the reason for the patient-wise protocol on the presentation slide.

## Compute
- EXP-003 full-image folds took 3–9 min each (`runs/exp003_r18_full/fold*/summary.json`): about 25 min per seed, **≈ 75 min for 3 seeds** on the RTX 3050.
- Runs are resumable (a fold with `summary.json` is skipped). The loop retries after a GPU driver hang.

## Outputs
- `runs/exp024_r18_full_imgsplit_s{1,2,3}/` (local).
- `EXP-024-image-vs-patient-split/results.json`, `split_hashes.json`.
- Script: `scripts/eval_exp024.py`.

## Results (2026-12-22, run 21:17–22:38)
**Run.** 15 folds (3 seeds × 5), no driver hang or retry; about 26 min per seed. Results: `EXP-024-image-vs-patient-split/results.json`.

**Primary outcome: pooled out-of-fold balanced accuracy, 3,064 slices per arm.** CIs are from a paired patient-cluster bootstrap (2,000 resamples, seed 0).

| Arm | Balanced accuracy [95 % CI] | Δ vs A [95 % CI] |
|---|---|---|
| A, patient split (EXP-003) | 0.928 [0.903, 0.948] | — |
| B, image split s1 | 0.981 [0.972, 0.988] | +0.053 [0.035, 0.073] |
| B, image split s2 | 0.976 [0.966, 0.984] | +0.047 [0.032, 0.065] |
| B, image split s3 | 0.978 [0.969, 0.985] | +0.049 [0.032, 0.070] |
| **Mean of B** | — | **+0.050 [0.033, 0.069]** |

**Secondary outcomes.**

| Arm | Accuracy | Meningioma recall | Glioma recall | Pituitary recall | ECE raw / after TS | Test slices whose patient is in training |
|---|---|---|---|---|---|---|
| A | 0.938 | 0.860 | 0.955 | 0.970 | 0.022 / 0.016 | 0 % |
| B s1 | 0.984 | 0.966 | 0.991 | 0.986 | 0.009 / 0.008 | 99.5 % |
| B s2 | 0.979 | 0.955 | 0.987 | 0.985 | 0.007 / 0.007 | 99.4 % |
| B s3 | 0.980 | 0.959 | 0.985 | 0.989 | 0.007 / 0.004 | 99.1 % |

Best epochs: A [12, 15, 5, 44, 7]; B are later and steadier (13–30), consistent with a validation set that shares patients with training.

**Reading.**
- An image-level split raises balanced accuracy by about 5 points (0.928 → about 0.978) with the model, recipe and slice counts unchanged. The effect is consistent across all three split seeds, and every CI excludes zero.
- Meningioma, the hardest class under the patient split, gains most: +0.10 recall.
- Calibration also looks better under the image split (ECE about 0.008 vs 0.022). The leak inflates the calibration estimate as well as accuracy; it does not mean the model is better calibrated on new patients.
- About 99 % of image-split test slices come from a patient seen in training.
- The size is slightly above the range of Li & Oluwadare (+0.032 to +0.046 on the same cvind folds over four CNNs; our CI overlaps it) and below the 8-point accuracy gap of Badža & Barjaktarović (record-wise 96.56 % vs subject-wise 88.48 %).
- **Not a new finding.** It replicates known results inside our own pipeline, which is why the delivered system uses patient-wise folds.
- **Limits:**
  - one network (ResNet-18), full image only;
  - training seed fixed at 0; only the split seed varies;
  - arm A was trained earlier from the same config and code path, before the `split_unit` key existed (default `patient`).
