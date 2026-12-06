# Session 2026-12-06: A1, build and validate the copy detector (EXP-016)

## Goal
Session A1 of [plan-A-B.md](../plan-A-B.md): write the detector (`src/mediscan/dedup/`), the runner `scripts/run_exp016.py` and the tests, then run the frozen EXP-016 protocol. The session ends at the A1 STOP gate.

## Actions
- Wrote `src/mediscan/dedup/`:
  - `transforms`: dihedral group, renderings, families F1–F9;
  - `panels`: gutter and 2 × 2 regions;
  - `pmcoa`: remote zip index and range fetch;
  - `embed`: SSCD, DINOv2 ViT-S/14, ResNet-50, shape bucketing, whitening;
  - `search`: pooled cosine, rules (i) and (ii);
  - `verify`: 64² dihedral correlation, SIFT + RANSAC + NCC;
  - `baselines` (B1–B5) and `metrics`.
- Also wrote `configs/exp016_detector.yaml` and `tests/test_dedup.py` (25 tests, all pass).
- EXP-016 amendment 1 (implementation notes) was written and committed before any sampling or embedding (`10e5aed`).
- PMC-OA index: 1,848,719 entries, all deflate-compressed; the central directory was read in 98 s [V]. Cached in `outputs/exp016/pmcoa_index.npz`.
- Weights:
  - SSCD `sscd_disc_mixup` torchscript, SHA-256 `9f26bd4c…db56`;
  - DINOv2 timm `vit_small_patch14_dinov2.lvd142m`, licence apache-2.0 per its Hugging Face card [V] (resolves the [U] in the pre-spec);
  - ResNet-50 torchvision IMAGENET1K_V1.
