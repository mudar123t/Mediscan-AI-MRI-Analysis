# EXP-015: Do standard duplicate screens miss mirrored copies? (BDNeuro → Figshare)

**Status:** pre-specified 2026-12-05, before any result was computed. Kaggle data is not used.
**Requested by:** Kareem, 2026-12-05 (option a, after the novelty check in [research/2026-12-05-data-integrity-novelty-check.md](../research/2026-12-05-data-integrity-novelty-check.md)).

## Question
Published audits screen for duplicates with perceptual hashing (pHash) on the image as stored, without testing flips. One example is Asare 2026 (arXiv 2611.11793): pHash Hamming ≤ 6, then NCC ≥ 0.95 on 56 × 56 thumbnails. Would such a screen have found the 3,978 BDNeuro tumor images that our flip-invariant audit identified as copies of Figshare slices?

## Ground truth (from earlier, stored audits; not changed here)
- **Direct copies (1,682):** `audit == "duplicate"` in `data/processed/bdneuro_256/metadata.csv` (EXP-009; 64 × 64 Pearson correlation ≥ 0.96).
- **Mirrored or rotated copies (2,296):** the rows of `EXP-012-review-checks/mirrored_flags.csv` (EXP-012 B; best of the 8 dihedral transforms, correlation ≥ 0.96).
- **Clean (733):** the external test set. The 442 "ambiguous" images and the 1 flip-ambiguous image are reported separately.

## Screens compared (on the processed 256 × 256 images, the same for both datasets)
1. **S1, pHash only:** minimum Hamming distance to all 3,064 Figshare slices ≤ 6 (Asare's stage 1). Sensitivity thresholds: ≤ 4, ≤ 8, ≤ 10.
2. **S2, two-stage (Asare-style):** S1 candidate pairs that also have NCC ≥ 0.95 between 56 × 56 grayscale thumbnails.
3. **S3, S2 made flip-aware:** the same two stages, with the minimum taken over the 8 dihedral transforms of the BDNeuro image.

## Outcomes
- **Primary:** the detection rate of S2 among the mirrored copies and among the direct copies, as count / n and %, each with a 95 % Wilson interval.
- **Secondary:**
  - S1 at each threshold;
  - S3 detection rates;
  - the share of the 733 clean images flagged by each screen (possible false alarms or missed copies);
  - the transforms behind the S3-only detections.

## Hypothesis and decision rule
- **H:** S2 detects most direct copies but misses most mirrored copies.
- The claim "standard duplicate screens miss mirrored copies" is made only if the S2 detection rate on mirrored copies is below 50 % and the upper Wilson bound is below 50 %. Otherwise we report that S2 catches them and drop the claim.

## Limits
- This simulates the method, not Asare's pipeline. His reference set is the Kaggle composite, which may itself contain mirrored Figshare images; that could explain why his screen still found about 72 % [INFERRED, not tested].
- Preprocessing is ours (percentile clipping, 256²).
- One dataset pair only.
- CPU only; expected runtime is a few minutes.

## Run
`.venv/Scripts/python scripts/eval_exp015.py --out project-log/experiments/EXP-015-flip-blind-dedup`

## Results (2026-12-05; pre-spec commit `20d0958`; CPU, 1.5 min; `results.json`)
Group sizes matched the stored audits: 1,682 direct copies, 2,296 mirrored copies, 733 clean, 442 ambiguous, 1 flip-ambiguous.

| Group (n) | S1 pHash ≤ 6 | S2 two-stage (flip-blind) | S3 two-stage, flip-aware |
|---|---|---|---|
| Direct copies (1,682) | 1,649 (98.0 %) | **1,642 (97.6 %)** [96.8, 98.3] | 1,645 (97.8 %) |
| Mirrored copies (2,296) | 75 (3.3 %) | **0 (0.0 %)** [0.0, 0.2] | **2,296 (100 %)** [99.8, 100] |
| Clean (733) | 18 (2.5 %) | 0 | 0 |
| Ambiguous (442, already excluded) | 117 (26.5 %) | 39 (8.8 %) | 256 (57.9 %) |

- S1 on the mirrored copies at other thresholds: ≤ 4: 0.3 %; ≤ 8: 15.1 %; ≤ 10: 43.1 %. But ≤ 10 also flags 25.0 % of the clean images. The median flip-blind Hamming distance of a mirrored copy is 12.
- S3 detections by transform: flip_lr 1,928, flip_ud 368.
- **Decision rule met:** the S2 detection rate on mirrored copies is 0 %, with an upper bound of 0.2 % (< 50 %). The claim "a flip-blind duplicate screen misses mirrored copies" is supported.
- **Overall:** the flip-blind S2 finds 1,642 of 3,978 copies (41.3 %); the flip-aware S3 finds 3,941 (99.1 %).

## Conclusion
- A published-style duplicate screen would have left all 2,296 mirrored copies in the "external" set. The crop classifier would then have been reported at about 0.931 (the value measured before EXP-012 B) instead of 0.845.
- Testing the 8 dihedral transforms fixes this, with no false alarms on the clean images.
- Added to thesis §5.8, §8.1 and Appendix A (v0.5).
