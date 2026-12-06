# ADR-0014: EXP-017 A3 decisions (merge rule, decoys, A3 → A4)

- **Date:** 2026-12-06
- **Status:** accepted. Kareem: (2) "go with your recommendation", (3) "yes", (4) "lets decide according to what changed".

## Context
- Amendment 5 merged within-set duplicates with rule (a) (64² dihedral correlation ≥ 0.96). In A3 this rule turned out to link **neighbouring slices**: all 96 Figshare rule-(a) edges fail the G1 strong SIFT test; it chains Nickparvar "notumor" images (component of 81).
- The first decoy draft paired Figshare PIDs with the same MR base (e.g. MR049453 / MR049453B), which may be one patient.
- Reviewed result (single rater): 44 confirmed PMC copies; Figshare 20 slices / 18 of 233 patients, the same as the provisional count. MDE 0.209 (ResNet-18 full) / 0.164 (crop32).

## Decision
1. **Within-set merge = "strong":** a rule-(a) edge counts only if the pair is also a G1 *strong* copy (≥ 50 inliers, NCC ≥ 0.97, overlap ≥ 0.40; the amendment-4 attribution rule). The "none" and amendment-5 versions are reported beside it. Only the Nickparvar denominator is affected (684 / 2,178 / 531).
2. **Decoys:** Figshare PIDs with the same MR base count as one subject (stricter than amendment 5). Accepted.
3. **A3 → A4 (amendment 1 power rule): the PMC-OA exposed-vs-unexposed arm is not run.** MDE 0.209 ≫ 0.05, and nothing changed for Figshare after the review. Scaling the SE by 1/√n_E, MDE ≤ 0.05 would need about 18 × (0.209/0.05)² ≈ 315 exposed patients, more than Figshare's 233, so even the estimated stage-2 misses cannot change this. **A4 designs the documented-exposure arm (MedSAM, Figshare in its development data) and the perturbation probe.**

## Consequences
- RQ1 is reported as the confirmed count (lower bound) with the stage-2 miss estimate, and the tool.
- The A4 pre-spec (EXP-018) uses decision 3.
- The single-rater fallback (amendment 2) applies: intra-rater re-label of 106 items (≥ 1 day later) before EXP-017 is final.
