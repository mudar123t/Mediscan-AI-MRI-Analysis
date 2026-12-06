# Session 2026-12-06: A3, stage-2 verification and tracing (EXP-017), first half

**Goal:** session A3 of [plan-A-B.md](../plan-A-B.md): stage-2 verification, blinded review sheet, tracing, RQ1 counts, MDE. Started by Kareem ("do session A3").

## Actions (local time)
- ~19:00 Read HANDOFF, plan, EXP-017 pre-spec, EXP-016 verification code (`run_exp016.verify_pairs`, `pair_verified`, `repair_exp016`).
- Amendment 5 (A3 details) written and committed **before any stage-2 result** (`6a7905b`).
- New code: `src/mediscan/dedup/stage2.py`, `tests/test_dedup_stage2.py` (5 tests; 31 dedup tests pass), `scripts/run_exp017_verify.py` (steps dbprep / verify / sheet / trace / count; resumable parts). Commit `1ff0e02`.
- dbprep 6.8 min (6,023 DB images rendered as in the scan). Verify ≈ 57 min (24 parts × ~143 s; estimate was 16 min). A pandas bug (`ver.corr` is a method) broke the final merge once; fixed, resumed from the cached parts.
- Review page built (529 items). Decoy builder fixed before use (same-MR-base PIDs = one subject).
- Europe PMC trace: first call got HTTP 503, retry worked (21/21 articles). Only public PMC IDs were sent.
- Count: found the amendment-5 merge flaw (neighbouring slices linked) → three merge modes computed.

## Findings (provisional, automatic)
- 46 PMC images verified (200 pairs), all by local SIFT; 21 articles, 2012–2022.
- Figshare: 20 slices / 18 of 233 patients; Nickparvar 21 images (0.96 % with no merge); BRISC 0; BDNeuro 1.
- Only 1/46 captions credits a dataset.
- MDE 0.21 (full) / 0.16 (crop32) ≫ 0.05 → PMC-OA exposed-vs-unexposed arm not powered.
- Earliest matches (2012 Figshare, 2014–15 Nickparvar) may be the image sources, not copies [I].

## Outcome
First half of A3 done; **STOP: waiting for human labels** and Kareem's decisions (see HANDOFF open questions). Details: [EXP-017](../experiments/EXP-017-pmcoa-scan.md) part 3.
