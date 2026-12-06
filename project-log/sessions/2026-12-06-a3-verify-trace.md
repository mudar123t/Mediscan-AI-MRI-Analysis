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

## Second half (same day, after Kareem's labels)
- Kareem labelled all 529 items alone (İbrahim not involved) → single-rater fallback; answered: merge = recommended "strong", stricter decoys yes, A4 "decide according to what changed" → ADR-0014.
- CSV bug: labels with a comma were not quoted; re-read by first comma (529/529), page fixed.
- Reviewed counting (`--step count --final`): 44/46 verified confirmed; Figshare unchanged (20 slices, 18 patients); 20 articles; stage-2 miss 6/300 → ≈ 286 [131, 613] missed copies, mostly tumour-free images (two look stretched [I]).
- A3 → A4: MDE 0.209 ≫ 0.05 and cannot reach 0.05 even with all 233 patients exposed → documented-exposure arm (MedSAM) + perturbation probe.
- Intra-rater re-label sheet built (`outputs/exp017/relabel/review.html`, 106 items, new IDs, own storage key); to be done ≥ 1 day later.

## Closing (23:10–23:40)
- Re-label received (same evening, deviation from "≥ 1 day"): intra-rater κ 0.959 (104/106).
- Kareem: exploratory check "if it is better and cheap go for it" → amendment 6 committed first (`a37da1d`); gate on labelled pairs failed (1/6 misses recovered) → not run on all candidates (≈ 1 min spent).
- Kareem: direction-of-copying check "yes" → Europe PMC core metadata for the 6 pre-2020 articles: the 2012 Figshare match is the creators' own paper (Yang W, Feng Q, Southern Medical University) [I]; 2014–2017 Nickparvar matches are case reports that predate the Kaggle set (paper → dataset) [I].
- HANDOFF rewritten for a clean A4 start; plan-A-B A3 marked done; thesis-plan §10 item 11 added.

## Outcome
**A3 done.** Next: A4 (EXP-018 pre-spec) per ADR-0014.
