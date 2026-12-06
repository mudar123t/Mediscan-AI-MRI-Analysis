# Session 2026-12-06: A2, PMC-OA scan (EXP-017 stage 1)

**Goal:** session A2 of [plan-A-B.md](../plan-A-B.md): scan PMC-OA with the repaired EXP-016 detector, after copy-auditing the query sets; STOP before A3. Kareem had approved the long run in advance and delegated the open decisions ("do what is better").

## Actions (times local, +03:00)
- 14:30 Disk check: C: 101 GB free → download, not stream. `images.zip` (22,746,087,463 bytes) and `pmc_oa.jsonl` downloaded into `dataset/external/pmc_oa/` with `huggingface_hub` at the pinned revision; both SHA-256 values match the HF LFS hashes [V].
- 14:40 EXP-017 amendment 4 written and committed **before any audit or scan result** (`4043e6d`): frozen repaired detector, DB composition, attribution rule (strong → attributed copy; borderline → excluded, A3 review; none → kept), A3 check of 20 strong pairs per set, run details. Code: `src/mediscan/dedup/querysets.py`, `scripts/audit_exp017_querysets.py`, `scripts/run_exp017_scan.py`, `scripts/run_exp017_scan.sh`, `configs/exp017_scan.yaml`, `tests/test_exp017.py` (5 tests pass).
- 14:33–15:07 Attribution audit (34 min). Scan DB 6,023 images. Committed `b4ae695`.
- 15:10 DB embedded with DINOv2 (6,023 × 8, 151 s); one-chunk smoke test (52 s/chunk, 46 images ≥ τ1 in the first 10k).
- 15:13–18:29 Full scan via the retry wrapper; no retry needed; merge wrote `candidates.csv.gz` and `scan_summary.json`.

## Findings
- Figshare coverage by the Kaggle composites: Nickparvar 98.6 %, BRISC 93.2 % (Uddin & Ferdouse 2026: 99.1 %, 93.8 %).
- Nickparvar contains the same Figshare slice up to 5 times (Training and Testing, plus `*-aug-*` files).
- **336/374 "truly clean" BDNeuro images are copies of non-Figshare Nickparvar images**; only 5 are new with respect to all sets [automatic; A3 sample review].
- Nickparvar has 7,200 images [V], not 7,023.
- Scan: 0 undecodable of 1,848,719; 14,333 candidate images / 94,753 pairs for stage 2; 238,548 PMC articles, PMC212319–PMC9436625.
- The HF repo holds `checkpoint.pt` (2.39 GB), probably PMC-CLIP weights [I] → relevant for A4.

## Outcome
A2 done; **STOP before A3** (plan). Details: [EXP-017](../experiments/EXP-017-pmcoa-scan.md), results parts 1 and 2.
