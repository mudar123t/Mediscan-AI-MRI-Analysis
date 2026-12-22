# Fact check: deck v2 (`presentation/build/Mediscan_AI_v2.pptx`)

Checked 2026-12-22 against the logs. Every number on a slide (S) or in the speaker notes (N) is listed with its source file and line. Paths: `EXP-0xx` = `project-log/experiments/EXP-0xx-*.md`; `LM` = `project-log/research/literature-matrix.md`; `bib` = `project-log/research/references.bib`. Line numbers are as of 2026-12-22.

Status: **OK** = matches the source. **DERIVED** = computed from logged values (the formula is given). **CHANGED** = differs from the wording in the brief, with the reason. **UNVERIFIED** = no log entry; named in the brief only.

> Blinding: slide 4 shows the EXP-016 G2 ID pairs. Do not share this file with Mudar or İbrahim before their EXP-023 labels are committed.

## Slide 1: Hook (İbrahim)
| Number | Where | Status | Source |
|---|---|---|---|
| 93 % (= 0.931, crop model, fold mean, 3,030 BDNeuro images) | S, N | OK | EXP-012:93 ("On all 3,030 images the fold means were: crop32 0.931"); EXP-009 |
| "most of them mirrored" (2,296 of the 3,030) | N | OK | EXP-012:74 |

## Slide 2: Task (İbrahim)
| Number | Where | Status | Source |
|---|---|---|---|
| 3,064 slices, 233 patients, 3 types | N | OK | CLAUDE.md; EXP-001; EXP-003:31 |

## Slide 3: Image vs patient split (İbrahim)
| Number | Where | Status | Source |
|---|---|---|---|
| 0.978 (image split) | S, N ("about 0.98") | DERIVED: mean of 0.981 / 0.976 / 0.978 = 0.9783 | EXP-024:63–65 |
| 0.928 (patient split) | S, N | OK | EXP-024:62 (arm A); EXP-003:35 |
| +0.050 [0.033, 0.069] | S | OK | EXP-024:66 |
| per seed +0.053 / +0.047 / +0.049 | N (Q&A), B12 | OK | EXP-024:63–65 |
| 99 % of image-split test slices from a patient seen in training (99.5 / 99.4 / 99.1 %) | N, B12 | OK | EXP-024:73–75 |
| ECE 0.022 vs about 0.008 ("looks better calibrated") | N (Q&A), B12 | OK; wording per brief | EXP-024:72–75, :82 |
| Meningioma recall 0.860 → about 0.96 | N, B12 | OK | EXP-024:72–75 |
| Badža & Barjaktarović 2020: 96.6 % vs 88.5 % accuracy (record- vs subject-wise, 10-fold, augmented) | S, N | OK (rounded from 96.56 / 88.48) | bib:48 |
| Li & Oluwadare 2026 (preprint): +0.032 to +0.046, same cvind folds | S, N | OK | LM:58; bib:1398 |
| "slightly above that range" | S, N | OK (EXP-024:84 now says "slightly above"; an earlier version said "upper end"): +0.050 > +0.046 | EXP-024:66, :84; LM:58 |
| Uddin & Ferdouse 2026: 97.10 % vs 91.82 % | N (Q&A) | OK | LM:57 |

## Slide 4: IDs that appear to be the same person (İbrahim, PROVISIONAL)
| Number | Where | Status | Source |
|---|---|---|---|
| 49 matches in the first validation (49/552 = 8.9 %) | N | OK | EXP-016:153 |
| 43 of the 49 "looked like the same subject" | N | OK as wording; see note 1 | EXP-023:66; CHANGELOG.md:205 ("43/49 HN matches are real copies … hidden Figshare copies … shared MR… IDs") |
| 7 groups, one rater (9 ID pairs; 26 reviewed) | N | OK | EXP-016:230; EXP-023:5–11, :107 |
| 6 pairs shown; weak group MR040240B/D left out (16 inliers, NCC 0.86, 2 slice pairs) | S, N | OK | EXP-023:110; figure_pairs.csv row 7 |
| "Two of them even have unrelated ID numbers" (111710/97793, 97607/97737) | N | OK | figure_pairs.csv rows 1–2; EXP-023:107 |
| Second search: no new ID pairs (15 pass, all among the 26) | N | OK | EXP-023:158 |
| Effect on classification ≤ 0.005; 191 leaky test slices; Dice about +0.01 without them | S, N | OK | EXP-022:51, :64 |
| Folds in the figure labels | S | OK | figure_pairs.csv (fold_a, fold_b) |
| Figure | S | New file `presentation/figures/fig_duplicate_ids_v2.png` from `figure_pairs.csv` (non-weak pairs; for group 4 the pair with most inliers, E/G 59). Made by `scripts/make_presentation_figures_v2.py`. Original PNG untouched. | |

## Slide 5: Why we built it this way (Mudar)
| Number | Where | Status | Source |
|---|---|---|---|
| Tight box 0.875 (crop 0 px, **predicted** masks) | S, N | OK | EXP-003:40 |
| Box + 32 px 0.941 (crop 32 px, **predicted** masks) | S, N | OK; same mask source as 0.875 | EXP-003:46 |
| (expert masks: 0.881 → 0.954) | N, B10 | OK | EXP-003:39, :45 |
| Router 0.935 | S, N | OK | EXP-014:39; EXP-006:54 |
| Average 0.949; difference +0.013 [+0.005, +0.022] | S, N | OK | EXP-014:40, :42 |
| Always answer: about 4 wrong per 100 | S, N | DERIVED: 1 − 0.958 = 0.042 | EXP-014:92 ("0.958 on all slices") |
| Refer about 9, about 2 wrong per 100 | S, N | OK / DERIVED: 8.8 %; (1 − 0.0881) × (1 − 0.9764) = 2.15 % | EXP-020:70; results.json `main|average|a0.1|M1|referral`, `acc_answered` |
| Standard rule (M0, α 0.10): 10.1 % referred, 98.4 % correct when answering, 1.4 wrong per 100 | N (Q&A), B11 | OK / DERIVED: (1 − 0.1005) × (1 − 0.9840) = 1.44 % | EXP-020:69; results.json `main|average|a0.1|M0|*` |
| Cheng 2015: 83.54 % → 88.19 % | N (Q&A) | OK | LM:27 |

## Slide 6: Results next to published work (Mudar)
| Number | Where | Status | Source |
|---|---|---|---|
| Cheng et al. 2015: patient-wise 5-fold, accuracy 91.3 % | S, N | OK (91.28 %) | LM:22, :27 |
| Deepak & Ameer 2019: patient-wise 5-fold, accuracy 98 % | S, N | OK | LM:28; bib:29 |
| Li & Oluwadare 2026 (preprint): same cvind test folds, 4 CNNs, BA 0.925–0.946 | S, N | OK (0.9246–0.9456); training setups differ | LM:58 |
| Ours: BA 0.949; accuracy 95.8 % | S, N | OK | EXP-014:40, :92 |
| Avazov et al. 2024: patient-wise 80/20, Dice 0.93 | S, N | OK; "one split" is **INFERRED** from "patient 80/20" (no CV mentioned in LM) | LM:29 |
| Ours: Dice 0.795 (slices without fold leakage); 0.786 all slices | S, N | OK | EXP-022:56, :65 |
| Glioma 0.69 vs meningioma 0.89 Dice | N (Q&A) | OK | v1 deck slide 5 notes; EXP-002 |
| "Not a ranking"; no "best published result" | S, N | wording rule | brief |

## Slide 7: What simple checks miss (İbrahim)
| Number | Where | Status | Source |
|---|---|---|---|
| Hash check, no flips: 0 of 2,296 mirrored copies [Wilson 0.0, 0.2 %] | S, N | OK | EXP-015:46 |
| With flips: 2,296 of 2,296 | S, N | OK | EXP-015:46 |
| 0 false alarms on the 733 clean images | N | OK | EXP-015:47 |
| 84 % of 5,154 tumour images are copies (4,337) | S, N | OK | presentation/fact-check.md #45 (1,682 + 2,296 + 359; EXP-009, EXP-012, EXP-016) |
| Crop model 0.931 → 0.756 | S, N | OK | EXP-012:93 (0.931, 3,030); EXP-022:37 (0.756, 374) |
| 0.845 on 733 | N | OK | EXP-012:91 |
| Delivered system 0.721 on 374 | N | OK | EXP-022:37 |
| ≥ 229 of 233 patients (mirrored copies only) | N | OK | EXP-012:77; fact-check.md #46 |
| Pictured pair: BDNeuro row 2970 = Figshare row 689 (patient 99089, meningioma), left-right flip, correlation 0.99994, pHash distance 12 (screen threshold ≤ 6) | S (source line), N | OK | EXP-012-review-checks/mirrored_flags.csv; `data/processed/bdneuro_256/metadata.csv` `phash_min_dist_figshare`; EXP-015:15 (threshold ≤ 6) |
| Prior work: Asare 2026 (flip-blind hash), Uddin & Ferdouse 2026 (flip-aware, 79.0 %), Farhan et al. 2026 (submitted) | S (credit), N | OK | LM:38, :56, :57 |
| GitHub audit SamiiN13/brain-tumor-seg-cls-audit | N only | **UNVERIFIED**: named in the brief; not in any project log and not opened | brief |

## Slide 8: Engineering (İbrahim; reused from v1 slide 7)
| Number | Where | Status | Source |
|---|---|---|---|
| 150 tests; 71 % of 2,475 statements | S, N | OK | thesis-plan.md:197, :199; fact-check.md (v1) |
| 40 scripts; 14 ADRs; plans committed before runs | S, N | OK | v1 fact-check rows for slide 7; `project-log/decisions/`; EXP-012/018/022 line 3 |

## Slide 9: Referral (Mudar)
| Number | Where | Status | Source |
|---|---|---|---|
| 8.8 % referred [6.8, 11.3] → "9" | S, N | OK | EXP-020:70; results.json `M1|referral` 0.0881 [0.0684, 0.1131] |
| 97.6 % correct when answering [96.0, 98.8] | S, N | OK | results.json `M1|acc_answered` 0.9764 |
| 2 wrong per 100 | S, N | DERIVED: (1 − 0.0881) × (1 − 0.9764) = 0.0215 | as above |
| 89 correct per 100 | S, N | DERIVED: 100 − 8.8 − 2.2 = 89.0 (equals 0.9119 × 0.9764 = 0.8904) | as above |
| Coverage 0.890 vs 0.90 target; meningioma 0.869, lower bound 0.79 | N | OK | EXP-020:70 |
| α 0.05: 5.5 % referred, 3.5 % wrong | N, B11 | OK | CHANGELOG.md:77; fig_referral README row |
| Title says "slices", not "scans" | S | **CHANGED**: the brief said "out of 100 scans"; every number is per 2D slice | EXP-020 |

## Slide 10: Live demo (Mudar) and hidden slides 11–14
Unchanged from v1 (slides 11–15 of `Mediscan_AI_final.pptx`); numbers checked in `presentation/fact-check.md` (98 %, 59 %, 0.90, 0.76, 0.795, 8.8 %, 2.2 %, slice 60 correlation 1.000).

## Slide 15: Contributions (İbrahim)
| Number | Where | Status | Source |
|---|---|---|---|
| 0.733 → 0.949 | S, N | OK | EXP-003:34; EXP-014:40 |
| 0.519 → 0.795 | S, N | OK | EXP-022:56–57 |
| 84 % copies; ≥ 229 of 233 patients | S, N | OK | as slide 7 |
| 96 % of edited copies found (recall 0.961) | S | OK | EXP-016 (repaired detector); v1 fact-check |
| 9 referred / 2 wrong per 100 | S, N | as slide 9 | |
| Credit line no longer says that measuring the score inflation is ours | S | **CHANGED** from v1 (wording rule: not the only ones) | brief |

## Slide 16: Limits + closing line (İbrahim)
| Number | Where | Status | Source |
|---|---|---|---|
| Outside images: 0.721 full system, 0.756 crop model (374 BDNeuro images not copies of Figshare) | S, N | OK | EXP-022:37 |
| Referral coverage 0.535 on the 374; 0.265 worst synthetic condition | N | OK | EXP-020:101; v1 B3 notes |
| 338 copy other Kaggle sets; 5 fully new | N | OK | v1 deck notes; PLAN.md wording rules |

## Backup slides (B1–B12)
| Slide | Numbers | Status | Source |
|---|---|---|---|
| B1 Router | 0.928 / 0.941 / 0.935 / 0.949; +0.013 [+0.005, +0.022]; 0.607 vs 0.594 | OK | EXP-014:37–42, :52, :66 |
| B2 MedSAM | Dice 0.785 vs 0.593; AUROC 0.899 vs 0.717 | OK | EXP-011:59, :69, :72 |
| B3 PMC-OA | 1,848,719 / 14,333 / 46 / 44; ≥ 20 slices (0.65 %), 18 patients; 4 from the 2012 paper; ≈ 286 [131, 613] missed; κ 0.959 | OK | EXP-017; HANDOFF.md:43; v1 slide 9 (fact-checked) |
| B4 Statistics | 2,000 resamples; 191 slices; ≤ 0.005; 0.786 → 0.795 | OK | EXP-022:51, :56, :64 |
| B5 Damage | 0.594 vs 0.535; 0.581; 13 conditions; 0.265 / 0.004 | OK | v1 B3 (fact-checked); EXP-014; EXP-020 |
| B6 Detector | 0.614 / 0.728 / 0.774 / 0.961; 8.9 % = 49/552; 359 of 733; 0.598 | OK | EXP-016:153, :162–165, :229 |
| B7 Engineering | 150, 71 %, 2,475; 6.1 h / 4.1 h / 3.2 h; 150 / 240 ms; 1.3–2.1 s | OK | v1 B5 (fact-check.md #122) |
| B8 MedSAM exposure | ≤ 4.1; +0.001 [−0.039, +0.041] | OK | EXP-018:140; results-summary |
| B9 84 % breakdown | 1,682 / 2,296 / 359 / 443 / 374; 4,337; 229 | OK | fact-check.md #45, #126 |
| B10 Context ring | 0.870 / 0.881 / 0.928 / 0.939 / 0.954; predicted 0.849 / 0.875 / 0.913 / 0.927 / 0.941 | OK | EXP-003:36–46 |
| B11 Alpha | 5.5 vs 8.8 %; 3.5 vs 2.2 %; M0 10.1 % / 98.4 % / 1.4 | OK | EXP-020; CHANGELOG.md:77 |
| B12 Split details | as slide 3; accuracy 0.938 / 0.984 / 0.979 / 0.980; ECE after TS 0.016 / 0.008 / 0.007 / 0.004 | OK | EXP-024:72–75 |

## Notes
1. **"43 looked like the same subject".** EXP-023:66 uses this wording; CHANGELOG.md:205 describes the 43 as "real copies": hidden Figshare copies in the "clean" BDNeuro set **and** shared `MR…` IDs. A hidden copy of a slice of the same person is also "the same subject", so the wording is not false, but the 43 are not all different-ID same-person pairs. The deck says only "43 looked like the same subject" (as instructed) and B6 says "most were real, hidden copies … and some patient IDs appear to be the same person".
2. **Two-rater review.** Slide 4 is marked PROVISIONAL on the slide (red badge) and in the notes. If EXP-023 does not confirm a group, change the figure (rerun `scripts/make_presentation_figures_v2.py` after editing the pair list) and the notes.
3. **Not used:** "0 of 552" as evidence for the ID finding (it appears only on B6 as the detector's post-repair result, with a note saying so); Li & Oluwadare's masking result; any claim that they checked same-person pairs by eye.
