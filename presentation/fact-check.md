# Fact check: Mediscan_AI_final.pptx (27 slides) + demo-script.md

Checked 2026-12-16 against `project-log/experiments/EXP-*.md` and their JSON files, `results-summary.md`, `presentation-bank.md`, `HANDOFF.md`, `thesis-plan.md`, `research/literature-matrix.md`, `research/2026-12-05-data-integrity-novelty-check.md`, `docs/thesis/src/ch4.md`, `ch6.md`, `front.md`, `README.md`. Slide text and speaker notes were taken from the pptx XML, and the figure numbers from the renders in `presentation/build/render/`.

**Summary: 131 items checked. 92 OK · 37 FIX · 2 REMOVE.** No number in the deck is wrong. The risks are wording: novelty claims, "our own data" and "new hospital", the 229-patient scope, and the conformal "promise".

Verdicts: **OK** means the value is in the cited file. **FIX** means the number is right but the wording overclaims or is imprecise, or the claim is not in any project file. **REMOVE** means the claim is not supported.

---

## Slide 1 (hook)
| # | Item | As written | Verdict | Correct value / wording | Source |
|---|---|---|---|---|---|
| 1 | Authors | Mudar Shawakh · İbrahim Gökdemir | OK | | `docs/thesis/src/front.md:14`, `ch7.md:21` |
| 2 | Supervisor | Dr. Cumali Türkmenoğlu | OK | | `docs/thesis/src/front.md:16` |
| 3 | Affiliation | Dept. of Software Engineering · Fatih Sultan Mehmet Vakıf University · 2026 | OK | | `docs/thesis/build/build.js:204-206` |
| 4 | Headline score | 93 % | OK | Crop-32 classifier, 0.931 balanced accuracy, mean of 5 fold models, 3,030 images | EXP-009.md results table; `EXP-009-external/results.json` |
| 5 | Data origin | "93 % on a 'new' hospital's images" | **FIX** | The project files describe BDNeuro as coming from a Bangladesh hospital (`research-summary.md:47`, "different hospital" in `literature-matrix.md` row 27). But ≥ 84 % of its tumour images are Figshare copies, and Figshare comes from Nanfang Hospital and Tianjin Medical Univ. General Hospital (`00-project-understanding.md:79`). So the images are not "a hospital's". Use: **"93 % on a public 'external' dataset."** | as cited |
| 6 | Copies | "Most were copies of ours." | **FIX** | The number is right: of the 3,030 images behind 93 %, 2,296 mirrored + 359 hidden = 2,655 (88 %) are Figshare copies. "Ours" is not: Figshare is a public dataset. Use: **"Most were copies of the dataset we trained on."** | EXP-012 `results_b.json`; EXP-016 `thresholds_repair.json`; EXP-022 C1 |
| 7 | Notes | "a public dataset from a different hospital" | **FIX** | "a public dataset published as a separate collection, said to come from another hospital" | as in #5 |
| 8 | Notes | "copies …, some of them mirrored" | **FIX** | 2,296 of the 3,030 images were mirrored, so say "**most of them mirrored**" | EXP-012.md Results B |
| 9 | Notes | "We tested our system … scored 93 %" | **FIX** | The 93 % is the crop-32 classifier, not the delivered averaging system. Say "our classifier". | EXP-009.md; EXP-014.md:82 |
| 10 | Notes footer | 93 % = 0.931, crop classifier, 3,030 BDNeuro images (EXP-009) | OK | | EXP-009.md |

## Slide 2 (task)
| # | Item | As written | Verdict | Correct value / wording | Source |
|---|---|---|---|---|---|
| 11 | Dataset | Figshare (Cheng et al.), T1-CE | OK | | CLAUDE.md; `00-project-understanding.md:79` |
| 12 | Counts | 3,064 slices · 233 patients · 3 types | OK | | results-summary EXP-001 row |
| 13 | Pipeline | U-Net outline → CNN type → answer or refer | OK | | EXP-020.md:19; README demo section |
| 14 | Notes | "each with an outline drawn by a doctor" | **FIX** | No project file says who drew the Figshare masks. Say "**an expert outline provided with the dataset**", or verify in Cheng 2015 and add it to the log. | not found in any project file |
| 15 | Notes | "the three are treated very differently" | **FIX** | Unsourced in the project. Keep it general ("they need different treatment plans") or cite a clinical source. | not found |
| 16 | Notes | committee said the idea is common | OK | | CLAUDE.md "Project" |
| 17 | Picture note | Figshare row 9, fold 3, meningioma, expert outline | OK | | `presentation/figures/README.md`; presentation-bank.md:49 |

## Slide 3 (audit)
| # | Item | As written | Verdict | Correct value / wording | Source |
|---|---|---|---|---|---|
| 18 | Title / big number | "half of our old test set" / 60 of 110 | OK | 55 % | EXP-000.md:11,17; `00-project-understanding.md:168` |
| 19 | Full-image classifier | 100 % vs 80 % | OK | 1.000 (n 60) vs 0.800 [0.670, 0.888] (n 50) | EXP-000.md:34 |
| 20 | Tumour-region classifier | 92 % vs 46 % | OK | 0.917 vs 0.460 [0.330, 0.596] | EXP-000.md:36 |
| 21 | Notes | 91 % would have been reported | OK | 0.909 | EXP-000.md:34 |
| 22 | Notes | 43 of 50 clean images from training patients | OK | | `00-project-understanding.md:172` |
| 23 | Notes | 46 % vs majority class 44 % | OK | | EXP-000.md:46 |

## Slide 4 (patient-wise rebuild)
| # | Item | As written | Verdict | Correct value / wording | Source |
|---|---|---|---|---|---|
| 24 | Title + big text | "no patient is ever seen twice" / "0 shared" | **FIX** | 0 patient **IDs** span folds. But a later check found 7 subjects stored under two IDs, which makes 191 test slices leaky. Use: "**no patient ID is in two folds**". Big text: "0 shared IDs", with a footnote "7 subjects with 2 IDs found later: backup B2". | `00-project-understanding.md:172`; EXP-022 C2 |
| 25 | | 233 patients · 5 folds | OK | | EXP-001; cvind |
| 26 | | 150 automated tests | OK | | `docs/thesis/src/ch4.md:67`; thesis-plan.md:197 |
| 27 | | 71 % code coverage | OK | 71 % of 2,475 statements (pytest-cov) | `ch4.md:87` |
| 28 | | fixed seeds · saved configs | OK | | CLAUDE.md conventions; EXP-022 header (seed 0) |
| 29 | Notes | "Every result in this talk comes with a 95 % CI, computed by resampling patients, not images" | **FIX** | Not true for every result. The BDNeuro CIs resample images (the dataset has no patient IDs), the detector CIs are Wilson intervals, and several headline numbers on the slides have no CI. Use: "**Every Figshare result has a 95 % CI from resampling patients; BDNeuro has no patient IDs, so there we resample images.**" | EXP-009.md "Limitation"; EXP-016:146 |
| 30 | Notes | semester-1 conversion flipped every image across its diagonal | OK | | presentation-bank.md:14; EXP-001 |
| 31 | Notes Q&A | 7 subjects, 191 slices, ≤ 0.005 | OK | | EXP-022 C2 |

## Slide 5 (segmentation)
| # | Item | As written | Verdict | Correct value / wording | Source |
|---|---|---|---|---|---|
| 32 | Headline | 0.519 → 0.795 | OK | 0.5188 / 0.7948 on non-leaky slices | EXP-022 `results_c2.json` `exp002a|dice|nonleaky`, `exp002c|dice|nonleaky` |
| 33 | Figure CI | [0.773, 0.816] | OK | | `results_c2.json` |
| 34 | Subtitle | same patients, 5 folds, no fold leakage | OK | | EXP-022 C2 |
| 35 | Notes | most of the gain from the recipe; encoder "a little more" | OK | +0.250 vs +0.027 | presentation-bank.md:16 |
| 36 | Notes | glioma 0.69 vs meningioma 0.89 | OK | all-slice values (labelled as such in the notes) | presentation-bank.md:17 (EXP-002c) |
| 37 | Footnote | all slices 0.508 → 0.786 | OK | | EXP-022 C2 table |

## Slide 6 (context)
| # | Item | As written | Verdict | Correct value / wording | Source |
|---|---|---|---|---|---|
| 38 | Headline | 0.733 → 0.949 | OK | | results-summary EXP-003 row; EXP-014.md:40 |
| 39 | Figure bars | 0.733 / 0.928 / 0.941 / 0.949 | OK | | results-summary EXP-003; EXP-014.md:37-40 |
| 40 | Notes | CI 0.93–0.97 | OK | [0.926, 0.966] | EXP-014.md:40 |
| 41 | Subtitle | tumour + 32 px averaged with the full image | OK | | EXP-014 (average policy) |
| 42 | Notes | dataset authors saw the same effect in 2015 | OK | Cheng 2015: 83.5 → 88.2 % | presentation-bank.md:12; literature-matrix #1 |
| 43 | Notes | step-by-step 0.870 → 0.954 (expert masks) | OK | | presentation-bank.md:19 |

## Slide 7 (discovery)
| # | Item | As written | Verdict | Correct value / wording | Source |
|---|---|---|---|---|---|
| 44 | Title | "A public "external" test set was 84 % copies of our own data" | **FIX** | Figshare is a public dataset, not "our data". The 84 % is of all of BDNeuro's tumour images, not of its official test split (that split is 33 % direct copies). Use: "**A public "external" dataset: 84 % of its tumour images are copies of the dataset we trained on**". | EXP-009.md (33 %); EXP-012/016/022 |
| 45 | Big number | 84 %, 4,337 of 5,154 | OK | 1,682 + 2,296 + 359 = 4,337; 4,337 / 5,154 = 84.1 % | EXP-009.md; EXP-012 `results_b.json`; EXP-016 `thresholds_repair.json` |
| 46 | Patients | "traced to 229 of our 233 patients" | **FIX** | 229 is the patient count of the **2,296 mirrored copies only** (`results_b.json` `flagged_patients` = 229). The direct copies match 215 patients, and no union over all 4,337 copies is stored. Use: "**traced to at least 229 of Figshare's 233 patients**" or "the mirrored copies alone trace to 229 of 233". | EXP-012 `results_b.json`; EXP-009.md (215) |
| 47 | Chain | 0.931 → 0.845 → 0.756 | OK | crop-32 fold means on 3,030 / 733 / 374 images | EXP-009; EXP-012 B; EXP-022 C1 |
| 48 | Reference line vs delivered | dashed 0.941; label "0.721 delivered system"; notes "23 points" | OK | Consistent: the crop is compared with the crop (0.941 vs 0.756) and the delivered system with the delivered system (0.949 − 0.721 = 0.228). The notes explain this. Say "23 points" only with the delivered pair. | EXP-003; EXP-014; EXP-022 C1 |
| 49 | Footer | "Confirms two 2026 audits (Asare; Uddin & Ferdouse)" | OK | | literature-matrix rows 12, 31; thesis-plan §10.1 |
| 50 | Footer | "New here: patient tracing, measured effect" | **FIX** | "Measured effect" is too broad. Asare measured the accuracy drop after deduplication (94.5–95.6 → 90.3–91.7 %). Uddin measured patient vs image splits (91.82 vs 97.10 %). Farhan et al. 2026 (submitted) used a duplicate-screened BDNeuro test and is not cited on the slides. What thesis-plan says stays ours is narrower. Use: "**Adds: tracing to Figshare patients, and how much the copies inflated a Figshare-trained model's external score (0.93 → 0.76).**" Whether Uddin traced patients is not recorded (INFERRED that they did not). | thesis-plan.md:172; literature-matrix rows 12, 30, 31; novelty-check 2026-12-05:18 |
| 51 | Notes | BDNeuro published 2026 as a separate collection | OK | Hira et al. 2026, Mendeley, DOI 10.17632/zwr4ntf94j.7 | EXP-009.md:11 |
| 52 | Notes | exact → 0.93; mirrored, mostly left-right → 0.85; rotated/stretched/cropped → 0.76 | OK | left-right 1,928 of 2,296 | EXP-012 B; EXP-022 C1 |
| 53 | Notes | "A normal duplicate check cannot see a flipped image." | **FIX** | Uddin's audit was flip-aware. Use: "**A plain hash check, like the one earlier audits such as Asare's used, misses all 2,296 mirrored copies.**" | EXP-015 (thesis-plan §10.2); literature-matrix row 31 |
| 54 | Notes | "84 % … copies of our development data" | **FIX** | "copies of Figshare, the dataset we developed on" | as #44 |
| 55 | Notes | "Two other groups **published** similar findings" | **FIX** | Asare is an arXiv preprint under review; Uddin & Ferdouse is peer-reviewed; Farhan et al. (submitted) also overlap. Use: "Two other groups reported this in 2026, one peer-reviewed and one preprint, and a third study overlaps." | literature-matrix rows 12, 30, 31 |
| 56 | Notes | "What we add is the tracing … and the measurement of how much the copies inflated a real score" | **FIX** | Same as #50: add "**for a model trained on Figshare, on an external test**". | as #50 |
| 57 | Notes | 374 images → 0.72; about 23 points | OK | 0.721; 0.949 − 0.721 = 0.228 | EXP-022 C1 |
| 58 | Notes | 338 copy other Kaggle sets; 5 fully new; 443 unclear | OK | 442 + 1 = 443 unclear | EXP-022 C1; EXP-009.md; EXP-012 B |

## Slide 8 (copy detector, PMC-OA)
| # | Item | As written | Verdict | Correct value / wording | Source |
|---|---|---|---|---|---|
| 59 | Corpus | 1.85 million figures; 1,848,719 (PMC-OA) | OK | all embedded, 0 undecodable | EXP-017.md:11,142 |
| 60 | Recall | 96 % of edited copies found | OK | 0.961 (2,582/2,688), Wilson [0.953, 0.967], after the one repair round. The first run gave 0.967. The copies are synthetic edits. | EXP-016.md:146, 243 |
| 61 | False alarms | 0 between slices of different patients | OK | 0/552 look-alike slices from 20 patients, Wilson [0, 0.69 %]. 10 same-subject matches were not counted as false. Better: "0 of 552". | EXP-016.md:244 |
| 62 | Funnel | 14,333 candidates · 46 verified · 44 confirmed | OK | 44 confirmed by one rater; PPV 44/46 | EXP-017.md:146,178,184; `counts_reviewed.json` |
| 63 | Result | "20 of our 3,064 slices (0.65 %), from 18 patients" | **FIX** | The numbers are right, but they are a **lower bound**: stage 2 misses about 286 copies [131, 613], mostly tumour-free, and 4 of the 20 slices come from the dataset creators' own 2012 paper. Use "**at least 20 …**" and drop "only" in the notes. | EXP-017.md:185,191; thesis-plan §10.11 |
| 64 | Notes | thousands of self-edited copies | OK | 2,688 test positives (3,600 per half before removal) | EXP-016.md:21,243 |
| 65 | Notes | "That is the trap other tools fall into." | **FIX** | Name the source: "the trap Xu, Wu & Ryu 2026 report". | EXP-016.md:8 |
| 66 | Notes | "about three hours on our laptop GPU" | **FIX** | 3.24 h GPU stage 1, plus about 57 min of CPU verification (stage 2). Say "about three hours of GPU search plus an hour of checking". | EXP-017.md:143,155 |
| 67 | Notes | only 1 of 44 captions names a dataset | OK | | EXP-017.md:198 |
| 68 | Notes | PMC-OA is used to train medical AI models | OK | Marked [I] in the source; PMC-CLIP is an example | EXP-016.md:52 |
| 69 | Notes | copying between datasets is a bigger threat than through papers | OK | | paper-outline-A.md:11 |
| 70 | Notes footer | 0.961 [0.953, 0.967]; 0/552; 3.24 h | OK | | EXP-016; EXP-017 |

## Slide 9 (referral)
| # | Item | As written | Verdict | Correct value / wording | Source |
|---|---|---|---|---|---|
| 71 | 89 / 9 / 2 per 100 | derived | OK | referred 0.0881; wrong (1 − 0.0881) × (1 − 0.9764) = 0.0215; correct 0.890 | EXP-020 `results.json` `in_distribution/main|average|a0.1|M1|referral`, `acc_answered` |
| 72 | When it answers | 97.6 % correct | OK | 0.9764 [0.960, 0.988]; adding the CI is recommended | same key |
| 73 | Setting | α 0.10, delivered system, per-class (M1) | OK | | EXP-020.md:70; presentation-bank.md:46 |
| 74 | Notes | calibrated on patients the model has not seen | OK | fitted on each fold's validation split | EXP-008.md:13-15; EXP-009.md |
| 75 | Notes | "this promise holds on data like our training data" | **FIX** | Only the **marginal** coverage target is met in distribution (0.890 vs 0.90). Per-class coverage is **not** certified: meningioma 0.869, lower bound 0.79 < 0.87, "no method succeeds". The thesis rule is to say "marginal, in-distribution" everywhere. Use: "**On data like ours it keeps its 90 % target on average over all slices (89 % measured), not for every class; on new data it does not hold.**" | EXP-020.md:70,86; thesis-plan §10.10 |
| 76 | Notes | "Remember glioma, the hard class: hard cases like that are exactly what it refers." | **REMOVE** | Not supported. Glioma is hard for the **outline** (Dice). For referral and coverage the weakest class is meningioma, and the demo's referred case is a meningioma. No per-class referral rates are stored. Replace with "hard cases, like the meningioma in the demo, are what it refers". | EXP-020.md:65-70; presentation-bank.md:48 |
| 77 | Notes footer | α 0.05: 5.5 % referred, 3.5 % wrong | OK | 0.0548; (1 − 0.0548) × (1 − 0.9627) = 0.035 | EXP-020 `results.json` `a0.05|M1` |

## Slide 10 (demo) and hidden slides 11–14
| # | Item | As written | Verdict | Correct value / wording | Source |
|---|---|---|---|---|---|
| 78 | | live, offline, on the CPU | OK | | demo-script.md:23,31,90 |
| 79 | Beat 1 | 98 % sure; Figshare slice 60; correlation 1.000 | OK | observed [V] | demo-script.md:43 |
| 80 | Beat 2 | "overlaps the radiologist's by 0.90" | **FIX** | Dice 0.90 is OK. "Radiologist's" is not verified (see #14). Say "**the expert's**". | demo-script.md:44 |
| 81 | Beat 3 | glioma 59 %, expert meningioma, referred; 8.8 % / 2.2 % | OK | | demo-script.md:45; EXP-020 |
| 82 | Beat 4 | Dice 0.76 here | OK | | demo-script.md:46 |
| 83 | Beat 4 | "0.795 on average over all test patients" | **FIX** | 0.795 is the mean over all **leak-free test slices** of the 5 folds (EXP-002c models). The demo runs the fold-3 models only. Say "0.795 on average over all leak-free test slices". | EXP-022 C2 |
| 84 | Beat 4 | assumes a tumour is present | OK | | HANDOFF.md:15 |
| 85 | Slides 11–14 notes | same numbers as the beats (98 %, slice 60, 59 %, slice 8, Dice 0.76, 0.795) | OK | the wording fixes #80 and #83 apply to slide 14 too | demo-script.md |

## Slide 15 (contributions)
| # | Item | As written | Verdict | Correct value / wording | Source |
|---|---|---|---|---|---|
| 86 | | 0.733 → 0.949; 0.519 → 0.795 | OK | | EXP-003/014; EXP-022 |
| 87 | | 84 % copies | OK | | as #45 |
| 88 | | "229 of 233 patients traced" | **FIX** | "≥ 229 of 233 patients" (mirrored copies alone) | as #46 |
| 89 | | 96 % detector | OK | | as #60 |
| 90 | | 9 referred / 2 wrong per 100 | OK | | as #71 |
| 91 | Notes | "a public "external" test set is 84 % copies of our data" | **FIX** | "… copies of Figshare, the dataset we trained on" | as #44 |
| 92 | Notes | "measured how much they inflate a score" | **FIX** | "… inflate **our** external score" (see #50) | as #50 |
| 93 | Notes | searched 1.85 M figures; detector in the product | OK | | EXP-017; README:48 |
| 94 | Notes | semester-1 results were not valid | OK | | EXP-000.md:44 |

## Slide 16 (limits)
| # | Item | As written | Verdict | Correct value / wording | Source |
|---|---|---|---|---|---|
| 95 | | Assumes a tumour is present | OK | | HANDOFF.md:15 |
| 96 | | 2D slices, one main dataset | OK | | CLAUDE.md |
| 97 | | "New hospital: 0.72" | **FIX** | It contradicts the deck's own wording rule: 338 of the 374 images copy other Kaggle sets and only 5 are fully new. Use: "**Images not copied from Figshare: 0.72**". | EXP-022 C1 |
| 98 | | Research prototype, not a medical device | OK | | demo-script.md:41 |
| 99 | | Next: paper with our supervisor | OK | It is a plan; the supervisor still has to read the outline (HANDOFF.md:13). Do not present it as agreed. | HANDOFF.md:13 |
| 100 | Notes | referral coverage 0.535 external; 0.27 worst damage | OK | 0.5348; 0.265 | EXP-020 `external_R374_fold_mean` `…a0.1|M1|cov`; `shift_summary` `…a0.1|M1|worst_cond_cov` |

## Slide 17 (close)
| # | Item | As written | Verdict | Correct value / wording | Source |
|---|---|---|---|---|---|
| 101 | | "Code, tests and model weights are released." | **FIX** | Only the **fold-3 demo weights** are released (`demo-weights-fold3-v2`). Use: "Code, tests and the demo model weights are released." | README.md:58,114 |
| 102 | | names, supervisor, affiliation | OK | | as #1–3 |

## Backup B1 (slide 19)
| # | Item | As written | Verdict | Correct value / wording | Source |
|---|---|---|---|---|---|
| 103 | | routing ≤ simple average | OK | average − router +0.013 [+0.005, +0.022] | EXP-014.md:42 |
| 104 | | MedSAM second opinion worse | OK | Dice 0.593 vs 0.785; AUROC 0.717 vs 0.899 | EXP-011.md:69,72; results-summary |
| 105 | Notes | both planned in advance | OK | | EXP-014.md:18; presentation-bank.md:30 |

## Backup B2 (slide 20)
| # | Item | As written | Verdict | Correct value / wording | Source |
|---|---|---|---|---|---|
| 106 | | "All confidence intervals come from 2,000 resamples of patients" | **FIX** | Only the Figshare ones. BDNeuro uses image-level bootstrap and the detector uses Wilson intervals (see #29). | EXP-009.md; EXP-016 |
| 107 | | plans committed before the runs | OK | | EXP-012.md:3; EXP-018.md:3; EXP-022.md:3 |
| 108 | | 7 subjects, 191 slices, ≤ 0.005; Dice 0.786 → 0.795 | OK | | EXP-022 C2 |

## Backup B3 (slide 21)
| # | Item | As written | Verdict | Correct value / wording | Source |
|---|---|---|---|---|---|
| 109 | Title | "combining two views is more robust" | **FIX** | It beats the crop (+0.060 [+0.043, +0.098]) but not the full image (+0.013 [−0.020, +0.052], n.s.). The router has the best worst case (0.607). Use: "**… more robust than the crop alone**". | EXP-014.md:52-57 |
| 110 | | 0.594 vs 0.535 | OK | | EXP-014.md:51,53 |
| 111 | | "13 kinds of damage: noise, blur, contrast, brightness at 3 strengths" | **FIX** | 4 × 3 = 12 damaged conditions (noise, blur, gamma, bias field) **plus clean = 13 conditions**. Bias field is uneven intensity, not brightness. | EXP-008.md:16-20; EXP-020.md:14 |
| 112 | Notes | "In the worst condition, crop 0.535, full 0.581, average 0.594" | **FIX** | Each policy has its **own** worst condition (crop: noise s3; full: gamma s3). Say "in its worst condition, each …". | EXP-008.md:37,43 |
| 113 | Notes footer | "Per-class referral coverage in the worst condition (blur): 0.27" | **FIX** | 0.265 is the overall coverage of the per-class (M1) rule in its worst condition. The worst **class** there is 0.004. "Blur" is confirmed only for M0. | EXP-020 `shift_summary`; EXP-020.md:92 |

## Backup B4 (slide 22)
| # | Item | As written | Verdict | Correct value / wording | Source |
|---|---|---|---|---|---|
| 114 | | first test failed (8.9 % = 49/552) | OK | | EXP-016.md:153,173 |
| 115 | | hidden copies found (359 of 733) | OK | | EXP-016.md:229 |
| 116 | | one planned repair; passed 96 %, 0 false matches | OK | | EXP-016.md:243-249 |
| 117 | Notes | "most of these were real copies … some patients had two IDs" | OK | | EXP-016.md:177-194, 230 |
| 118 | Notes | "Simple hashing, which earlier audits used, finds about 61 %" | **FIX** | pHash = 0.614 is OK. But Uddin's audit was flip-aware, and Asare used pHash + NCC (0.598). Use: "**A plain hash screen such as Asare's (pHash + NCC) finds about 60 %.**" | EXP-016.md:162-163; literature-matrix rows 12, 31 |

## Backup B5 (slide 23)
| # | Item | As written | Verdict | Correct value / wording | Source |
|---|---|---|---|---|---|
| 119 | | 150 tests; 71 % of 2,475 statements | OK | | ch4.md:67,87 |
| 120 | | 4 GB laptop GPU for everything | OK | | ch6.md:59; CLAUDE.md |
| 121 | | "Released: model weights" | **FIX** | "Released: demo model weights (fold 3)" | README.md:58 |
| 122 | Notes | 6.1 h / 4.1 h / 3.2 h; 150 ms / 240 ms (GPU); CPU 1.3–2.1 s | OK | The 3.2 h is stage 1 only (see #66). | ch6.md:59; thesis-plan.md:197; demo-script.md:70,90 |

## Backup B6 (slide 24)
| # | Item | As written | Verdict | Correct value / wording | Source |
|---|---|---|---|---|---|
| 123 | | "≤ 4 Dice points: upper bound" | **FIX** | The bounds are 4.1 / 3.1 / 3.6. Say "**≤ 4.1**" or "about 4". | EXP-018.md:140; results-summary EXP-018 |
| 124 | | MedSAM developed with our dataset; SAM never saw it | OK | About 80 % of Figshare cases were in MedSAM's training data; which ones is unknown | EXP-011.md:126; EXP-018.md:14,25 |
| 125 | Notes | DiD +0.001 [−0.039, +0.041] | OK | | results-summary EXP-018 |

## Backup B7–B9 (slides 25–27)
| # | Item | As written | Verdict | Correct value / wording | Source |
|---|---|---|---|---|---|
| 126 | B7 | 1,682 + 2,296 + 359 = 4,337; 443 unclear; 374 | OK | | as #45, #58 |
| 127 | B7 | "traced to 229 of the 233 Figshare patients" | **FIX** | "≥ 229" (mirrored copies alone), as #46 | EXP-012 `results_b.json` |
| 128 | B8 | 0.870 / 0.881 / 0.928 / 0.939 / 0.954; full 0.928 | OK | | presentation-bank.md:19; EXP-003 |
| 129 | B9 title | "A stricter setting refers more and gives fewer wrong answers" | **FIX** | α 0.10 is the **looser** coverage target (90 % vs 95 %). It refers more because it returns more empty sets. Use: "**At α 0.10 the system refers more and is wrong less often than at α 0.05**". Expect the question why: ADR-0013 recommended M1 at α 0.05. | EXP-020.md:82; thesis-plan §10.10 |
| 130 | B9 | 8.8 % [6.8, 11.3] vs 5.5 % [3.8, 7.4]; 2.2 % vs 3.5 % | OK | | EXP-020 `results.json` |

## presentation/demo-script.md
| # | Item | As written | Verdict | Correct value / wording | Source |
|---|---|---|---|---|---|
| 131 | line 42 | "external test set that was 84 % our own training data" | **REMOVE** (replace) | It repeats both wording errors. Use: "Remember the public dataset whose tumour images were 84 % copies of the dataset we trained on." | as #44 |

Also in the demo script (not counted separately, same fixes): line 44/46 "radiologist's" → "expert's" (#14, #80). Line 46 "0.795 … over all test patients" → "over all leak-free test slices" (#83). Line 110 "On validation it found 96 % of hidden copies" → "**96 % of copies we edited ourselves (test half)**" (EXP-016:243; the 96 % is on synthetic edits, not on hidden copies). Line 113 "**374 truly new** BDNeuro images" → "374 images that are not copies of Figshare" (EXP-022 wording rule). Line 115 (α 0.05 gives a confident wrong answer on the same slice): OK, presentation-bank.md:48. The latencies and on-screen texts are [V] observations of the demo author and were not re-run here.

---

## Top 5 fixes before the jury (ordered by risk)

1. **Narrow the novelty claims (slide 7 footer and notes, slide 15 notes, B4 notes).** "New here: patient tracing, measured effect" and "what we add is … the measurement of how much the copies inflated a real score" overclaim. Asare 2026 measured the drop after deduplication, Uddin & Ferdouse 2026 already used flip-aware matching (79 % of Figshare in BDNeuro), and Farhan et al. 2026 (submitted) used a duplicate-screened BDNeuro test, but the deck never cites Farhan. B4's "simple hashing, which earlier audits used" is wrong for Uddin. Say: "**Adds: tracing to Figshare patients, and how much the copies inflated a Figshare-trained model's external score (0.93 → 0.76).**" Prepare one Q&A line on Farhan.
2. **"Our own data" and "new hospital" (slides 1, 7, 15, 16, notes, demo-script line 42).** Figshare is a public dataset, and the BDNeuro images are mostly Figshare copies, so they are not a new hospital's. Say "**copies of the dataset we trained on**" and "**a public 'external' dataset**". Slide 16 "New hospital: 0.72" → "**Images not copied from Figshare: 0.72**". This follows the deck's own wording rule.
3. **"229 of 233 patients" (slides 7, 15, B7).** 229 comes from the 2,296 mirrored copies only (`results_b.json` `flagged_patients`). No count over all 4,337 copies exists. Say "**at least 229 of Figshare's 233 patients**".
4. **The conformal "promise" (slide 9 notes, B9 title, B3 notes).** Only marginal, in-distribution coverage holds (0.890). Per-class coverage is not certified (meningioma 0.869, lower bound 0.79; "no method succeeds"). Remove the glioma link on slide 9: meningioma is the weak class. B9's "stricter setting" is backwards: α 0.10 is the looser target. Be ready to explain why the demo uses α 0.10 when ADR-0013 recommended α 0.05.
5. **Slide 4 "no patient is ever seen twice / 0 shared" and "every result has a patient-level CI" (slide 4 notes, B2).** 7 subjects with two IDs make 191 test slices leaky, and the BDNeuro and detector CIs do not resample patients. Say "**no patient ID in two folds**", add a B2 footnote, and limit the CI sentence to Figshare results.

Smaller fixes: "at least 20" slices in PMC-OA (a lower bound; 4 of them come from the creators' own paper); B6 "≤ 4.1"; B3 "12 kinds of damage + clean = 13 conditions" and "each policy's own worst condition"; slide 17 / B5 "demo (fold-3) model weights"; "expert outline" instead of "drawn by a doctor / radiologist" unless Cheng 2015 is checked and logged.

---

## Re-check of revision 2 (2026-12-17)

Checked: `build/Mediscan_AI_final.pptx` revision 2 (28 slides: main 1–11 and 16–18, hidden 12–15, divider 19, B1–B9 = 20–28). Text and notes were taken from the pptx XML; renders `build/render/` (08:36) and `figures/fig_bdneuro_copies.png` (08:37) were viewed; `demo-script.md` was re-read.

**Counts: 39 of 39 earlier FIX/REMOVE items applied correctly. 22 new or changed texts checked: 20 OK, 2 still wrong. 3 more problems found (one existed in revision 1 and was missed; two are small inconsistencies). Still wrong in total: 5, all minor wording; no wrong number.**

### A. The 39 earlier FIX/REMOVE items
| Item (old #) | Status | Note | Source |
|---|---|---|---|
| 5, 6 slide 1 "'new' hospital", "copies of ours" | applied | "public 'external' dataset … copies of the dataset we trained on" | as before |
| 7, 8, 9 slide 1 notes | applied | "said to come from another hospital", "most of them mirrored", "our classifier" | |
| 14 "outline drawn by a doctor" | applied | "expert outline provided with the dataset"; slide 5 now says "expert outline" | |
| 15 "treated very differently" | applied (softened) | "need different treatment plans": general, still uncited, low risk | not in project files |
| 24 slide 4 title / "0 shared" | applied | "no patient ID is in two folds", "0 shared IDs", plus the 7-subject line | EXP-022 C2 |
| 29 slide 4 CI sentence | applied (notes) | the notes are now limited to Figshare, but the slide body still has a short CI line; see C3 | |
| 44, 54 slide 7 → 8 "our own data" | applied | title and notes | |
| 46 229 patients (slide 8) | applied | "at least 229 of Figshare's 233"; notes explain "mirrored copies alone" | EXP-012 `results_b.json` `flagged_patients` |
| 50, 56 novelty | applied | the credit line names Asare, Uddin & Ferdouse and Farhan (submitted); "Adds: tracing … inflated a Figshare-trained model's external score (0.93 → 0.76)" | thesis-plan.md:172; literature-matrix rows 12, 30, 31 |
| 53 "normal duplicate check" | applied | "A plain hash check, like the one … Asare's used, misses all 2,296 mirrored copies" | EXP-015; thesis-plan §10.2 |
| 55 "published" | applied | "one peer-reviewed and one preprint, and a third study overlaps" | |
| 63 "only 20" | applied | "at least 20 …"; the lower bound and the 4 slices from the creators' own paper are in the notes | EXP-017.md:185,191 |
| 65 "other tools" | applied | sentence removed | |
| 66 "three hours" | applied | "3.2 h GPU search plus about 1 h CPU checking" | EXP-017.md:143,155 |
| 75 referral "promise" | applied | "aims to keep … 90 % … reaches 89 % … meningioma 87 % … none on new data"; slide body "A safety net on data like ours, not a guarantee" | EXP-020 `results.json` (0.890, 0.869) |
| 76 glioma link (REMOVE) | applied | replaced by "Hard cases, like the meningioma in the demo" | presentation-bank.md:48 |
| 80, 83 demo "radiologist's", "all test patients" | applied | slides 11, 15 and demo-script lines 46 and 48 | |
| 88, 91, 92 slide 16 | applied | "≥ 229 of 233 patients"; notes "copies of Figshare", "our external score, from 0.93 to 0.76" | |
| 97 "New hospital: 0.72" | applied | "Images not copied from Figshare: 0.72" | EXP-022 C1 |
| 101, 121 released weights | applied | "the demo model weights" (slide 18); "demo model weights (fold 3)" (B5) | README.md:58 |
| 106 B2 CIs | applied | Figshare: patients; BDNeuro: images; detector: Wilson | EXP-009; EXP-016 |
| 109, 111, 112, 113 B3 | applied | new title; "12 damaged conditions + clean = 13"; "each in its own worst condition"; coverage 0.265 / worst class 0.004 | EXP-014.md:52-57; EXP-008.md:16-20; EXP-020 `shift_summary` (0.2650, 0.0043) |
| 118 B4 hashing | applied | "A plain hash screen such as Asare's, pHash plus NCC, finds about 60 %" (0.598) | EXP-016.md:162-163 |
| 123 B6 ≤ 4 | applied | "≤ 4.1" | EXP-018.md:140 |
| 127 B7 229 | applied | the slide's own line and the figure say "at least 229" | |
| 129 B9 title | applied | "At α 0.10 the system refers more and is wrong less often than at α 0.05"; notes explain the looser target and the empty sets | EXP-020.md:82 |
| 131 demo-script line 42 (REMOVE) | applied | "the public dataset whose tumour images were 84 % copies of the dataset we trained on" | |
| demo-script line 110 (96 %) | applied | "On copies we edited ourselves (test half) it found 96 %" | EXP-016.md:243 |
| demo-script line 113 ("truly new") | applied | "the 374 BDNeuro images that are not copies of Figshare"; coverage 0.535 added | EXP-022 C1; EXP-020 `external_R374_fold_mean` |

### B. New or changed text
| Item | Status | Note | Source |
|---|---|---|---|
| Slide 7: 150 tests | OK | | `docs/thesis/src/ch4.md:67` |
| Slide 7: 71 % of 2,475 statements | OK | | `ch4.md:87` |
| Slide 7: 14 decision records (ADRs) | OK | ADR-0001 … ADR-0014 | `project-log/decisions/` |
| Slide 7: config + seed saved with every run | OK | `make_run_dir` writes `config.yaml` + `environment.json` per run | `src/mediscan/utils/repro.py:104`; CLAUDE.md |
| Slide 7: plans committed before the runs | OK | | EXP-012.md:3, EXP-018.md:3, EXP-022.md:3 |
| Slide 7: branches + Conventional Commits | OK | | ADR-0003 |
| Slide 7: diagram (library, conformal referral, copy detector, …) | OK | the modules exist: `conformal.py`, `dedup/`, `metrics/`, `pipeline.py`, `data/` | `src/mediscan/` |
| **Slide 7 notes: "40 scripts, one per experiment"** | **still wrong** | There are 40 tracked `.py` scripts, but they are not one per experiment: they include training, figure, bundle and repair scripts, and some EXPs have 2–3 scripts. Say "**40 scripts (data, training, evaluation, figures)**". The diagram label "40 scripts" is OK. | `git ls-files scripts` (40 .py) |
| Slide 7 notes: diagonal flip found while rebuilding | OK | | presentation-bank.md:14 |
| Slide 8: 0.756 crop main + "0.721 delivered system, same 374" | OK | | EXP-022 C1 |
| Slide 8: credit line | OK | | literature-matrix rows 12, 30, 31; thesis-plan.md:172 |
| Slide 8 notes: "the crop model's score fell: 0.93, then 0.85, then 0.76" | OK | | EXP-009/012/022 |
| Slide 9 title: "96 % of edited copies; 1.85 M paper figures hold at least 20 of our slides" | OK | 0.961; 1,848,719; ≥ 20 (lower bound) | EXP-016.md:243; EXP-017.md:142,191 |
| Slide 9: "0 of 552 look-alike slices of other patients falsely matched" | OK | Wilson [0, 0.69 %] | EXP-016.md:244 |
| Slide 4: "7 subjects under 2 IDs (191 test slices); classification moves ≤ 0.005" | OK | | EXP-022 C2 |
| Slide 10: "A safety net on data like ours, not a guarantee" + notes 90 % / 89 % / 87 % | OK | | EXP-020 `results.json` `…a0.1|M1|cov` 0.890, `cov_meningioma` 0.869 |
| Slide 10 / B9 notes: α 0.10 chosen after EXP-020; ADR-0013 recommended α 0.05 | OK | Kareem chose option 1 (M1 at α 0.10) | ADR-0013.md:1,21; sessions/2026-12-11-demo-v2.md:36-38 |
| Slide 14 (hidden) overlay: glioma 59 %, expert meningioma, "would have been wrong" | OK | | demo-script.md:47 |
| Slide 16 credit line | OK | | as slide 8 |
| Slide 17: take-home sentence | OK | a message, not a factual claim; consistent with the deck | |
| B3: coverage 0.265 worst condition; worst class 0.004 | OK | | EXP-020 `shift_summary` `main|average|a0.1|M1|worst_cond_cov` = 0.2650, `worst_cond_worst_class` = 0.0043 |
| **B9 notes: "At alpha 0.05 … 3.5 % of answers are wrong … at alpha 0.10 … only 2.2 % are wrong"** | **still wrong** (also in revision 1; missed in my first pass) | 3.5 % and 2.2 % are shares of **all slices** that get a wrong answer: (1 − referral) × (1 − accuracy on answered slices). As a share of answers they are 3.7 % and 2.4 %. Say "**3.5 % of slices get a wrong answer**". Slide 10 and the B9 figure are correct ("answered wrongly" out of 100 slices; "wrong answers given"). | EXP-020 `results.json` `acc_answered` 0.9627 / 0.9764 |
| fig_bdneuro_copies.png (regenerated) | OK | Subtitle "4,337 of 5,154 images, traced to at least 229 of the 233 Figshare patients"; segments 1,682 / 2,296 / 359 / 443 / 374 are correct. B7 crops the figure's headline and puts its own "at least 229" line on the slide. The render (08:36) is one minute older than the figure (08:37); re-render once to be sure the deck embeds the new file. | EXP-009; EXP-012 `results_b.json`; EXP-016; EXP-022 |

### C. Other problems (small)
| Item | Status | Note | Source |
|---|---|---|---|
| C1 B5 notes "In the demo, one analysis takes about 150 ms and the copy check about 240 ms" | still imprecise | These are GPU timings. The live demo now runs on the CPU, at 1.3–2.1 s per click; the note says so, but the spoken sentence does not. Say "**on the GPU, one analysis takes about 150 ms …**". | thesis-plan.md:197; demo-script.md §3 |
| C2 demo-script.md:56-59 "Source of the number" column | outdated pointers | Still cites "PLAN slide 6/7/8"; the deck slide numbers in the middle column are correct. Pointer only, no wrong number. | demo-script.md:56-59 |
| C3 slide 4 body "95 % confidence intervals from resampling patients" | minor | True for Figshare results, and the notes say BDNeuro resamples images. To match B2, say "95 % CIs from resampling patients (Figshare)". | EXP-009.md "Limitation" |

**Still wrong / to fix (5):** (1) slide 7 notes "one per experiment"; (2) B9 notes "3.5 % / 2.2 % of answers" → "of slices"; (3) B5 notes "in the demo … 150 ms" → "on the GPU"; (4) slide 4 body CI line → add "(Figshare)"; (5) demo-script source column, old PLAN slide pointers. Then re-render once so B7 embeds the regenerated figure.
