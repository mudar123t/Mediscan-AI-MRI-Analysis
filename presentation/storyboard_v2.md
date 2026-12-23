# Storyboard v2: Mediscan AI jury presentation (Design II, about 20 min)

**Version 2, 2026-12-22.** Deck: `presentation/build/Mediscan_AI_v2.pptx`, built by `presentation/build/build_deck_v2.js`. Version 1 (`Mediscan_AI_final.pptx`, `build_deck.js`, `storyboard.md`) is unchanged.

> **Blinding warning (EXP-023).** Slide 4 and this file show the patient-ID pairs from `fig_duplicate_ids.png` / `figure_pairs.csv` (one rater's labels). Mudar and İbrahim are the two EXP-023 raters. **Do not send this deck, this file or `fact-check_v2.md` to them until both label files are committed.** If either has already seen them, record it in EXP-023 before the labels are joined.

This file is generated from `presentation/build/notes_v2.json`, which the build script writes from the same strings it puts into the speaker notes, so every spoken script below is in the deck notes word for word. Times are spoken words / 130 per minute; the demo is fixed at 4:00. Numbers and sources: `presentation/fact-check_v2.md`.

Structure: one idea per slide. 1 Hook · 2 Task · 3 Image vs patient split · 4 Duplicate IDs (PROVISIONAL) · 5 Why we built it this way · 6 Results next to published work · 7 Mirrored copies · 8 Engineering · 9 Referral · 10 Live demo (hidden backups 11–14) · 15 Contributions · 16 Limits + closing line · 17 Thank you · 18 Backup divider · 19–30 B1–B12.

Speakers: **İbrahim** = 1–4, 7–8, 15–17 (data, audit, copies, engineering, close). **Mudar** = 5–6, 9–10 (models, choices, referral, demo). Hand-offs: end of 4 → Mudar; end of 6 → İbrahim; end of 8 → Mudar; after the demo → İbrahim. (Change from v1: İbrahim now presents the engineering slide and the close, to balance time.)

Wording rules applied: "appear to be the same person"; true order of the ID finding (first validation failed → 49 reviewed, 43 were real copies the ground truth missed → ground truth corrected → all IDs compared → suspected same-person groups); "0 of 552" not used as evidence for it; Li & Oluwadare screened for near-identical images only; their masking result not used to support our crop; we confirm earlier audits; no "only ones who measured the effect of the copies on scores"; lower ECE = "looks better calibrated"; +0.050 is "slightly above" Li & Oluwadare's range; no "best published result".

## Timing

| Slide | Title | Speaker | Time |
|---|---|---|---|
| 1 | Hook: 93 % struck out | İbrahim | 0:54 |
| 2 | Task: the idea is common, so we tested every choice | İbrahim | 0:54 |
| 3 | Split by image 0.978 vs by patient 0.928 | İbrahim | 1:05 |
| 4 | Splitting by patient may not be enough (PROVISIONAL) | İbrahim | 1:07 |
| 5 | Why we built it this way | Mudar | 1:11 |
| 6 | Results next to published work | Mudar | 1:05 |
| 7 | What simple checks miss: mirrored copies | İbrahim | 1:05 |
| 8 | Engineering | İbrahim | 0:54 |
| 9 | Referral: 89 / 9 / 2 | Mudar | 1:11 |
| 10 | Live demo | Mudar (drives the demo; İbrahim operates the laptop) | 4:00 |
| 15 | Three contributions | İbrahim | 1:05 |
| 16 | Limits and closing line | İbrahim | 1:06 |
| 17 | Thank you | İbrahim | 0:05 |
| | **Total** | İbrahim 8:15 · Mudar 7:27 | **15:42** |

Realistic time in the room: about 18 minutes (hand-overs, pauses, clicks), within the 20-minute slot.


## Main talk

### Slide 1: Hook: 93 % struck out
**Speaker:** İbrahim · **Time:** 0:54

**Script (speaker notes):**

> Good morning. We are Mudar Shawakh and İbrahim Gökdemir, and this is Mediscan AI: a system that finds a brain tumour on an MRI scan and says which type it is.

> We start with our best result. We tested our classifier on a public dataset, published as a separate collection and said to come from another hospital, and it scored 93 %.

> That number is crossed out because it was not real. Most of those images were copies of the dataset we had trained on, most of them mirrored. This semester was about questions like this one: is a result real, how do we check it, and what should the system do when it is not sure?

**Notes for Q&A / facts:**

- 93 % = 0.931 balanced accuracy, crop classifier, fold mean on 3,030 BDNeuro images (EXP-012 line 93; EXP-009). Payoff on slide 7.
- Click animation: add a Wipe entrance to the red line in PowerPoint if wanted (pptxgenjs cannot write animations).

### Slide 2: Task: the idea is common, so we tested every choice
**Speaker:** İbrahim · **Time:** 0:54

**Script (speaker notes):**

> The task has two steps. First the system draws the outline of the tumour on one MRI slice; this is called segmentation. Then it names the type: glioma, meningioma or pituitary tumour. At the end it either answers or says: ask a radiologist.

> We use the public Figshare dataset from Cheng and colleagues: 3,064 slices from 233 patients, each with an expert outline provided with the dataset.

> The committee told us, fairly, that this idea is common. So we did not try to make it bigger. We tested every choice in it against an alternative: how the data is split, what the classifier looks at, how two models are combined, and when the system should not answer.

**Notes for Q&A / facts:**

- Picture: Figshare slice row 9 (held-out fold 3, meningioma); the outline shown is the expert outline from fig_mri_examples.png.

### Slide 3: Split by image 0.978 vs by patient 0.928
**Speaker:** İbrahim · **Time:** 1:05

**Script (speaker notes):**

> The first choice is how to split the data into training and test. One patient has many slices. If you split slice by slice, the same patient can be in training and in test, and the model is partly tested on someone it has already seen.

> This is a known effect. Badža and Barjaktarović showed it on this dataset, and this year Li and Oluwadare measured it on the same five folds we use. We measured it ourselves: same network, same training recipe, same fold sizes; only the split changes. Split by image, balanced accuracy is about 0.98. Split by patient, 0.93. That is 5 points, slightly above the range Li and Oluwadare report, and 99 % of the image-split test slices came from a patient the model had already seen.

> So every result we show you is split by patient.

**Notes for Q&A / facts:**

- Numbers (EXP-024 results table): image split s1 / s2 / s3 = 0.981 / 0.976 / 0.978 (mean 0.978); patient split 0.928 [0.903, 0.948] (EXP-003 ResNet-18 full); mean difference +0.050 [0.033, 0.069]; per seed +0.053 / +0.047 / +0.049. Exposure: 99.5 / 99.4 / 99.1 % of image-split test slices have their patient in training.
- Q&A: the image split also looks better calibrated (ECE about 0.008 vs 0.022); lower ECE means it looks better calibrated, not that it is more confident. Meningioma recall gains most (0.860 → about 0.96).
- Wording: +0.050 is slightly ABOVE Li & Oluwadare's +0.032 to +0.046, not at its upper end. Badža & Barjaktarović: record-wise 96.56 % vs subject-wise 88.48 % accuracy (10-fold, augmented). Uddin & Ferdouse 2026 also report 97.10 % vs 91.82 %. We confirm these earlier results; they do not confirm us.
- Limits: one network (ResNet-18, full image), training seed fixed at 0. Details: backup B12.

### Slide 4: Splitting by patient may not be enough (PROVISIONAL)
**Speaker:** İbrahim · **Time:** 1:07

**Script (speaker notes):**

> But a patient split is only as good as the patient IDs. When we validated our copy detector, its first test failed: 49 of its matches counted as errors. When we checked them, 43 were real copies that the ground truth had missed. So we corrected the ground truth and compared every patient ID with every other ID.

> These pairs have different patient IDs but appear to be the same person: the same anatomy and the same tumour. Two of them even have unrelated ID numbers. One of us first found 7 such groups; the weakest one is left out here. A second search with our copy detector found no new pairs.

> We then reviewed all pairs blind, two of us separately, with control pairs mixed in. We did not agree well enough to call it confirmed, so we report it as a suspicion, not a fact. And even if they are all the same person, it does not flatter our results: removing those slices changes classification by less than half a point, and segmentation actually gets better without them.

**Notes for Q&A / facts:**

- PROVISIONAL: the EXP-023 two-rater review did not confirm it (κ 0.19 on all items, 0.05 on candidates; İbrahim called 4 of 12 known different-patient pairs "same"). Say "suspected", "appear to be the same person". Recompute with the 14 both-said-same groups: balanced accuracy changes ≤ 0.003; Dice rises 0.786 → 0.804 without those slices (mostly harder glioma slices). Do not say "duplicates" or "the same patient" as a fact; say "appear to be the same person".
- True order of events (EXP-023 wording rules): the first detector validation failed (49/552 hard-negative matches, EXP-016); those 49 were reviewed and 43 were real copies the ground truth had missed (hidden Figshare copies in the "clean" BDNeuro set and shared MR… IDs; CHANGELOG 2026-12-06), NOT 43 same-person pairs; then the ground truth was corrected and all IDs were compared (audit G2: 26 ID pairs reviewed by one rater → 9 pairs, 7 groups, EXP-016/EXP-022). Do NOT use "0 of 552" as evidence for this finding.
- Left out: the weak pair MR040240B | MR040240D (16 SIFT inliers, NCC 0.86, 2 passing slice pairs). Group 4 has three ID pairs; the pair with the most SIFT inliers is shown.
- Second search = the frozen EXP-016 detector over all cross-ID Figshare pairs: 15 ID pairs pass, all already among the 26 audit pairs; it is not independent (its thresholds were repaired with a ground truth that used the audit labels).
- Effect: 191 test slices are leaky; classification changes ≤ 0.005; Dice rises by about 0.01 without them (EXP-022 C2).
- Li & Oluwadare screened for near-identical images (hash, thumbnail NCC/pHash, full-resolution NCC/SSIM); they did not review same-person pairs by eye. Their letter-suffix groups (18 groups, 42 IDs) are hypothetical; the dataset author advised treating the 233 IDs as individuals.

### Slide 5: Why we built it this way
**Speaker:** Mudar · **Time:** 1:11

**Script (speaker notes):**

> Thank you, İbrahim. With a fair test in place, here are three of our choices, each against the alternative we tried.

> First, what the classifier looks at. A tight box around the tumour gives 0.875 balanced accuracy. Add 32 pixels of surrounding tissue and it rises to 0.941. Where the tumour sits, and what is next to it, helps to tell the types apart. Both numbers use our own predicted outlines, not the expert's.

> Second, how to combine two models, one on that crop and one on the full image. We designed a router that picks one of them per slice: 0.935. A plain average of both: 0.949. The simple option won, so we kept it.

> Third, when to answer. If the system always answers, about 4 in 100 answers are wrong. If it refers about 9 in 100 to a radiologist, about 2 are wrong. More on that in a few minutes.

**Notes for Q&A / facts:**

- Row 1: ResNet-18 crop 0 px, predicted masks 0.875 [0.848, 0.900] vs crop 32 px, predicted masks 0.941 [0.916, 0.961] (EXP-003 lines 40, 46; same mask source). With expert masks: 0.881 vs 0.954 (backup B10). The dataset's authors saw the same context effect (Cheng 2015: tight ROI 83.54 % → dilated 88.19 %); Farhan et al. 2026 (submitted) also use a context margin.
- Row 2: router 0.935 [0.912, 0.953] vs average 0.949 [0.926, 0.966]; difference +0.013 [+0.005, +0.022] (EXP-014). Router details: backup B1.
- Row 3: always answer = average policy accuracy 0.958 on all slices → 4.2 wrong per 100 (EXP-014 line 92). Refer = per-class rule (M1), α 0.10: 8.8 % referred, 97.6 % correct when answering → 2.2 wrong per 100 (EXP-020). The standard rule (M0, α 0.10, EXP-020) refers 10.1 %, is 98.4 % correct when answering, 1.4 wrong per 100; per-class was chosen because it narrows the meningioma coverage gap (0.78 → 0.87).

### Slide 6: Results next to published work
**Speaker:** Mudar · **Time:** 1:05

**Script (speaker notes):**

> How does this compare with published work? Each row says how the test was split and what was measured, because both change the number.

> The dataset's own authors, Cheng and colleagues, reached 91 % accuracy with a patient split. Deepak and Ameer report 98 % accuracy, also split by patient: higher than our 95.8 %. For the outline, Avazov and colleagues report a Dice of 0.93 on one 80/20 patient split; we reach 0.80 over five folds.

> Closest to us is Li and Oluwadare, a preprint from this year. On exactly our test folds, four standard networks reach 0.925 to 0.946 balanced accuracy. We reach 0.949, but their training setup is different, so this is not a ranking.

> Our claim is not the highest number. It is that each of our numbers comes from a patient-wise test, with a confidence interval.

**Notes for Q&A / facts:**

- Do NOT say "best published result".
- Sources: Cheng 2015 best 91.28 % (literature-matrix row 1, 22); Deepak & Ameer 2019 mean accuracy 98 %, patient 5-fold (row 2); Avazov 2024 Dice 0.93 ± 0.005, patient 80/20 (row 3); Li & Oluwadare 2026 Table 1 patient-disjoint BA 0.9246–0.9456 (row 32; their setup: 10 epochs, no validation-based selection, 224 px). Ours: 0.949 [0.926, 0.966], accuracy 0.958 (EXP-014); Dice 0.795 [0.773, 0.816] on slices without fold leakage, 0.786 on all slices (EXP-022).
- If asked why Deepak is higher: different features and classifier (GoogLeNet features + SVM), accuracy not balanced accuracy; we did not reproduce it. If asked about Dice: Avazov is one split, ours a 5-fold mean; glioma is our hard class (0.69 vs 0.89 for meningioma, EXP-002).

### Slide 7: What simple checks miss: mirrored copies
**Speaker:** İbrahim · **Time:** 1:05

**Script (speaker notes):**

> Thank you, Mudar. Back to the 93 % from our first slide. It came from BDNeuro, a public dataset published as a separate collection.

> On the left is a slice from Figshare, the dataset we trained on. On the right is an image from BDNeuro. It is the same image, mirrored left to right.

> A plain duplicate check compares image fingerprints, called hashes, without flipping. That check, like the one earlier audits such as Asare's used, finds 0 of the 2,296 mirrored copies. Add flips, and it finds all 2,296. In total, 84 % of BDNeuro's tumour images are copies of Figshare. Uddin and Ferdouse found this too, with a flip-aware check, and we confirm it.

> As the copies are removed, our crop model falls from 0.93 to 0.76. That is the honest number, and it is the one we report.

**Notes for Q&A / facts:**

- EXP-015: two-stage flip-blind screen (pHash ≤ 6, then NCC ≥ 0.95, Asare-style) finds 0 of 2,296 mirrored copies [Wilson 0.0, 0.2 %]; flip-aware 2,296 (100 %); 0 false alarms on the 733 clean images. The pictured pair: pHash distance 12 (screen threshold ≤ 6), correlation 0.99994 after a left-right flip (EXP-012 mirrored_flags.csv; bdneuro_256 metadata).
- 0.931 = crop model, fold mean, on the 3,030 images left after exact copies were removed (mirrored and hidden copies still in); 0.845 on 733 after mirrored copies; 0.756 on 374 after hidden copies (EXP-012, EXP-022 C1). Delivered system on the 374: 0.721.
- 84 % = 4,337 of 5,154 (1,682 direct + 2,296 mirrored + 359 hidden); the mirrored copies alone trace to 229 of Figshare's 233 patients, so "at least 229" (backup B9).
- Novelty: do NOT say we are the only ones who measured the effect of these copies on scores (a public GitHub audit, SamiiN13/brain-tumor-seg-cls-audit, named by Kareem, also exists). Prior work: Asare 2026 (arXiv, flip-blind hash, first to report BDNeuro duplication); Uddin & Ferdouse 2026 (peer-reviewed, flip-aware, 79.0 % of Figshare in BDNeuro); Farhan et al. 2026 (submitted).

### Slide 8: Engineering
**Speaker:** İbrahim · **Time:** 0:54

**Script (speaker notes):**

> This is a software engineering project, so here is how we built it. Everything is one Python library, mediscan. The demo app and 40 scripts for data, training, evaluation and figures all use it, and every run copies its YAML config and seed into its own folder, so any number can be reproduced.

> 150 automated tests cover 71 % of 2,475 statements. While rebuilding, we found that the semester-1 conversion had flipped every image across its diagonal; that is what tests are for.

> We wrote 14 decision records, committed the analysis plans of our main studies before running them, and worked on git branches with conventional commits. Mudar will now show how the system decides when to answer.

**Notes for Q&A / facts:**

- → hand over to Mudar (slides 9–10).
- Diagram: simplified native version of images/fig_components.png (backup B7); "copy detector" = src/mediscan/dedup. 14 ADRs = files ADR-0001…ADR-0014 in project-log/decisions/. Plans committed before the runs: EXP-012.md:3, EXP-018.md:3, EXP-022.md:3 (also EXP-023, EXP-024). Diagonal flip: EXP-001.

### Slide 9: Referral: 89 / 9 / 2
**Speaker:** Mudar · **Time:** 1:11

**Script (speaker notes):**

> A doctor does not need a system that is always confident. A doctor needs one that knows when it might be wrong.

> So our system does not have to answer every time. It uses a statistical rule called conformal prediction, calibrated on patients the model has not seen. It keeps the tumour types that are still plausible for this slice. If exactly one type is left, it answers. If not, it says "refer to a radiologist".

> On our fair test, out of every 100 slices: about 89 are answered correctly, about 9 are referred, and about 2 are answered wrongly. When it does answer, it is right 97.6 % of the time.

> This is a safety net on data like ours, not a promise. It aims to keep the right type 90 % of the time and reaches 89 %, with no guarantee per class or on new data. Let us show you.

**Notes for Q&A / facts:**

- Per-class rule (M1), α 0.10: referred 8.8 % [6.8, 11.3]; correct when answering 97.6 % [96.0, 98.8]; wrong 2.2 % = (1 − 0.0881) × (1 − 0.9764) (EXP-020 results.json). Coverage 0.890 vs 0.90 target; meningioma 0.869, lower bound 0.79; the pre-specified per-class success rule was not met.
- If compared with the standard rule (M0), use EXP-020 for both: standard α 0.10 refers 10.1 %, 98.4 % correct when answering, 1.4 wrong per 100; per-class 8.8 %, 97.6 %, 2.2 wrong per 100. Per-class narrows the meningioma coverage gap (0.78 → 0.87). (Thesis Table 5.8 uses EXP-014's 10.0 % for the standard rule; EXP-014 used a slightly more conservative quantile, see EXP-020 implementation note.)
- At α 0.05 instead: 5.5 % referred, 3.5 % wrong (backup B11). Why α 0.10 when ADR-0013 recommended α 0.05: a design choice made after EXP-020 to minimise wrong answers (say so if asked).
- The waffle counts slices, not patients or whole scans.

### Slide 10: Live demo
**Speaker:** Mudar (drives the demo; İbrahim operates the laptop) · **Time:** 4:00

**Script (speaker notes):**

> Follow presentation/demo-script.md (4:00). Start the app beforehand: $env:HF_HUB_OFFLINE = "1"; .venv/Scripts/python app/demo_app.py --device cpu

> 0:00 Header pills: "This is our system running live on this laptop, no internet. One MRI slice in: outline, tumour type, a check against the training data, and a referral when it is not sure."

> Beat 1, fair-test check (0:15–1:05): upload Desktop/demo/1_mirrored_copy.png, Analyse. "The answer is right and 98 % sure, and that is exactly the trap. Before trusting any score, the system checks whether it has seen the image, even flipped, and warns: not a fair test."

> Beat 2, confident and correct (1:05–1:45): example Pituitary, Analyse. "A slice from a patient the models never saw: the check says fair test. Confident and correct; the outline overlaps the expert's by 0.90."

> Beat 3, hard case referred (1:45–2:45): Meningioma (hard case), Analyse. "Its best guess is glioma at 59 %, and the expert says meningioma: the guess would have been wrong. No type passes the calibrated threshold, so it says: refer to a radiologist. Across all test slices this rule refers 8.8 % of cases and leaves only 2.2 % wrong answers."

> Beat 4, expert comparison (2:45–3:40): Images tab, Model vs expert. "Blue is our outline, yellow the expert's. Overlap 0.76 here, 0.795 on average over all leak-free test slices. The system assumes a tumour is present; it cannot say a brain is healthy."

> 3:40–4:00: "So: it checks whether the test is fair, answers when it is sure, refers when it is not, and shows its work next to the expert. Back to the slides."

**Notes for Q&A / facts:**

- → after the demo, hand over to İbrahim (slides 15–17).
- If the app fails: do not debug on stage. Go to the next four (hidden) slides with the recorded screenshots, or open presentation/media/backup_sequence/ full screen. If the demo runs long, cut beat 4 to 30 s.

### Slide 15: Three contributions
**Speaker:** İbrahim · **Time:** 1:05

**Script (speaker notes):**

> Thank you, Mudar. To sum up, we contributed three things.

> First, an honest re-evaluation. We found that our semester-1 results were not valid, rebuilt the test patient by patient, and tested every choice in the pipeline against an alternative. On that test the system reaches 0.95 for the tumour type and 0.80 for the outline.

> Second, data integrity. Like other 2026 audits, we found that a public "external" dataset is 84 % copies of Figshare, the dataset we trained on. We traced the copies to at least 229 of its 233 patients, and built and validated a copy detector that also checks for flips. It runs inside our demo as a "fair test" check.

> Third, safety. The system refers about 9 in 100 slices to a radiologist and gets about 2 in 100 wrong, instead of guessing on every slice.

**Notes for Q&A / facts:**

- Do not claim to be the only ones who measured the effect of the BDNeuro copies on scores. Prior work: Asare 2026 (arXiv preprint); Uddin & Ferdouse 2026 (J Imaging Inform Med, flip-aware); Farhan et al. 2026 (manuscript submitted to J Neurosci Methods).
- 0.733 → 0.949: fair semester-1 baseline (EXP-003) → delivered system (EXP-014). 0.519 → 0.795: Dice on slices without fold leakage (EXP-022). 96 % = detector recall 0.961 on edited copies, after the one planned repair (EXP-016). The duplicate-ID finding is not listed as a contribution while its review is pending.

### Slide 16: Limits and closing line
**Speaker:** İbrahim · **Time:** 1:06

**Script (speaker notes):**

> We also want to be clear about the limits. The system assumes that a tumour is present; it cannot say "no tumour". It works on single 2D slices from one main dataset. On the 374 outside images that are not copies of Figshare, the full system reaches 0.72 and the crop model 0.76, far below our fair test, and the referral rule loses its coverage there. The same-person review of patient IDs is still running. And it is a research prototype, not a medical device.

> Next, we plan to add tumour-free scans, move to 3D and more MRI types and hospitals, and write up the data-integrity work as a paper with our supervisor.

> If you remember one thing: a high score is only as honest as the test set behind it. We checked ours, and built a system that says when it is unsure.

**Notes for Q&A / facts:**

- 0.721 = delivered system (average), 0.756 = crop model, fold means on the 374 BDNeuro images that are not copies of Figshare (EXP-022 C1). 0.949 − 0.721 ≈ 23 points. Referral off-distribution: coverage 0.535 on the 374 (per-class rule, EXP-020); 0.265 in its worst synthetic damage condition. The 374 are "not copies of Figshare", never "truly new" (338 copy other Kaggle sets; 5 fully new). The paper is a plan.

### Slide 17: Thank you
**Speaker:** İbrahim · **Time:** 0:05

**Script (speaker notes):**

> Thank you for listening. We are happy to take your questions.

**Notes for Q&A / facts:**

- Backup slides B1–B12 follow the "Backup" divider.


## Hidden demo backups

### Slide 11: Demo backup 1/4
**Speaker:** Mudar · **Time:** as needed

**Script (speaker notes):**

> Hidden slide: use only if the live demo fails ("We recorded the same run this morning").

> Start screen. Header pills: research prototype, assumes a tumour is present.

**Notes for Q&A / facts:**

- Beat 2 (pituitary, fair test, confident and correct, Dice 0.90) is in presentation/media/backup_sequence/05_beat2_pituitary_confident_fair_test.png.

### Slide 12: Demo backup 2/4
**Speaker:** Mudar · **Time:** as needed

**Script (speaker notes):**

> Hidden slide: use only if the live demo fails ("We recorded the same run this morning").

> Meningioma, confident 98 %, but the training-data check says: Seen in training, not a fair test (Figshare slice 60, matched by whole-image correlation 1.000). A confident answer on a training image proves nothing.

### Slide 13: Demo backup 3/4
**Speaker:** Mudar · **Time:** as needed

**Script (speaker notes):**

> Hidden slide: use only if the live demo fails ("We recorded the same run this morning").

> Point at "Refer to a radiologist" first, before the big word "Glioma". Best guess glioma 59 %, expert says meningioma. Plausible types: none, so: Refer to a radiologist. Held-out slice 8, a fair test. Across all test slices: 8.8 % referred, 2.2 % wrong.

### Slide 14: Demo backup 4/4
**Speaker:** Mudar · **Time:** as needed

**Script (speaker notes):**

> Hidden slide: use only if the live demo fails ("We recorded the same run this morning").

> Dice 0.76 on this slice; 0.795 on average over all leak-free test slices. The system assumes a tumour is present; it cannot say a brain is healthy.


## Backup slides

### Slide 19: B1 Router details
**Speaker:** Mudar (suggested) · **Time:** ≈ 0:40

**Script (speaker notes):**

> We designed a router that looks at the quality of the predicted outline and sends each slice either to the crop model or to the full-image model. It reaches 0.935. A plain average of both models reaches 0.949, 0.013 higher, and the confidence interval excludes zero. Under image damage, the router keeps a slightly better worst case, 0.607 against 0.594, but that difference is not significant. So the delivered system averages; the router was planned in advance and is reported as a negative result.

**Notes for Q&A / facts:**

- EXP-014: full 0.928 [0.903, 0.949], crop32 0.941 [0.916, 0.961], router 0.935 [0.912, 0.953], average 0.949 [0.926, 0.966]; average − router +0.013 [+0.005, +0.022]; worst case average − router −0.0125 [−0.030, +0.004]. Routing's advantage is interpretability and cost (one classifier per slice), not accuracy.

### Slide 20: B2 MedSAM second opinion
**Speaker:** Mudar (suggested) · **Time:** ≈ 0:25

**Script (speaker notes):**

> We tried the foundation model MedSAM as a second opinion on our outlines. It segments worse than our own U-Net, 0.59 against 0.79 Dice, and it flags broken outlines less well than the disagreement between our own three models. It was planned in advance and is reported as a negative result.

**Notes for Q&A / facts:**

- Dice 0.593 [0.566, 0.620] vs 0.785 [0.764, 0.805] on all test slices (EXP-011); the main talk's 0.795 is on the slices without fold leakage (EXP-022). AUROC for Dice < 0.7: sam:disagree 0.717 vs ens:disagree 0.899 (EXP-011, EXP-005).

### Slide 21: B3 PMC-OA search
**Speaker:** İbrahim (suggested) · **Time:** ≈ 0:30

**Script (speaker notes):**

> We also asked whether benchmark scans are inside PMC-OA, 1.85 million figures from medical papers that are used to train medical AI models. Our copy detector found at least 20 of our 3,064 slices, from 18 patients, and 4 of them come from the dataset creators' own paper. So for this dataset, copying between public datasets is a much bigger threat than copying through papers.

**Notes for Q&A / facts:**

- Lower bound: stage 2 misses about 286 copies [131, 613], mostly tumour-free. Run time: about 3.2 h GPU search plus about 1 h CPU checking. Only 1 of 44 captions names a dataset. Single rater, intra-rater κ 0.959 (EXP-017).

### Slide 22: B4 Statistics
**Speaker:** İbrahim (suggested) · **Time:** ≈ 0:40

**Script (speaker notes):**

> Every Figshare confidence interval comes from 2,000 resamples of patients, not images. BDNeuro has no patient IDs, so there we resample images, and the detector uses Wilson intervals. The main studies were written down and committed before we ran them, including the rules for reading the result. We also checked the dataset's own folds: some IDs appear to be the same person, which affects 191 test slices. Removing them changes classification by at most 0.005, and raises Dice slightly, so we report the Dice without them.

**Notes for Q&A / facts:**

- Dice all slices → without leaky slices: 0.786 → 0.795 (EXP-022). The ID groups are from one rater; the two-rater review (EXP-023) is pending.

### Slide 23: B5 Image damage
**Speaker:** Mudar (suggested) · **Time:** ≈ 0:35

**Script (speaker notes):**

> We added noise, blur, gamma changes and a bias field, which is uneven brightness, each at three strengths: 12 damaged conditions plus the clean one. Each policy has its own worst condition. There the crop alone drops to 0.535, the full image to 0.581, and our averaged system keeps 0.594. That clearly beats the crop, but not the full image. Under damage the referral rule refers much more, but its coverage drops, which is why it is listed as a limit.

**Notes for Q&A / facts:**

- Average − crop, worst case: +0.060 [+0.043, +0.098]; average − full: +0.013 [−0.020, +0.052], not significant; the router has the best worst case, 0.607 (EXP-014). Worst conditions: crop noise s3, full gamma s3 (EXP-008). Referral: the per-class (M1) rule's overall coverage in its worst condition is 0.265, and the worst class there 0.004 (EXP-020).

### Slide 24: B6 Copy detector validation
**Speaker:** İbrahim (suggested) · **Time:** ≈ 0:45

**Script (speaker notes):**

> We set pass/fail rules before testing. The first test failed: 8.9 % false matches between "different" patients. We reviewed those matches by eye: most were real, hidden copies in the supposedly clean data, and some patient IDs appear to be the same person. After correcting the ground truth, we allowed ourselves one repair round, tuned only on the development half. It then passed every rule: 96 % recall, 0 false matches. We report both runs. A plain hash screen such as Asare's, pHash plus NCC, finds about 60 %.

**Notes for Q&A / facts:**

- 8.9 % = 49/552; 43 of the 49 were real matches (CHANGELOG 2026-12-06); 359 of 733 "clean" BDNeuro images were copies (EXP-016). "0 of 552" is the detector's false-match result after repair; it is NOT evidence for the duplicate-ID finding. Non-flip pHash + NCC (as in Asare 2026) = 0.598; plain pHash 0.614 (EXP-016).

### Slide 25: B7 Engineering details
**Speaker:** Mudar (suggested) · **Time:** ≈ 0:40

**Script (speaker notes):**

> The work is a Python library with 150 automated tests covering 71 % of 2,475 statements. Every run saves its configuration, seed and environment. Everything ran on our own laptop with a 4 GB GPU: about 6 hours to train the segmentation models, 4 hours for the classifiers, and 3.2 hours of GPU search for PMC-OA. On the GPU, one analysis takes about 150 ms and the copy check about 240 ms; the live demo runs on the CPU, where one analysis takes 1.3 to 2.1 seconds. The demo model weights, fold 3, are published as a release.

**Notes for Q&A / facts:**

- 6.1 h / 4.1 h GPU training (thesis ch6); ≈ 150 ms / ≈ 240 ms on the GPU (thesis-plan); live demo on CPU 1.3–2.1 s per analysis including rendering (demo-script.md §3).

### Slide 26: B8 MedSAM exposure
**Speaker:** İbrahim (suggested) · **Time:** ≈ 0:40

**Script (speaker notes):**

> MedSAM, a medical segmentation model, was developed using our dataset. We compared it with its parent model SAM, which never saw it, on copies of our images versus similar unseen images. We found no measurable advantage: at most 4.1 Dice points. With the PMC-OA result, this says that for this dataset, copies between public datasets matter much more than exposure through foundation models.

**Notes for Q&A / facts:**

- Image-exposure effect (difference-in-differences, Dice): +0.001 [−0.039, +0.041] (EXP-018).

### Slide 27: B9 Where the 84 % comes from
**Speaker:** İbrahim (suggested) · **Time:** ≈ 0:40

**Script (speaker notes):**

> Of BDNeuro's 5,154 tumour images, 1,682 are direct copies, 2,296 are mirrored copies and 359 are hidden copies found later with the detector: 4,337 copies, 84 %. 443 are unclear and excluded. 374 are not copies of Figshare, and that is the honest external test set. The mirrored copies alone trace back to 229 of Figshare's 233 patients, so at least 229.

**Notes for Q&A / facts:**

- Wording: the 374 are "not copies of Figshare" (338 copy other Kaggle sets; 5 fully new), never "truly new".

### Slide 28: B10 Context ring
**Speaker:** Mudar (suggested) · **Time:** ≈ 0:30

**Script (speaker notes):**

> With the expert's outline, the tumour cut out alone gives 0.870. Keeping the tumour's box gives 0.881, adding 8 pixels of surrounding tissue 0.928, 16 pixels 0.939 and 32 pixels 0.954. The full image alone is 0.928. With our own predicted outlines, as on slide 5, the box gives 0.875 and 32 pixels 0.941.

**Notes for Q&A / facts:**

- Predicted-mask series (EXP-003): masked ROI 0.849, crop 0 0.875, 8 px 0.913, 16 px 0.927, 32 px 0.941.

### Slide 29: B11 Alpha trade-off
**Speaker:** Mudar (suggested) · **Time:** ≈ 0:35

**Script (speaker notes):**

> The referral rule has one setting, alpha. At alpha 0.05 it refers 5.5 % of slices and answers 3.5 % of slices wrongly. At alpha 0.10, the setting in the demo, it refers 8.8 % and answers only 2.2 % of slices wrongly. Alpha 0.10 is the looser coverage target, 90 instead of 95 %, but it refers more, because more answer sets come out empty. We chose to refer more and be wrong less.

**Notes for Q&A / facts:**

- Be honest if asked: ADR-0013 recommended α 0.05; α 0.10 was a design choice made after EXP-020 (session 2026-12-11), not pre-registered. Referral 8.8 % [6.8, 11.3] vs 5.5 % [3.8, 7.4] (EXP-020). Standard rule (M0) at α 0.10, same file: 10.1 % referred, 98.4 % correct when answering, 1.4 wrong per 100.

### Slide 30: B12 Image vs patient split details
**Speaker:** İbrahim (suggested) · **Time:** ≈ 0:30

**Script (speaker notes):**

> Here are all three split seeds. Every seed gives about 5 points more balanced accuracy, and every confidence interval excludes zero. Meningioma, the hardest class, gains most. The image split also looks better calibrated, because almost every test slice comes from a patient the model has seen. It is one network with one training seed, and it replicates known results inside our own pipeline.

**Notes for Q&A / facts:**

- ECE after temperature scaling: patient 0.016; image 0.008 / 0.007 / 0.004. Accuracy: patient 0.938; image 0.984 / 0.979 / 0.980. Per-seed CIs: s1 +0.053 [0.035, 0.073], s2 +0.047 [0.032, 0.065], s3 +0.049 [0.032, 0.070] (EXP-024).
