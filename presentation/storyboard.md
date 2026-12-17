# Storyboard: Mediscan AI final jury presentation (Design II, 20 min)

**Revision 2 (2026-12-17).** This version matches deck revision 2 (`presentation/build/Mediscan_AI_final.pptx`). It applies every FIX/REMOVE item in `fact-check.md`, PLAN.md "Decisions after Round 3", and the contradiction fixes in `jury-review.md`:
- a new engineering slide (slide 7);
- slide 9 (PMC-OA) cut to about 1 min;
- slide 8 shows 0.756 labelled "crop model" and 0.721 labelled "delivered system";
- a closing take-home line on slide 17.

The spoken scripts below are the speaker notes in the deck, word for word. Revision 1 is in git history (commit b115d4f).

Storyline: a detective story. "Our model scored 93 %. It was wrong."
1. We audited ourselves.
2. We rebuilt the system, as tested software.
3. A public "external" dataset turned out to be mostly copies of the dataset we trained on.
4. We built a tool to find such copies.
5. The system refers hard cases instead of guessing.
6. Live demo.
7. Contributions.

Ground rules for every slide:
- One message per slide. The title is that message, as a sentence.
- Every number on a slide or in a script is in that slide's source table. `EXP-0xx` = `project-log/experiments/EXP-0xx-*.md`.
- Plain words. Glosses:
  - **Dice** = overlap with the expert outline, 0 to 1.
  - **Balanced accuracy** = average hit rate over the three tumour types.
  - **Patient-wise split** = no patient ID in both training and test.
  - **Referral** = the system says "refer to a radiologist" instead of answering.
- Wording rules (fact-check):
  - Figshare is "the dataset we trained on", never "our own data".
  - BDNeuro is "a public 'external' dataset", never "a new hospital".
  - The 374 images are "not copies of Figshare", never "truly new".
  - The patient count is "at least 229 of Figshare's 233 patients".
  - Referral is "a safety net on data like ours, not a promise".
  - The outline is "the expert outline", never "the doctor's" or "the radiologist's".
- Speakers (PLAN.md):
  - **İbrahim** = slides 1–4 and 8–9.
  - **Mudar** = slides 5–7 and 10–18.
  - Hand-offs: end of 4 (→ Mudar), end of 7 (→ İbrahim), end of 9 (→ Mudar).

Deck order: main slides 1–11, hidden demo backups 12–15, main slides 16–18, then the Backup divider (19) and B1–B9 (20–28).

---

## Slide 1 — We scored 93 % on a public "external" dataset, and most of it was copies
- **Speaker:** İbrahim · **Time:** 1:00
- **On-slide text:** "Mediscan AI" · "93 %" (red strike-through) · "93 % on a public 'external' dataset. Most were copies of the dataset we trained on." · names · supervisor · department, university, 2026
- **Visual:** dark title slide, darkened MRI (Figshare row 9) on the right; red strike line over "93 %" (static; add a Wipe animation in PowerPoint if wanted).
- **Spoken script:**
  Good morning. We are Mudar Shawakh and İbrahim Gökdemir, and this is Mediscan AI: a system that finds a brain tumour on an MRI scan and says which type it is.
  We will start with our best result. We tested our classifier on a public dataset, published as a separate collection and said to come from another hospital, and it scored 93 %.
  It was also wrong. Most of those "new" images were copies of the dataset we had trained on, most of them mirrored. This semester was about questions like this one: is our result real, how do we prove it, and what should the system do when it is not sure?
  In the next twenty minutes you will see how we found it, what we built because of it, and a live demo.

| Number | Meaning in plain words | Source |
|---|---|---|
| 93 % (0.931) | Balanced accuracy of the **crop classifier** on 3,030 BDNeuro images | `EXP-009` results table |
| "most were copies", "most of them mirrored" | Of those 3,030, 2,296 mirrored + 359 hidden = 2,655 (88 %) were Figshare copies (derived, not shown) | `EXP-012` results_b.json; `EXP-016` thresholds_repair.json; `EXP-022` C1 |

---

## Slide 2 — The task: outline the tumour, then name its type
- **Speaker:** İbrahim · **Time:** 0:50
- **On-slide text:** MRI slice → Step 1 · U-Net "draws the outline" → Step 2 · CNN "names the type" → Decision "Answer or Ask a radiologist" · "3,064 slices · 233 patients · 3 types"
- **Visual:** native flow with the raw slice (row 9), the same slice with the **expert** outline, a type card, and the decision.
- **Spoken script:**
  The task has two steps. First the system draws the outline of the tumour on the MRI slice; this is called segmentation. Then it looks at the tumour and says which of three common types it is: glioma, meningioma or pituitary tumour. The type matters because they need different treatment plans.
  We use a public dataset from Cheng and colleagues: 3,064 MRI slices from 233 patients, each with an expert outline provided with the dataset.
  In semester 1 we built this pipeline, and the committee told us, fairly, that the idea is common. So in semester 2 we did not just make it bigger. We first checked whether our own results could be trusted.

| Number | Meaning | Source |
|---|---|---|
| 3,064 / 233 / 3 | Slices, patients, types | `EXP-001` |

---

## Slide 3 — We audited ourselves: half of our old test set was training images
- **Speaker:** İbrahim · **Time:** 1:10
- **On-slide text:** "60 of 110 test images were also training images" · "100 % on those · 80 % on the rest"
- **Visual:** `presentation/figures/fig_semester1_audit.png`.
- **Spoken script:**
  The first thing we did this semester was to audit our own semester-1 work. We found two problems.
  First, the test folder had 110 images, and 60 of them, 55 %, were also in the training folder. On those 60 our classifier was 100 % correct, because it had already seen them. On the 50 images it had not seen, it was 80 % correct. The number semester 1 would have reported was 91 %, and it was not a real test result.
  Second, the data had been split image by image, not patient by patient. One patient has many slices, so the model could learn a patient from one slice and be tested on that patient's neighbouring slice.
  And our main idea, classifying only the cut-out tumour, scored 46 % on clean images. That is close to always guessing the most common type, which gives 44 %. So we had to rebuild the evaluation first.

| Number | Meaning | Source |
|---|---|---|
| 110 / 60 / 55 % | Test images / also in training / share | `EXP-000` |
| 100 % / 80 % [0.670, 0.888] / 91 % | Seen / clean / what semester 1 would have printed | `EXP-000` |
| 46 % vs 44 % | Tumour-only pipeline on clean images vs majority class | `EXP-000` |
| 43 of 50 (Q&A only) | "Clean" test images from training patients | `EXP-000` |

---

## Slide 4 — We rebuilt the test so that no patient ID is in two folds
- **Speaker:** İbrahim · **Time:** 0:50 · ends with **→ hand over to Mudar (slides 5–7)**
- **On-slide text:**
  - "Semester 1: by image" / "Semester 2: by patient" (native schematic)
  - "0 shared IDs" · "233 patients · 5 folds" · "95 % confidence intervals from resampling patients (Figshare)"
  - "Later found: 7 subjects under 2 IDs (191 test slices); classification moves ≤ 0.005"
- **Spoken script:**
  The fix is simple to say. We split by patient: all slices of one patient go into the same group, and we use the dataset's own five groups, or folds. We train on some folds and test on a fold the model has never seen, five times, so every patient is tested exactly once. No patient ID is in two folds. A later check found 7 people stored under two IDs; that touches 191 test slices and changes classification by at most half a point.
  Every Figshare result has a 95 % confidence interval from resampling patients. The external dataset has no patient IDs, so there we resample images.

| Number | Meaning | Source |
|---|---|---|
| 0 shared IDs; 233; 5 folds | Patient IDs in more than one fold; patients; folds | `EXP-001` |
| 7 subjects, 191 slices, ≤ 0.005 | Same subject under two IDs; leaky test slices; largest change in classification | `EXP-022` C2 |
| 95 % CI | Patient bootstrap on Figshare; image bootstrap on BDNeuro | thesis `front.md`; `EXP-009` (limitation) |

(Tests and coverage moved from this slide to slide 7.)

---

## Slide 5 — On a fair test, our tumour outlines improved from 0.519 to 0.795
- **Speaker:** Mudar · **Time:** 0:40
- **On-slide text:** "0.519 → 0.795" · "Dice = overlap with the expert outline (0–1)" · "Same patients, same 5 folds, slices without fold leakage"
- **Visual:** `presentation/figures/fig_seg_before_after.png`.
- **Spoken script:**
  With a fair test in place, we could measure real progress. For the outline we use the Dice score: the overlap between our outline and the expert outline, from 0 to 1.
  The semester-1 network, tested fairly, reaches 0.52. Most of the gain came from a better training recipe on the same network. A pretrained encoder added a little more. Today the system reaches 0.80.
  One type stays hard: glioma, a tumour with fuzzy borders. Its Dice is 0.69, against 0.89 for meningioma.

| Number | Meaning | Source |
|---|---|---|
| 0.519 → 0.795 [0.773, 0.816] | Semester-1 U-Net vs final ResNet-34 U-Net, slices without fold leakage | `EXP-022` results_c2.json |
| 0.508 → 0.786 | Same on all slices (figure footnote) | `EXP-022` C2 |
| +0.250 / +0.027 | Recipe / encoder gain (all slices) | `EXP-002` |
| 0.69 / 0.89 | Glioma / meningioma Dice (all slices) | `EXP-002` |

---

## Slide 6 — Context is the missing ingredient: show the tumour and its surroundings
- **Speaker:** Mudar · **Time:** 1:10 · Mudar continues with slide 7
- **On-slide text:** "0.733 → 0.949" · "Balanced accuracy = average hit rate over the 3 types" · "Tumour + 32 px of surrounding tissue, averaged with the full image"
- **Visual:** `presentation/figures/fig_cls_before_after.png` (0.733 / 0.928 / 0.941 / 0.949).
- **Spoken script:**
  For the type, we asked a simple question: what should the classifier look at? In semester 1 we cut out only the tumour and blacked out everything else. It turns out that this throws away the most useful information.
  When we give the classifier the tumour plus a small ring of surrounding tissue, 32 pixels, accuracy rises step by step as the ring gets wider. Where a tumour sits, and what is next to it, helps to tell the types apart.
  Our final system combines two views, the crop and the full image, and averages their answers. On the fair test it reaches 0.95 balanced accuracy, with a confidence interval from 0.93 to 0.97. The fair semester-1 baseline was 0.73. Same patients, same folds.
  So on the familiar data the system is now strong. Before we test it on data from somewhere else, one slide on how we built it.

| Number | Meaning | Source |
|---|---|---|
| 0.733 → 0.949 [0.926, 0.966] | Fair semester-1 baseline → delivered system | `results-summary.md` (EXP-003); `EXP-014` |
| "rises step by step" | 0.870 → 0.881 → 0.928 → 0.939 → 0.954 (expert masks), backup B8 | `EXP-003` |
| 2015 authors (Q&A only) | Cheng 2015: 83.5 → 88.2 % | `presentation-bank.md` |

---

## Slide 7 — We built it as tested, reproducible software (NEW in revision 2)
- **Speaker:** Mudar · **Time:** 0:50 · ends with **→ hand over to İbrahim (slides 8–9)**
- **On-slide text:**
  - Diagram: "Demo app", "YAML configs", "40 scripts" above a "mediscan library" box. Inside the box: data + patient splits, models, pipeline, conformal referral, copy detector, metrics + CIs.
  - "150 tests" · "71 % of 2,475 statements covered"
  - "14 decision records (ADRs)" · "Config + seed saved with every run" · "Plans committed before the runs" · "Branches + Conventional Commits"
- **Visual:** a native, simplified redraw of `images/fig_components.png`. The full diagram stays as backup B5. "Copy detector" is `src/mediscan/dedup`.
- **Spoken script:**
  This is a software engineering project, so here is how we built it. Everything is one Python library, mediscan. The demo app and 40 scripts for data, training, evaluation and figures all use it, and every run copies its YAML config and seed into its own folder, so any number can be reproduced.
  150 automated tests cover 71 % of 2,475 statements. While rebuilding, we found that the semester-1 conversion had flipped every image across its diagonal; that is what tests are for.
  We wrote 14 decision records, committed the analysis plans of our main studies before running them, and worked on git branches with conventional commits. İbrahim will now take the external test.

| Number / claim | Meaning | Source |
|---|---|---|
| 150 tests; 71 % of 2,475 | pytest tests; statement coverage | thesis `ch4.md` l. 67, l. 87 |
| 40 scripts (data, training, evaluation, figures); configs copied into the run folder | Components | `images/fig_components.png` |
| 14 ADRs | Files ADR-0001 … ADR-0014 | `project-log/decisions/` (counted 2026-12-17) |
| Plans committed before runs | Main studies | `EXP-012.md:3`, `EXP-018.md:3`, `EXP-022.md:3` |
| Branches + Conventional Commits | Git workflow | `ADR-0003` |
| Diagonal flip | Semester-1 conversion never transposed | `EXP-001` |

---

## Slide 8 — A public "external" dataset: 84 % of its tumour images are copies of the dataset we trained on
- **Speaker:** İbrahim · **Time:** 1:35
- **On-slide text:**
  - "84 %" · "4,337 of 5,154 tumour images were copies" · "traced to at least 229 of Figshare's 233 patients"
  - "0.931 → 0.845 → 0.756" with the label "crop model, as copies are removed"
  - "0.721 delivered system, same 374"
  - Credit line: "Confirms Asare 2026 and Uddin & Ferdouse 2026; overlaps Farhan et al. 2026 (submitted). Adds: tracing the copies to Figshare patients, and how much they inflated a Figshare-trained model's external score (0.93 → 0.76)."
- **Visual:** `presentation/figures/fig_external_reveal.png`. The dashed line in it is 0.941, the same crop model on our fair test.
- **Spoken script:**
  Thank you, Mudar. Remember the 93 % from our first slide? It came from BDNeuro-MRI, a public dataset published in 2026 as a separate collection.
  We did not trust it, so we checked it for copies of Figshare, the dataset we trained on, in three rounds: exact copies, mirrored copies, and copies that were slightly rotated, stretched or cropped, found with the tool on the next slide. A plain hash check, like the one earlier audits such as Asare's used, misses all 2,296 mirrored copies. After each round the crop model's score fell: 0.93, then 0.85, then 0.76.
  In total, 4,337 of the 5,154 tumour images, 84 %, are copies of Figshare, and the mirrored copies alone trace to 229 of its 233 patients. Two other groups reported this in 2026, one peer-reviewed and one preprint, and a third study overlaps. What we add is the tracing to individual patients, and how much the copies inflated a Figshare-trained model's external score.
  On the 374 images that are not copies of Figshare, the crop model scores 0.76 and our delivered system 0.72. That is about 23 points below its score on our fair test. It is the honest number, and it is the one we report.

| Number | Meaning | Source |
|---|---|---|
| 4,337 / 5,154 (84 %) | 1,682 direct + 2,296 mirrored + 359 hidden copies | `EXP-009`; `EXP-012` results_b.json; `EXP-016` thresholds_repair.json |
| ≥ 229 of 233 | Patients of the 2,296 mirrored copies alone (`flagged_patients`); no union over all copies is stored | `EXP-012` results_b.json |
| 0.931 → 0.845 → 0.756 | Crop model on 3,030 / 733 / 374 images | `EXP-009`; `EXP-012` B; `EXP-022` C1 |
| 0.721 | Delivered system on the 374 | `EXP-022` C1 |
| ~23 points | 0.949 − 0.721 (delivered vs delivered) | `EXP-014`; `EXP-022` |
| 2,296 missed by hash-only screens | EXP-015, narrowed per thesis-plan §10.2 | `thesis-plan.md` §10 |
| Prior work | Asare 2026 (arXiv preprint); Uddin & Ferdouse 2026 (peer-reviewed, flip-aware, 79.0 %); Farhan et al. 2026 (submitted) | `research/literature-matrix.md` rows 12, 30, 31; `thesis-plan.md:172` |

---

## Slide 9 — Our copy detector finds 96 % of edited copies; 1.85 M paper figures hold at least 20 of our slices
- **Speaker:** İbrahim · **Time:** 0:50 (cut from 1:30) · ends with **→ hand over to Mudar (slides 10–11 and 16–18)**
- **On-slide text:** "96 % of copies we edited ourselves found" · "0 of 552 look-alike slices of other patients falsely matched" · funnel 1,848,719 → 14,333 → 46 → 44 · "at least 20 of our 3,064 slices (0.65 %), from 18 patients"
- **Spoken script:**
  To find copies that are rotated, cropped or pasted into a figure, we built a copy detector: a fast search with an image-recognition network, then a pixel-by-pixel check. On thousands of copies we edited ourselves it finds 96 %, with zero false matches on 552 look-alike slices from other patients.
  Then we asked a bigger question: are benchmark scans inside PMC-OA, 1.85 million figures from medical papers that are used to train medical AI models? The search found at least 20 of our 3,064 slices, from 18 patients. So for this dataset, copying between public datasets is a much bigger threat than copying through papers. The same detector runs inside our demo.

| Number | Meaning | Source |
|---|---|---|
| 96 % (0.961) [0.953, 0.967] | Recall on synthetic edits, test half, after the one pre-specified repair | `EXP-016` l. 243 |
| 0 of 552 | False matches, Wilson [0, 0.69 %] | `EXP-016` l. 244 |
| 1,848,719 / 14,333 / 46 / 44 | Funnel | `EXP-017` |
| ≥ 20 slices (0.65 %), 18 patients | A lower bound (stage 2 misses ≈ 286 copies; 4 slices are from the creators' own 2012 paper) | `EXP-017`; `thesis-plan.md` §10.11 |

---

## Slide 10 — When it is unsure, it says "ask a radiologist" instead of guessing
- **Speaker:** Mudar · **Time:** 1:30
- **On-slide text:** "Out of 100 slices: 89 answered correctly · 9 referred · 2 answered wrongly" · "When it answers: 97.6 % correct" · "A safety net on data like ours, not a guarantee"
- **Visual:** native 10 × 10 waffle (teal / grey / red).
- **Spoken script:**
  The last part is about safety. A doctor does not need a system that is always confident. A doctor needs one that knows when it might be wrong.
  So our system does not have to answer every time. It uses a statistical rule called conformal prediction. The rule is calibrated on patients the model has not seen, and it gives the set of tumour types that are still plausible for this slice. If exactly one type is left, the system answers. If not, it says "refer to a radiologist".
  The result, on our fair test, out of every 100 slices: about 89 are answered correctly, about 9 are referred, and about 2 are answered wrongly. When it does answer, it is right 97.6 % of the time. Hard cases, like the meningioma in the demo, are what it refers.
  Think of it as a safety net on data like ours, not a promise. It aims to keep the right type in its answer set 90 % of the time and reaches 89 %. There is no guarantee per class, meningioma reaches 87 %, and none on new data. Now let us show you the system live.

| Number | Meaning | Source |
|---|---|---|
| 8.8 % / 2.2 % / 89 | Referred; wrong = (1 − 0.0881) × (1 − 0.9764); 100 − 8.8 − 2.2 (derived) | `EXP-020` results.json (`a0.1|M1`) |
| 97.6 % [0.960, 0.988] | Accuracy when it answers | same key |
| 89 % vs 90 %; meningioma 87 % | Marginal coverage vs target; meningioma coverage (lower bound 0.79); per-class rule not met | `EXP-020` l. 70, 86 |

(The revision-1 sentence linking referral to glioma was removed: meningioma is the weak class for referral.)

---

## Slide 11 — LIVE DEMO: see demo-script.md
- **Speaker:** Mudar drives the demo; İbrahim operates the laptop · **Time:** 4:00
- **On-slide text:** "LIVE DEMO" · "1 Fair test? · 2 Confident answer · 3 Hard case → referred · 4 Compare with the expert" · "Running live on this laptop, offline, on the CPU"
- **Beats:** exactly as in `presentation/demo-script.md`. Wording is now "the expert's" outline, and the average is "0.795 on average over all leak-free test slices".
- **Hidden backups 12–15:** start screen; beat 1 "not a fair test"; beat 3; beat 4.
  - Beat 3's slide is titled "Beat 3: it does not guess, it says 'Refer to a radiologist'". A large callout "Refer to a radiologist" sits beside the screenshot, with "Best guess: glioma 59 %" and "Expert: meningioma".
  - Point at the referral first, because "Glioma" is the largest text in the app.

---

## Slide 16 — What we contributed
- **Speaker:** Mudar · **Time:** 1:10
- **On-slide text:**
  - Card 1: "Honest re-evaluation, rebuilt system" · 0.733 → 0.949 · 0.519 → 0.795
  - Card 2: "Copy audit + copy detector" · 84 % copies, "≥ 229 of 233 patients" · 96 % "of edited copies found"
  - Card 3: "Referral instead of guessing" · 9 referred · 2 wrong per 100 slices
  - Credit line: "Card 2 confirms Asare 2026 and Uddin & Ferdouse 2026 and overlaps Farhan et al. 2026 (submitted). Ours: tracing the copies to Figshare patients, and their inflation of a Figshare-trained model's external score (0.93 → 0.76)."
- **Spoken script:**
  To sum up, we contributed three things.
  First, an honest re-evaluation. We found that our own semester-1 results were not valid, built a fair, patient-wise test, and rebuilt the system as tested software. On that fair test it reaches 0.95 for the tumour type and 0.80 for the outline.
  Second, data integrity. Like two other 2026 audits, we found that a public "external" dataset is 84 % copies of Figshare, the dataset we trained on. What is ours: we traced the copies to at least 229 of its 233 patients, and measured how much they inflated our external score, from 0.93 to 0.76. We also built and validated a copy detector, searched 1.85 million paper figures with it, and put it into the product as a "fair test" check.
  Third, safety. The system refers about 9 in 100 slices to a radiologist and gets about 2 in 100 wrong, instead of guessing on every slice.
- **Numbers & sources:** as slides 5, 6, 8, 9 and 10.

---

## Slide 17 — What it cannot do yet, and what we take home
- **Speaker:** Mudar · **Time:** 1:05
- **On-slide text:**
  - Limits: "Assumes a tumour is present" · "2D slices, one main dataset" · "Images not copied from Figshare: 0.72" · "Prototype, not a medical device"
  - Next: "Tumour-free scans" · "3D, more MRI types and hospitals" · "Paper with our supervisor (planned)"
  - Take-home (large): "A high score is only as honest as the test set behind it. We checked ours, and built a system that says when it is unsure."
  - The source line labels 0.721 as the delivered system.
- **Spoken script:**
  We also want to be clear about the limits. The system assumes that a tumour is present: it cannot say "no tumour", and the demo says so on every result. It works on single 2D slices from one main dataset of 233 patients. On the 374 images that are not copies of Figshare, our delivered system drops to 0.72, and the referral rule loses its coverage there and on damaged images. It is a research prototype, not a medical device.
  Next, we plan to add tumour-free scans, move to 3D and more MRI types and hospitals, and write up the data-integrity work as a paper with our supervisor.
  If you remember one thing: a high score is only as honest as the test set behind it. We checked ours, and built a system that says when it is unsure.

| Number | Meaning | Source |
|---|---|---|
| 0.72 (0.721) | Delivered system on the 374 images not copied from Figshare | `EXP-022` C1 |
| Coverage off-distribution | 0.535 on the 374; 0.265 for the per-class rule in its worst damage condition | `EXP-020` |
| Paper | A plan; the supervisor has not yet read the outline | `HANDOFF.md` |

---

## Slide 18 — Thank you
- **Speaker:** Mudar · **Time:** 0:05
- **On-slide text:** "Thank you. Questions?" · names · supervisor · "Code, tests and the demo model weights are released." · department, university, 2026
- **Spoken script:** Thank you for listening. We are happy to take your questions.

---

# Backup slides (Q&A only; speakers suggested)

## B1 — Two ideas we tested did not work, and we report them
- Charts: average 0.949 vs router 0.935; "Outline: Dice (all test slices)", our U-Net 0.785 vs MedSAM 0.593.
- Note: the 0.785 is on all test slices, pooled (EXP-011); slide 5's 0.795 is on leak-free slices (EXP-022).
- **Script:** We designed a router that picks the crop or the full image depending on outline quality. A plain average of both did as well or better, so the final system averages. We also tried the foundation model MedSAM as a second opinion on our outlines. It segments worse and flags broken outlines less well. Both were planned in advance and are reported as negative results.

## B2 — How we kept the statistics honest
- Cards:
  - "Patient-level CIs": Figshare: 2,000 resamples of patients; BDNeuro (no patient IDs): images.
  - "Plans written before results".
  - "Leaks checked": 7 subjects with two IDs → 191 test slices; classification moves ≤ 0.005.
- **Script:** Every Figshare confidence interval comes from 2,000 resamples of patients, not images. BDNeuro has no patient IDs, so there we resample images, and the detector uses Wilson intervals. The main studies were written down and committed before we ran them, including the rules for reading the result. We also checked the dataset's own folds: 7 subjects appear under two IDs, which affects 191 test slices. Removing them changes classification by at most 0.005, and raises Dice slightly, so we report the non-leaky Dice.

## B3 — Under image damage, averaging two views is more robust than the crop alone
- On-slide: "0.594 vs 0.535" · "Each in its own worst condition: average vs crop" · "12 damaged conditions + clean = 13: noise, blur, gamma, bias field × 3 strengths". Figure: `images/fig_severity.png`.
- **Script:** We added noise, blur, gamma changes and a bias field, which is uneven brightness, each at three strengths: 12 damaged conditions plus the clean one. Each policy has its own worst condition. There the crop alone drops to 0.535, the full image to 0.581, and our averaged system keeps 0.594. That clearly beats the crop, but not the full image. Under damage the referral rule refers much more, but its coverage drops, which is why it is listed as a limit.
- Sources:
  - Average − crop: +0.060 [+0.043, +0.098]. Average − full: +0.013 [−0.020, +0.052], not significant. Router worst case: 0.607 (EXP-014).
  - Worst conditions: crop noise s3, full gamma s3 (EXP-008).
  - Per-class (M1) rule's overall coverage in its worst condition: 0.265; worst class there: 0.004 (EXP-020).

## B4 — The copy detector: validated before use, and its first test failed
- Chart: pHash 0.614, flip-aware pHash + NCC 0.728, 64² flip/rotate correlation 0.774, our detector 0.961. Steps: first test failed → hidden copies found → one planned repair → passed.
- **Script:** We set pass/fail rules before testing. The first test failed: 8.9 % false matches between "different" patients. A human review showed that most of these were real copies. They were hidden in the supposedly clean data, and some patients had two IDs. After correcting the ground truth, we allowed ourselves one repair round, tuned only on the development half. It then passed every rule: 96 % recall, 0 false matches. We report both runs. A plain hash screen such as Asare's, pHash plus NCC, finds about 60 %.
- Prior screens (notes):
  - Asare 2026: pHash + NCC; the non-flip version scores 0.598.
  - Uddin & Ferdouse 2026: flip-aware.
  - Farhan et al. 2026 (submitted): duplicate-screened BDNeuro.

## B5 — Engineering: tested, reproducible, runs on a laptop
- `images/fig_components.png` · 150 automated tests · 71 % statement coverage · 4 GB laptop GPU · "Released: demo model weights (fold 3)".
- **Script:** The work is a Python library with 150 automated tests covering 71 % of 2,475 statements. Every run saves its configuration, seed and environment. Everything ran on our own laptop with a 4 GB GPU: about 6 hours to train the segmentation models, 4 hours for the classifiers, and 3.2 hours of GPU search for PMC-OA. On the GPU, one analysis takes about 150 ms and the copy check about 240 ms; the live demo runs on the CPU, where one analysis takes 1.3 to 2.1 seconds. The demo model weights, fold 3, are published as a release.

## B6 — Did a foundation model "remember" our dataset? No measurable effect
- "≤ 4.1 Dice points: upper bound of any advantage". Figure: `images/fig_exp018_forest.png`.
- **Script:** MedSAM, a medical segmentation model, was developed using our dataset. We compared it with its parent model SAM, which never saw it, on copies of our images versus similar unseen images. We found no measurable advantage: at most 4.1 Dice points. With the PMC-OA result, this says that for this dataset, copies between public datasets matter much more than exposure through foundation models.

## B7 — Where the 84 % comes from: three kinds of copies
- Figure: `fig_bdneuro_copies.png` (regenerated; its headline now says "traced to at least 229 of the 233 Figshare patients"), shown in full.
- **Script:** Of BDNeuro's 5,154 tumour images, 1,682 are direct copies, 2,296 are mirrored copies and 359 are hidden copies found later with the detector: 4,337 copies, 84 %. 443 are unclear and excluded. 374 are not copies of Figshare, and that is the honest external test set. The mirrored copies alone trace back to 229 of Figshare's 233 patients, so at least 229.

## B8 — The wider the ring of surrounding tissue, the better the type
- `fig_context_margin.png`: 0.870 / 0.881 / 0.928 / 0.939 / 0.954; full image 0.928 (EXP-003).

## B9 — At α 0.10 the system refers more and is wrong less often than at α 0.05
- `fig_referral.png`: referred 5.5 % [3.8, 7.4] vs 8.8 % [6.8, 11.3]; wrong 3.5 % vs 2.2 %.
- **Script:** The referral rule has one setting, alpha. At alpha 0.05 it refers 5.5 % of slices and answers 3.5 % of slices wrongly. At alpha 0.10, the setting in the demo, it refers 8.8 % and answers only 2.2 % of slices wrongly. Alpha 0.10 is the looser coverage target, 90 instead of 95 %, but it refers more, because more answer sets come out empty. We chose to refer more and be wrong less.
- Be honest if asked: ADR-0013 recommended α 0.05. α 0.10 was a design choice made after EXP-020, not pre-registered.

---

# Timing check (revision 2; words ÷ 130 wpm, measured from the deck notes)
| Slide | Speaker | Words | Est. |
|---|---|---|---|
| 1 Hook | İbrahim | 135 | 1:02 |
| 2 Task | İbrahim | 114 | 0:52 |
| 3 Self-audit | İbrahim | 156 | 1:12 |
| 4 Patient split | İbrahim | 109 | 0:50 |
| 5 Dice | Mudar | 83 | 0:38 |
| 6 Classification | Mudar | 150 | 1:09 |
| 7 Engineering (new) | Mudar | 111 | 0:51 |
| 8 BDNeuro copies | İbrahim | 205 | 1:34 |
| 9 Detector + PMC-OA | İbrahim | 112 | 0:51 |
| 10 Referral | Mudar | 195 | 1:30 |
| 11 Live demo | Mudar (İbrahim at laptop) | — | 4:00 |
| 16 Contributions | Mudar | 155 | 1:11 |
| 17 Limits + take-home | Mudar | 139 | 1:04 |
| 18 Thank you | Mudar | 11 | 0:05 |
| **Total** | İbrahim 6:23 · Mudar 10:30 | 1,775 + demo | **16:53** |

The talk fits the 17:00 target at 130 wpm. In the room, add about 3 s per slide change and 10 s per hand-over, which makes it about 18:00 (jury-review §2). If a rehearsal runs long, cut demo beat 4 to 30 s first.
