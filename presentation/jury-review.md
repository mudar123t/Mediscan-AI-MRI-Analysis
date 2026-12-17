# Jury review (simulated): Mediscan AI final presentation

Date: 2026-12-16 · Reviewed: `presentation/build/render/slide-01…27.png` (all 27 images looked at), speaker notes extracted from `presentation/build/Mediscan_AI_final.pptx`, `storyboard.md`, `demo-script.md`, `PLAN.md`. Answers use only numbers from project files, and each one names its source.

Jurors simulated:
- **SE**: software-engineering professor. Cares about architecture, testing, reproducibility, project management, and what the students built.
- **ML**: AI/ML professor. Cares about leakage, statistics, baselines, and novelty.
- **NS**: non-specialist member. Cares about the story and the value.

---

## 1. Five-second test (main slides)

| # | What a juror takes away in 5 s | Intended? | Verdict | Concrete fix (≤ 2 lines) |
|---|---|---|---|---|
| 1 Hook | "93 %, crossed out: the score was fake." | Yes | **Keep** (one wording fix) | Put the red strike on a click, so the juror reads 93 % before seeing that it is false. "'new' hospital's images" → "a 'new' public dataset": BDNeuro is a dataset, not a hospital (risk already flagged in HANDOFF). |
| 2 Task | "Slice → outline → type → answer or refer." | Yes | **Simplify** | Add a small "NEW in semester 2" tag on the Decision box, and add a "fair-test check" step. The demo's first beat shows that step, but the pipeline picture leaves it out. |
| 3 Self-audit | "60 of 110 test images were training images: 100 % vs 80 %." | Yes, but the right-hand pair (92 % / 46 %) is too much at a glance | **Simplify** | On the right-hand pair, draw a dashed line at the 44 % "always guess the most common type" rate, so 46 % reads as "no better than guessing" without explanation. The title says "half" but the number is 55 %: write "more than half". |
| 4 Patient split | "Split by patient, 0 shared, 150 tests." | Yes | **Fix** | "0 shared" contradicts backup B2 (7 subjects stored under two IDs, 191 test slices). Write "0 shared patient IDs", with a footnote: "7 subjects later found under 2 IDs: effect ≤ 0.005 (B2)". |
| 5 Dice | "Outline quality 0.519 → 0.795." | Yes | **Keep** | Optional: add "glioma 0.69 · meningioma 0.89" under the big number, because the talk asks the jury to "remember glioma". |
| 6 Classification | "0.733 → 0.949." The *context* message in the title is **not visible**: the bars are labelled by model name, not by what the classifier sees. | Partly | **Simplify** | Put a thumbnail of the "tumour + 32 px ring" crop above the third bar, and of "crop + full image" above the fourth. The title's idea then shows in the picture. |
| 7 BDNeuro copies | "84 % copies." Then confusion: the big teal number is **0.756**, but the speaker says, and slide 16 shows, **0.72**. | Mostly | **Fix** | Use one honest number everywhere. Either make the third bar the delivered system (0.721) or label 0.756 as "crop model only". The chain on the left must end on the same number the speaker says. |
| 8 Detector + PMC-OA | "96 %, 0 false alarms, a funnel from 1.85 M to 44." The *finding* (copying through papers is rare) is not in the title. "44 figures" vs "20 slices" is not explained. | No | **Simplify** | Title: "Our copy detector finds 96 % of edited copies; among 1.85 M paper figures, only 20 of our slices." Label the last arrow: "44 figures = 20 distinct slices". |
| 9 Referral | "Out of 100: 89 right, 9 referred, 2 wrong." | Yes. The clearest slide in the deck. | **Keep** | Build the waffle in three clicks (teal → grey → the 2 red squares last). |
| 10 Demo | "Live demo, 4 beats." | Yes | **Keep** | None. |
| 15 Contributions | "Three contributions with numbers." It does not say **what is new compared with the literature**, which is the committee's semester-1 objection, and it has no software contribution. | Partly | **Fix** | Under card 2, add: "confirms Asare / Uddin & Ferdouse 2026; new: patient tracing, measured inflation, validated detector in the product". Under card 1, add: "tested library (150 tests) + demo app". |
| 16 Limits | "Limits: tumour assumed, 2D, 0.72, prototype." | Yes | **Fix** | "New hospital: 0.72" breaks the project's own wording rule: 338 of the 374 images copy other Kaggle sets and only 5 are fully new (EXP-022). Write "Images not copied from our data: 0.72". |
| 17 Thank you | "Questions." | Yes | **Keep** | "Code, tests and model weights are released" has no link: add the release URL or a QR code. Add a one-line take-home under "Thank you" so the talk does not end on the limits list. |

Hidden demo backups 11–14 are readable. In 13, the word "Glioma" is the largest text on screen while the badge says "Refer". A non-specialist reads "Glioma". During beat 3, point at the badge **first**.

---

## 2. Timing

Method: words in each spoken script (notes text before the "Time:" line, without the "Speaker:" line) ÷ 130 wpm. The demo is counted at its fixed 4:00.

| Slide | Speaker | Words | Est. at 130 wpm | Planned | Δ |
|---|---|---|---|---|---|
| 1 Hook | İbrahim | 137 | 1:03 | 1:00 | +0:03 |
| 2 Task | İbrahim | 114 | 0:52 | 1:00 | −0:08 |
| 3 Self-audit | İbrahim | 171 | 1:18 | 1:30 | −0:12 |
| 4 Patient split | İbrahim | 126 | 0:58 | 1:00 | −0:02 |
| 5 Dice | Mudar | 93 | 0:42 | 1:00 | −0:18 |
| 6 Classification | Mudar | 164 | 1:15 | 1:30 | −0:15 |
| 7 BDNeuro copies | İbrahim | 238 | 1:49 | 2:00 | −0:11 |
| 8 Detector + PMC-OA | İbrahim | 207 | 1:35 | 1:30 | +0:05 |
| 9 Referral | Mudar | 189 | 1:27 | 1:30 | −0:03 |
| 10 Live demo | Mudar (İbrahim at laptop) | script | 4:00 | 4:00 | 0 |
| 15 Contributions | Mudar | 134 | 1:01 | 1:00 | +0:01 |
| 16 Limits | Mudar | 107 | 0:49 | 0:45 | +0:04 |
| 17 Thank you | Mudar | 11 | 0:05 | 0:15 | −0:10 |
| **Total** | | **1,691 + demo** | **16:54** | **18:00** | **−1:06** |

Split by speaker: İbrahim ≈ 7:35, Mudar ≈ 9:19 (including the demo).

**Realistic estimate.** On paper it fits. In a defence, speakers lose about 3 s per slide change, about 10 s per hand-over (there are 3), and slow down under stress. At 120 wpm with those losses the talk runs to about **18:40**. The demo also tends to overrun: CPU analysis takes 1.3–2.1 s per click (demo-script §3), plus the drag-and-drop. **Treat 18:00 as at risk.**

**Where to cut, if a rehearsal runs over 18:00 (about 2:00 available):**
1. Slide 8, about −0:40. Drop the "three hours on our laptop GPU" sentence and the "1 of 44 captions" sentence, keeping the result in one sentence. The PMC-OA search is the step furthest from this jury's interests.
2. Slide 7, about −0:25. Do not narrate the three removal rounds; the bars show them. Keep the copy types, 84 %, the 229 patients, the "confirms two audits, new here…" sentence, and 0.72.
3. Demo beat 4 down to 0:30, about −0:25. Already planned in the notes.
4. Slide 3, about −0:20. Drop "Even 43 of the 50 clean images…"; it is a good Q&A answer.
5. Slide 9, about −0:10. Drop "Remember glioma…".

---

## 3. Story check

| Question | Verdict |
|---|---|
| (i) What problem? | **Clear.** Slide 2 shows it in one picture. The clinical "why" (the three types are treated differently) is a single sentence, which is enough for this jury. |
| (ii) What was added in semester 2, and why (the thinking process)? | **The best part of the talk.** The causal chain holds: audit → fair test → rebuild → external test → copies → detector → referral. **One weak link:** the external drop (0.72) motivates referral, but slide 16 then says referral does not keep its promise on external data (coverage 0.535 on the 374, EXP-020). The ML juror will join those two points. Frame referral as the in-distribution safety net. The tool for new data is the "fair test / new image" check, plus the stated limit. |
| (iii) Results | **Clear.** Every number has a definition, a CI and a source. The only clash is 0.756 vs 0.72 on slide 7. |
| (iv) Contributions | **Under-sold on novelty.** "Confirms Asare; Uddin & Ferdouse" appears only in a grey footnote on slide 7. The committee's complaint was "common idea", so the deck needs one spoken sentence that separates known from new (see change 3). |
| Too deep for this jury? | Slide 8 (PMC-OA, a foundation-model training corpus) and the three copy rounds on slide 7 are the deepest parts. Conformal prediction is named once and explained in plain words, which is fine. "α" appears only in footnotes and backups, which is good. |
| Missing? | **The software-engineering side, for an SE department.** The main talk has a single SE line: "150 tests, 71 % coverage" on slide 4. Nothing shows the architecture (only backup B5), the demo-app design, reproducibility practice (configs, seeds, 14 ADRs, git workflow, plans committed before runs), project management (work packages, schedule, risks), or **who did what**. The SE professor will ask all of this, and each student is examined on their own parts. |

---

## 4. Impressiveness

### Three strongest moments, and how to land them better
1. **Hook → payoff (slide 1 → slide 7).** This is the "we caught ourselves" story arc.
   - Slide 1: show "93 %" alone and pause 2 s, then click to bring in the red strike and "Most were copies of ours".
   - Slide 7: start with "Remember the 93 % from the start?" and build the bars one per click, pausing after the last. Say the final number once, slowly: "seventy-two."
2. **The self-audit (slide 3).** Few students show their own earlier result was invalid.
   - Show "60 of 110" first, then the 100 % bar, then the 80 % bar on a click. Say "We audited ourselves" and pause.
3. **Demo beat 1 + beat 3.** The product catches a disguised training image, and later refuses to guess on a case it would have got wrong.
   - Before clicking, say "Watch the second card". Let the red "!" sit for 2 s before speaking.
   - In beat 3, point at the orange "Refer to a radiologist" badge **before** the big word "Glioma", then reveal "the expert says meningioma".

Also: build the waffle on slide 9 so the 2 red squares come last. It is the simplest visual in the deck.

### Three weakest moments
1. **Slide 8.** An abstract funnel with a near-null result ("only 20 slices"), and the longest script after slide 7. Non-specialists drift. Shorten it and retitle it with the finding (change 4).
2. **Slide 6.** The title promises "context", but the chart shows model names. The insight is in backup B8. A one-picture fix exists (thumbnails).
3. **The ending (slides 15 → 16 → 17).** The last content the jury hears is a list of limits, and slide 15 does not claim novelty. End slide 16 with one sentence that calls back the hook, for example: "We started with a 93 % we could not trust; we end with numbers we can defend, and a system that says when it is not sure."

---

## 5. The 15 hardest likely questions

Who answers: **İ** = İbrahim (data, audit, copies, statistics); **M** = Mudar (models, referral, software, demo). The split follows `PLAN.md`. The responsibilities in `docs/thesis/src/contributions_draft.md` are still a DRAFT, so confirm them before the defence.

| # | Juror | Question | Short answer (sources) | Backup | Who |
|---|---|---|---|---|---|
| 1 | ML | "Why is your external result only 0.72?" | The 374 BDNeuro images that are not copies of Figshare are the only honest external test, and the delivered system scores 0.721 balanced accuracy on them. The crop model alone scores 0.756 and the full image 0.607 (EXP-022). The full-image path does not transfer, and the models saw only 233 patients from one source. The 0.931 was inflated by copies (EXP-009 → EXP-012 → EXP-022). We report the lower number on purpose. | B7 | İ (M adds the model part) |
| 2 | ML | "Isn't this a known dataset problem? Others found it already." | Yes, and slide 7 says so: Uddin & Ferdouse 2026 report 79.0 % of Figshare images matched in BDNeuro, and Asare 2026 also audited it (thesis-plan §10). Our additions: tracing the copies to 229 of 233 patients; measuring how much they inflate a real score (0.931 → 0.845 → 0.756); showing that hash-only screens like Asare's miss all 2,296 mirrored copies (EXP-015, thesis-plan); and a validated detector (recall 0.961, 0 of 552 false matches, EXP-016) built into the product. | B4, B7 | İ |
| 3 | SE | "What exactly did YOU implement, and what is a library or pretrained model?" | Frameworks and pretrained parts: PyTorch, Gradio, a pretrained U-Net encoder (slide 5) and DINOv2 image embeddings in the detector (demo-script §5). We wrote the `mediscan` library (data reader, patient-disjoint splits, leakage check, training, metrics with patient bootstrap, uncertainty, conformal fitting, corruption suite, copy detection), 40 scripts, 150 tests covering 71 % of 2,475 statements, the demo app, and the weights release (B5; thesis Ch. 4). | B5 | M |
| 4 | NS | "Is it clinically usable?" | No. It is a research prototype and the app says so on every screen. It assumes a tumour is present, works on single 2D T1-CE slices from one main dataset, reaches 0.72 on images not copied from our data, and its referral coverage falls to 0.535 there and 0.27 under the worst blur (EXP-020). Real use would need 3D volumes, tumour-free scans, several hospitals and a reader study with radiologists (thesis Ch. 8). | slide 16, B3 | M |
| 5 | ML | "Why not 3D, BraTS or nnU-Net?" | Our task is classifying three tumour types. No public dataset combines 2D T1-CE slices, binary masks, these 3 classes and patient IDs except Figshare (research-summary §decision), and everything runs on a 4 GB laptop GPU (B5). On nnU-Net: the training recipe alone gave +0.250 Dice on the same network (EXP-002), the same lesson nnU-Net teaches. It is listed as future work (thesis Ch. 8). Semester 2's question was "are the numbers valid?", not "can we raise Dice?". | B5 | M |
| 6 | ML | "How do you know the referral threshold is right?" | The per-class thresholds are fitted on a held-out calibration fold, never on test patients. α sets the trade-off: α 0.05 refers 5.5 % and gives 3.5 % wrong answers; α 0.10 refers 8.8 % and gives 2.2 % (EXP-020). We chose α 0.10 to minimise wrong answers. **Be honest:** that was a design choice made after EXP-020 (session 2026-12-11), not pre-registered, and ADR-0013 had recommended 0.05. Meningioma coverage is about 0.87, below the 0.90 target, and the pre-specified success rule was not met (EXP-020). | B9 | M |
| 7 | NS/ML | "What if the image has no tumour?" | The system assumes a tumour is present. It was trained only on tumour slices, so it will always name one of three types. The header pill and every result say this, and the app warns more strongly when it finds no tumour region (presentation-bank "Demo moments"). Tumour-free scans are the first item under "Next" (slide 16). | slide 11 (hidden), 16 | M |
| 8 | ML | "Papers report 98 % on this dataset; why only 0.949?" | Many headline numbers use image-level splits. Yagis 2021 measured 29–55 % inflation from slice-level splits, and Asare 2026 saw about 95 % → about 91 % after deduplication and patient separation (research-summary §1). Patient-wise reference points: Cheng 2015 91.28 %, Deepak 2019 98 %. Our 0.949 is *balanced* accuracy on a patient-disjoint 5-fold test with a patient-bootstrap CI [0.926, 0.966] (EXP-014). We aimed for a defensible number, not a leaderboard. | B2 | İ |
| 9 | ML | "Slide 4 says 0 shared, but B2 says 7 subjects with two IDs. Which is it?" | The folds share no patient ID. Our copy detector later found 7 subjects stored under two IDs in the dataset's own folds, which affects 191 test slices. Removing them changes classification by at most 0.005 and moves Dice from 0.786 to 0.795, and we report the non-leaky Dice (EXP-022). | B2 | İ |
| 10 | ML | "The crop model is better externally (0.756 vs 0.721). Why deliver the average?" | Choosing on the external set would turn it into a selection set. ADR-0011 fixed the average before the external result existed (ADR-0013). On our own data the average is slightly better (0.949 vs 0.941), and under synthetic damage its worst case is 0.594 vs 0.535 for the crop (EXP-014). We report both, and the external gap is a stated finding. | B3 | M |
| 11 | ML | "B9: why does the *stricter* α 0.05 refer *less*?" | At α 0.10 the per-class thresholds are higher, so on uncertain slices no class passes and the set is empty, which means "refer". EXP-020: "at α = 0.10 the referrals are mostly empty sets", because the classifier is about 95 % accurate. α 0.10 is less strict about coverage but more careful about answering. (The B9 title is wrong; see change 5.) | B9 | M |
| 12 | SE | "Could I reproduce your results?" | Every run saves its YAML config, seed and environment. Split files are tracked, each of the 21 experiments has a log with its plan committed before the run, and the weights are released (CLAUDE.md conventions; B2; B5). Everything ran on one 4 GB laptop GPU: 6.1 h segmentation training, 4.1 h classification, 3.24 h PMC-OA search (thesis Ch. 6, EXP-017). The 150 tests run with `pytest`; data and GPU tests skip without those resources. | B5, B2 | M |
| 13 | SE | "How did you manage the project and split the work?" | Git workflow with `feature/`, `research/`, `exp/` branches and Conventional Commits (ADR-0003); 14 architecture/decision records; phase gates with written approval; dated session and experiment logs. Split (draft, **confirm**): Mudar did models, referral, the software package and the demo; İbrahim did data, the patient splits, the duplicate audits, the statistics and the project documents (contributions_draft.md). | B5 | İ |
| 14 | ML | "0 false alarms out of how many? Was the 96 % tuned on the test?" | 0 of 552 different-patient pairs; recall 0.961 [0.953, 0.967]. The pass/fail rules were set before testing. The first test failed with 8.9 % false matches (49 of 552), mostly because the "clean" set hid real copies (359 of 733). One planned repair was allowed, tuned only on the development half. Plain pHash finds 0.614 (EXP-016). | B4 | İ |
| 15 | NS | "Why should a hospital care about duplicates?" | If test images were seen in training, the reported score measures memory, not skill. A buyer would expect 93 % and get about 72 % on new-looking data (EXP-009, EXP-022). Our product checks every input for this ("not a fair test") and refers when unsure: 8.8 % referred, 2.2 % wrong on the fair test (EXP-020). | slides 7, 9 | İ |

Also prepare: "Did you pick demo examples that work?" The answer is in demo-script §5: all are held-out slices, and two failures were kept on purpose (row 8 referred, row 185 Dice 0.00).

---

## 6. Top 7 changes before the jury, ordered by impact

1. **One honest external number, honest wording (slides 1, 7, 16).**
   - Slide 7's big teal bar says 0.756, while the speaker and slide 16 say 0.72. Show the delivered system's 0.721, or label 0.756 "crop model only".
   - Replace "'new' hospital" (slide 1) and "New hospital: 0.72" (slide 16) with "a 'new' public dataset" and "images not copied from our data". 338 of the 374 copy other Kaggle sets (EXP-022).
   - The demo-script answer also says "truly new"; change it too.
2. **Put the software engineering into the main talk (≈ 45 s).**
   - This is an SE department, and today only "150 tests" appears.
   - Promote B5's component diagram to a main slide after slide 9, or merge it into slide 4. Add: 14 ADRs, git workflow, configs + seeds per run, plans committed before runs, **who did what**.
   - Pay for the time with the slide 8 cut (change 4).
3. **Say what is new versus known (slide 15 + one sentence on slide 7).**
   - Card 2: "Confirms Asare / Uddin & Ferdouse 2026. New: copies traced to 229 of 233 patients, measured inflation, detector that also catches mirrored copies (hash screens miss all 2,296), built into the product."
   - This is the direct answer to the committee's semester-1 objection.
4. **Slide 8: retitle with the finding and shorten the script to about 120 words (saves about 40 s).**
   - Title: "Our copy detector: 96 % found, 0 false alarms; in 1.85 M paper figures, only 20 of our slices".
   - Explain "44 figures = 20 slices".
5. **Fix the four contradictions the ML professor will spot.**
   - Slide 4: "0 shared" → "0 shared patient IDs", with the B2 footnote.
   - B9 title: "A stricter setting refers more…" is wrong, because α 0.05 refers *less*. Write "α 0.10 refers more and gives fewer wrong answers". The demo session log already records this label as an error.
   - B3: the text says "noise, blur, contrast, brightness" but the legend says noise / blur / gamma / bias field. Also, 13 is *conditions* (4 × 3 + clean), not "kinds".
   - B1: MedSAM chart uses Dice 0.785 while the main talk uses 0.795. Add "all slices" to the label.
6. **Close the referral logic gap (slides 9 and 16).**
   - Slide 9: say "on average over our test slices", not "promise". Then add: "On new data, the fair-test check says 'new image' and the referral is not guaranteed; that is a stated limit."
   - Rehearse the honest α answer (Q6): post-hoc design choice; meningioma coverage about 0.87.
7. **Reveals and a closing line.**
   - Slide 1: strike-through on a click.
   - Slide 7: bars build, with a "remember 93 %?" callback.
   - Slide 9: red squares last.
   - Slide 6: crop thumbnails.
   - End slide 16 with the one-sentence take-home, not with the limits list.
   - Slide 17: add the release link or a QR code.

**Timing total:** 16:54 at 130 wpm (12:54 of spoken slides + 4:00 demo), against 18:00 planned. The realistic estimate, with slide changes, hand-overs and nerves, is about 18:40. Cutting slide 8, slide 7, demo beat 4, slide 3 and slide 9 as listed in §2 recovers about 2:00.
