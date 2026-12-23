# Live demo script (slide 10 of deck v2, 4:00, Speaker B = Mudar)

Revision 2 (2026-12-17): wording synced with deck revision 2 (fact-check.md fixes: "expert" outline, leak-free slices, no "our own data" / "truly new", 96 % on self-edited copies). Slide numbers follow the revised deck (engineering slide added as slide 7, so the demo is slide 11).

Rehearsed and measured on 2026-12-16 on the project laptop (RTX 3050 Laptop 4 GB, Ryzen 5 6800H), code of branch `docs/presentation` (commit b115d4f), fold-3 models, default rule M1 at α 0.10. Every on-screen text below was read from the running app (headless Chrome, DevTools protocol); timings are from the same runs. Backup screenshots: `presentation/media/` (git-ignored).

Labels: **[V]** observed in the app on 2026-12-16 · **[F]** from a project file (path given) · **[I]** inferred, not tested.

---

## 1. Pre-flight checklist

### The day before
- [ ] Run the full demo once with this script, on the same laptop and with the same command as on the day.
- [ ] Copy the mirrored training slice to the desktop: `presentation/media/training_slice_row60_mirrored.png` → `Desktop/demo/1_mirrored_copy.png`. (It is Figshare row 60, patient 105937, fold 0, meningioma, flipped left-right [V]; fold 0 is a training fold for the fold-3 models [F `src/mediscan/dedup/lookup.py`, `role_of`].)
- [ ] Copy `presentation/media/backup_sequence/` and `demo_backup_slideshow.gif` to the desktop and to a USB stick.
- [ ] Check that the files the training-data check needs are present: `outputs/exp016/`, `outputs/exp017/`, `outputs/models/`, `data/processed/figshare_256/` [F `configs/demo.yaml`]. Without them the app still runs but shows "Training-data check not available" and beat 1 fails [F `app/demo_app.py`, `check_card`].

### 10 minutes before the session (≥ 5 min before the demo slot)
- [ ] Laptop plugged in; Windows power mode "Best performance"; sleep and screen saver off; notifications off (Focus / Do not disturb).
- [ ] Close other GPU/heavy apps (games, browsers with many tabs, Docker).
- [ ] Start the app in PowerShell from the repository root (**recommended command, see §5 for the choice**):
  ```powershell
  $env:HF_HUB_OFFLINE = "1"
  .venv/Scripts/python app/demo_app.py --device cpu
  ```
  Wait for `* Running on local URL:  http://127.0.0.1:7860`. Measured cold start: **≈ 26–32 s** to the first page [V].
  The console must say `training-data check on; expert comparison on` [V]. If it says `off`, beat 1 and beat 4 will not work: switch to backup now.
- [ ] Open **one** browser tab: `http://127.0.0.1:7860/?__theme=dark` (dark matches the deck; `?__theme=light` if the projector washes out dark colours). Put it in full screen (F11).
- [ ] **Warm-up click (important on GPU):** click "Pituitary" → Analyse once. The first analysis after start took **3.7 s** on GPU, later ones 0.6–1.8 s [V]. Then reload the page (F5) so it starts clean.
- [ ] Browser zoom: at 100 % and a 1600 × 1000 window the three result cards fill the first screen and the images need a scroll [V, screenshots]. Try 80–90 % on the projector so the verdict + training-data cards are visible together [I: not tested on the projector].
- [ ] Keep open, minimised: the File Explorer window on `Desktop/demo/` (for drag-and-drop) and the backup folder.
- [ ] Wi-Fi: **not needed** [V]: with `HF_HUB_OFFLINE=1` the app started and ran all four beats with no network access to the model hub. Without that variable the app contacts the Hugging Face Hub at start (console warning "unauthenticated requests to the HF Hub" [V]); what it does with no network and no variable is untested [I], so always set it. Without internet the page font falls back from "Inter" to a system font [I]; layout is the same.

---

## 2. Timing table (4:00 = 240 s)

App state at the start: page loaded, nothing analysed (start screen = `backup_sequence/01_start_screen.png`).

| # | Time | What Speaker B clicks | What appears (observed [V]) | What Speaker B says | s |
|---|---|---|---|---|---|
| 0 | 0:00–0:15 | Nothing. Point at the three pills in the header. | Header "Mediscan AI"; pills "Research prototype · not a medical device", "Assumes a tumour is present · cannot say "no tumour"". | "This is our system running live on this laptop, no internet. One MRI slice in: outline, tumour type, a check against the training data, and a referral when it is not sure." | 15 |
| 1a | 0:15–0:30 | Drag `Desktop/demo/1_mirrored_copy.png` onto the "MRI slice" box (or click the upload icon and pick it). | The slice appears in the box. Uploading turns "Normalise intensities" on automatically (correct for this file). | "Remember the public dataset whose tumour images were 84 % copies of the dataset we trained on. This image looks new: it is a training slice, flipped left to right." | 15 |
| 1b | 0:30–1:05 | Click **Analyse**. Point at the second card. | ≈ 1–2 s. Card 1: "Meningioma · Confident answer · calibrated confidence 98 %". Card 2 (red "!"): **"Seen in training: not a fair test** — This image is (a copy of) Figshare slice 60 (patient 105937, fold 0), which the fold-3 models were trained on. Matched by whole-image correlation 1.000. Expect an unfairly good answer." Card 3: "Expert: meningioma · the system's answer is correct … Dice 0.98 … turned to match the upload … not a fair test". | "The answer is right and 98 % sure, and that is exactly the trap. Before trusting any score, the system checks whether it has seen the image, even flipped, and warns: not a fair test. This is the copy detector from our dataset discovery, built into the product." | 35 |
| 2 | 1:05–1:45 | Under "Examples (held-out test slices)" click **Pituitary**, then **Analyse**. | ≈ 1–2 s. "Pituitary · Confident answer · calibrated confidence 100 %"; plausible types: Pituitary. Card 2 (green ✓): **"Held-out test slice: a fair test** — Figshare slice 954 (patient 108931) is in fold 3, which these models never saw." Card 3: "Expert: pituitary · the system's answer is correct", Dice 0.90. | "Now a slice from a patient the models never saw: the check says fair test. Here it is confident and correct, and the outline overlaps the expert's by 0.90." | 40 |
| 3 | 1:45–2:45 | Click **Meningioma (hard case)**, then **Analyse**. Point at the orange badge, then at card 3. | ≈ 1–2 s. Big text "Glioma", under it "most likely type, but not certain enough (59 %)", orange badge **"Refer to a radiologist"**. Bars: Glioma 59 %, Pituitary 32 %, Meningioma 9 %. "Plausible types: None". Reason: "No class is plausible enough (per-class calibration, α = 0.1): an atypical case, refer to a radiologist." Card 2: fair test (slice 8, patient 101016, fold 3). Card 3 (orange ?): **"Expert: meningioma · the system referred this slice** — No type was plausible enough, so it did not guess. … Dice 0.76." | "A hard case. Its best guess is glioma at 59 %, and the expert says meningioma: the guess would have been wrong. But no type passes the calibrated threshold, so instead of answering it says: refer to a radiologist. Across all test slices this rule refers 8.8 % of cases and leaves only 2.2 % wrong answers." | 60 |
| 4 | 2:45–3:40 | Scroll down to the **Images** tab. Click the fullscreen icon on **"Model vs expert"**; Esc to close. Then scroll up and point at the note under the verdict and the header pill. | 2 × 2 images: "Model outline" (blue), "Model vs expert" (yellow expert + blue model), "Uncertainty" (orange where the 3 U-Nets disagree), "Classifier crop". On the hard case the blue outline covers most of the yellow one; Dice 0.76 in card 3. Note under every verdict: "This system assumes the slice shows a tumour; it cannot tell that there is none." | "Blue is our outline, yellow the expert's. Even when it refers, the outline is a useful head start: overlap 0.76 here, 0.795 on average over all leak-free test slices. And one honest limit is written on every result: the system assumes a tumour is present; it cannot say a brain is healthy." | 55 |
| 5 | 3:40–4:00 | Back to the slides (Alt+Tab). | — | "So: it checks whether the test is fair, answers when it is sure, refers when it is not, and shows its work next to the expert. Back to the slides." | 20 |

Spare tabs if time remains or a juror asks: "How it decided" (hard case: crop classifier glioma 0.400 / pituitary 0.542; full-image classifier glioma 0.779; average 0.589; mask-quality score u = 0.090, threshold 0.254, mask trusted; predicted area 670 px [V]) and "About the model" (results table with sources).

### Key sentence per beat (link to the slides)
| Beat | Key sentence | Slide it echoes | Source of the number |
|---|---|---|---|
| 1 Fair-test check | "Before trusting any score, it checks whether it has seen the image, even flipped." | Slide 7 (84 % copies) and slide 15 (copy detector, recall 96 %) | 84 %: EXP-009, EXP-012, EXP-016, EXP-022 (deck and `storyboard.md` slide 8); 96 %: EXP-016 (deck slide 9) and the app's About tab |
| 2 Confident correct | "A patient the models never saw: fair test, confident and correct." | Slide 3 (patient-wise split) and slide 5 (0.949) | 0.90 Dice on this slice [V]; 0.949 [0.926, 0.966]: EXP-014 (About tab; deck slide 6) |
| 3 Referral | "Instead of a wrong answer, it says: refer to a radiologist." | Slide 9 (referred 8.8 %, wrong 2.2 %) | EXP-020 `results.json` (deck slide 9), `presentation-bank.md` line 48, About tab |
| 4 Expert comparison | "Blue is ours, yellow the expert's; it assumes a tumour is present." | Slide 6 (Dice 0.795) and slide 16 (limits) | 0.76 on this slice [V]; 0.795: EXP-022 `results_c2.json` (About tab; deck slide 5) |

Do **not** say the 98 % / 100 % confidences prove accuracy: beat 1 is the point that a confident answer on a training image proves nothing.

---

## 3. Measured latencies (2026-12-16) [V]

| Measure | GPU (CUDA, default) | CPU (`--device cpu`) |
|---|---|---|
| Cold start: command → page served | 26.3 s (first run, online); 31.8 s (with `HF_HUB_OFFLINE=1`) | 31.6 s (with `HF_HUB_OFFLINE=1`) |
| Page load in the browser | 0.4–0.9 s | 0.6 s |
| First Analyse after start (mirrored upload) | 3.7 s | 2.1 s |
| Later Analyse clicks (example slices, repeats) | 0.6–1.8 s | 1.3–1.4 s |

Method: Analyse click until the page stopped changing (DOM mutations quiet for 0.8 s); includes model, copy check, expert lookup and rendering. Cold start measured with a 0.5 s poll, so ± 0.5 s. Raw values: `presentation/media/light/gpu_observed.json`, `presentation/media/dark/dark_gpu_observed.json`, `presentation/media/cpu_observed.json`, console output in `presentation/media/app_startup_logs.txt`.

All on-screen results (classes, percentages, Dice, slice/patient IDs, referral) were **identical on GPU and CPU** [V].

---

## 4. Failure plan

| Situation | What to do (Speaker B) | Time cost |
|---|---|---|
| App not started / console shows an error | Do not debug in front of the jury. Say: "We recorded the same run this morning", open `backup_sequence/` in the Photos app (full screen, arrow keys) or play `demo_backup_slideshow.gif`. Same words as in the table. | 0 s |
| Console says `training-data check off` | Beat 1 cannot run. Use screenshots 02–04 for beat 1, then continue live from beat 2 (beats 2–4 still work: the examples carry their expert masks [F `configs/demo.yaml`, `expert`]). | 0 s |
| Analyse spins > 10 s or the page freezes | Click once more; if nothing after 5 s, switch to the backup sequence at the same beat. Do not restart the app on stage (cold start ≈ 30 s). | ≤ 15 s |
| CUDA error / app dies mid-demo (known risk: AMD iGPU driver resets have killed CUDA runs on this laptop, see project memory "GPU reliability") | Switch to the backup sequence. Prevention: run the demo on CPU (next section). | 0 s |
| Upload/drag does not work | Skip to the examples (beat 2) and show beat 1 from `backup_sequence/03_…` and `04_…`. | 0 s |
| Projector resolution makes the page cramped | Zoom out (Ctrl + −) to 80 %; the fullscreen icon on each image enlarges it. | 5 s |

### GPU or CPU on the day? (for Kareem to decide)
- **Option A — CPU (`--device cpu`), recommended.** Measured 1.3–2.1 s per analysis and the same results as GPU [V]. CUDA is not used at all, so an AMD iGPU driver reset cannot kill the demo. Cost: about 0.5–1 s more per click.
- **Option B — GPU (default).** 0.6–1.8 s per click after a 3.7 s first click [V]; needs the warm-up click; carries the CUDA risk above.
- Recommendation: A. The demo is four clicks; one extra second each is invisible, a crashed process is not.

### Backup material (all in `presentation/media/`, git-ignored)
- `backup_sequence/` — ordered dark-mode screenshots that replace the live demo, one per beat:
  `01_start_screen`, `02_beat1_mirrored_copy_uploaded`, `03_beat1_result_seen_in_training`, `04_beat1_closeup_check_card`, `05_beat2_pituitary_confident_fair_test`, `06_beat3_hard_case_referred`, `07_beat4_expert_comparison`, `08_beat4_closeup_yellow_vs_blue`, `09_spare_how_it_decided_tab`, `10_spare_about_the_model_tab`.
- `demo_backup_slideshow.gif` — frames 01–08 as an auto-playing slideshow (3–8 s per frame, 45 s loop). This is a screenshot slideshow, not a screen recording: no recording tool (ffmpeg, OBS) was available; record a real one with Win + Alt + R (Xbox Game Bar) during the rehearsal if wanted.
- `dark/` and `light/` — the full capture sets in both themes (full-page PNGs at 1600 px width, plus card and image close-ups).
- `training_slice_row60_mirrored.png` — the file used in beat 1.
- These images are also hidden backup slides 12–15 of the deck, right after the LIVE DEMO slide (slide 11).

---

## 5. Likely jury questions about the demo

1. **"Did you pick examples that work?"**
   The five examples are all held-out fold-3 test slices, and two of them are failures we kept on purpose: the hard case (row 8) is referred, and "Meningioma (doubtful mask)" (row 185) has an outline in the wrong place (Dice 0.00) and is also referred at the default setting. Choosing only good cases would be cherry-picking. [F `project-log/presentation-bank.md` "Demo moments"; `sessions/2026-12-11-demo-v2.md`]

2. **"How does it know the image was used in training? Couldn't a small change fool it?"**
   It runs the frozen copy detector from our dataset study: image embeddings (DINOv2) compared with all 3,064 Figshare slices in 8 flip/rotation orientations, then a second verification step on the images themselves (EXP-017 stage 2). On copies we edited ourselves (test half) it found 96 %; in our tests a mirrored, rotated, 80 %-cropped and resized + JPEG copy of a training slice were all found. It only checks against Figshare, the data these models trained on. [F EXP-016 via the About tab; checks in `sessions/2026-12-11-demo-v2.md`]

3. **"What happens with a healthy brain, or an image from another hospital?"**
   Healthy brain: the system assumes a tumour is present and always answers one of three types; it says so on every result and in the header, and warns more strongly when it finds no tumour region. A "no tumour" detector was out of scope. Other hospital: the check card says "New image for these models", and accuracy is lower there (0.721 for the delivered system on the 374 BDNeuro images that are not copies of Figshare), and the referral rule's coverage does not hold on such images (0.535 there, EXP-020). [F `app/demo_app.py` texts; 0.721: EXP-022 via the About tab]

Spare: **"Why refer at 59 % and not just answer?"** — The thresholds are calibrated per class on held-out calibration data (conformal prediction, α 0.10); here no class passes its threshold. At α 0.05 the same slice would be a confident wrong answer, which is why the demo uses α 0.10. [F `presentation-bank.md` line 48; EXP-020]
