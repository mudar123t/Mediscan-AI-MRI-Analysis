# Proposal A (upstream leakage into foundation-model corpora): cheap checks, 2026-12-05

Requested by Kareem ("do the cheap checks") before choosing between A and B. No project code was changed. The probe script lives in the session scratchpad and uses random ViT weights (it measures speed only).

## 1. The paper the brainstorm agent could not open (PMID 42977830)
- Uddin AMN, Ferdouse KM. "Data Leakage and Unverified Provenance in Public Brain Tumor MRI Datasets: A Systematic Audit." J Imaging Inform Med, published online 2026-11-03. DOI 10.1007/s10278-026-02489-8. Peer-reviewed. Both authors are at IUBAT, Dhaka, the same university as the Farhan et al. repository. [V: Europe PMC metadata and abstract; full text behind the Springer paywall, not read]
- Abstract, verbatim excerpts:
  - "We audited seven brain tumor MRI datasets (34,525 images)".
  - Within-dataset leakage: "perceptual hashing and rotation-aware structural similarity".
  - Across datasets: "ResNet-50 embedding similarity" plus a blinded two-rater review.
  - "For 14 of 16 dataset pairs, 15.6-99.1% of the smaller dataset's images were automatically matched to the other".
  - On the one dataset with patient IDs, image-level splitting gave "97.10 ± 0.69% vs. 91.82 ± 2.77%".
- Not in the abstract: foundation-model pretraining corpora, mirrored copies, tracing to Figshare patients. Unknown whether "rotation-aware" includes flips [U].
- Consequences:
  - (i) Proposal A's angle (benchmark images inside FM pretraining data) is still not covered by any work we have found [I].
  - (ii) The data-integrity field is even more crowded. The thesis should cite this paper next to Asare. Before the thesis says that published screens are flip-blind, someone must read the full text (university library or a request to the authors).

## 2. Is PMC-OA available? Will it fit?
- Hugging Face `axiong/pmc_oa`: public, not gated. `images.zip` is 22.75 GB, with 1,848,719 JPEG files (mean 12 KB, median 224 × 198 px). The figures are already split into sub-figures, so panel splitting is mostly unnecessary [V probe; I for the interpretation].
- Free disk on C: is 21 GB, so the zip does not fit on disk. It can, however, be read remotely through HTTP range requests (the central directory was read in 57 s) [V].
- Bulk download speed: 100 MB in 10.1 s, i.e. 10.4 MB/s, so the whole zip streams in about 36 min [V measured once; the connection may vary].

## 3. Speed probe (RTX 3050 Laptop, 300 real PMC-OA images)
- JPEG decode: 1,451 img/s on 1 core. Not a bottleneck [V].
- ViT-B/16 embedding, fp16, batch 64: 251 img/s, peak VRAM 0.46 GB [V].
- One full embedding pass over PMC-OA: 1.85 M / 251 ≈ 2.0 h. With DINOv2 ViT-B/14 (256 tokens instead of 196), roughly 2.5–3 h [I].
- The query side is small: Figshare + BDNeuro + BRISC × 8 dihedral transforms is about 100k images, i.e. minutes [I].
- **First decisive PMC-OA scan: about 3 h of machine time, streamed with no full download.** This is one run of a few hours, not several nights [I, based on the measured rates].

## 4. Full text of Uddin & Ferdouse 2026 (PDF supplied by Kareem: `docs/s10278-026-02489-8.pdf`, 17 pages; read 2026-12-05)
- Received 22 Sep 2026, accepted 26 Oct 2026. Seven datasets: Figshare (anchor), Nickparvar, BRISC, Sartaj, Br35H, Rahman, BDNeuro-MRI (5,941 images) [V].
- **Flips are handled.**
  - Internal leakage: SSIM over "eight geometric orientations ... (rotations of 0°, 90°, 180°, and 270°, each with and without a horizontal flip)".
  - Across datasets: ResNet-50 embeddings "in eight orientations", maximum cosine similarity, threshold s ≥ 0.95.
  - Fig. 3 shows matches that "required geometric realignment (rotation or reflection)" [V].
- **Figshare inside BDNeuro is already reported:** "79.0% [of Figshare images] matched BDNeuro-MRI". BDNeuro overlaps 71.5 % with Nickparvar and 60.1 % with BRISC. Internal BDNeuro train/test leakage is about 0 % [V].
- Also reported: Figshare → Nickparvar 99.1 %, Figshare → BRISC 93.8 %, Figshare → Sartaj 75.2 %. Patient-level vs image-level split on Figshare: 91.82 ± 2.77 % vs 97.10 ± 0.69 % (ResNet-50, 5 folds) [V].
- **Not in the paper:**
  - per-patient tracing of the BDNeuro copies (our 229 of 233 patients);
  - the effect on a classifier's external score (our 0.931 → 0.845);
  - a measured miss rate of hash-only screens (our EXP-015);
  - any foundation-model or pretraining-corpus analysis. "Pretrained" appears only for the ImageNet backbones, and the limitations and future work do not mention FMs [V].
- **Consequences:**
  - (a) Thesis v0.5 overstates our novelty. It presents the mirrored copies as ours and implies that published screens are flip-blind. Uddin used flip-aware matching and found Figshare in BDNeuro before us, so it must be cited and the wording corrected (pending Kareem).
  - (b) EXP-015 remains valid only as a statement about hash-only screens such as Asare's.
  - (c) The Ch. 8 publication candidate ("mirrored copies") is no longer novel.
  - (d) Proposal A is untouched by this paper.
