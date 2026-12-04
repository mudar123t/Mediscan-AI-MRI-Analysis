# Novelty re-check and reference checks (2026-12-04)

Kareem chose items 3 (reference checks) and 4 (novelty re-search) before thesis writing. Method: 7 web searches (6 "extended", 1 "standard"), then pages opened by a web-fetch agent. Only the pages listed as **opened** count as verified. Scopus is not available from here. Google Scholar was not queried directly, only through general web search.

## 1. Novelty: segmentation-quality-aware routing (R1)
Queries covered:
- routing or gating of the classifier input on segmentation quality or uncertainty;
- crop vs full image with fallback;
- conformal referral;
- cascades, with "brain tumor MRI" and in general.

### Closest prior work found
| # | Paper | Opened | What it does | Overlap with ours |
|---|---|---|---|---|
| N1 | Nguyen, Huynh, Dang 2026, "Uncertainty-Aware Brain-Tumor Type Classification From MRI: Segmentation-Guided ROI, Conformal Prediction, and Selective Abstention Under Distribution Shift", *IEEE Access* 14:145170–145178, doi:10.1109/ACCESS.2026.3729887 | abstract via scholarbro.com/p/396193 [V]; IEEE page returned an empty body (full text **not read**) | **Figshare**, leak-free patient-level CV; U-Net localises → **always classifies the crop**; calibrated confidence; conformal set; deferral rule; distribution shift. "ROI localization improved patient-level balanced accuracy from 93.8% to 96.1%" (comparison arm not named). States the exchangeable unit for a valid guarantee is the patient, not the slice. | **High** for our pipeline parts (seg-guided crop, calibration, conformal referral, shift, same dataset, patient CV). **Not found in the abstract:** choosing crop vs full image from segmentation quality, i.e. the routing. |
| N2 | Janouskova, Gavrus, Matas 2024/25, arXiv:2411.15933 (v1 "Segment to Recognize Robustly", v2 "Bringing the Context Back into Object Recognition, Robustly") | abs + v1 HTML [V] | Natural images (FungiTastic, Hard ImageNet, Spawrious, Stanford Dogs). Foreground/background branches. v1: **fallback to full-image recognition when segmentation fails** (empty detection, or SAM-style confidence below a threshold). | **Conceptual prior art for routing with fallback**, but non-medical, uses the segmenter's own confidence (not an ensemble disagreement score), and has no conformal referral and no shift/external evaluation of the routing. |
| N3 | Gupta, Sandhu 2026, *Int. J. Special Education* 41(4s):250–264 (BRISC) | abstract [V] | Full-context + ROI views **always fused** (ResNet-18 features + metadata → MLP), 94.05 % | Low (fusion, no routing, no quality signal). |
| N4 | Tasnima et al. 2026, arXiv:2609.04791 | abstract [V] | Global + Grad-CAM local branch, learned adaptive fusion (skin/leaf data) | Low (fusion, no segmentation-quality routing). |
| — | QGDL-Net arXiv:2611.09998; DARE-FUSE (npj Digit. Med. 2026); arXiv:2607.22727 (uncertainty under degradation); Alshamlan 2026 *Bioengineering* (selective prediction) | search snippets only [UNVERIFIED] | Quality gating inside a segmenter; joint seg+cls with uncertainty map; seg uncertainty flags failures (AUROC 0.843); confidence/entropy abstention | Not routing of the classifier input (per snippets). Not cited unless opened. |

### Verdict [I]
- **Still not found** (in this search): using a **segmentation-quality estimate (U-Net ensemble disagreement) to choose the classifier's input (context crop vs full image) for brain-tumour MRI**, evaluated with conformal referral, synthetic shift and an external set.
- **The novelty claim must be narrowed and positioned against N1 and N2:**
  - N1 already publishes the seg-guided crop + calibration + conformal deferral + shift pipeline on the **same dataset** with patient-level CV. Our contribution is the **routing step**, plus the findings: routing does not help in distribution but is the most robust under shift; the oracle head-room; the BDNeuro duplicates; the negative R2/R4 signals. Conformal referral by itself is **not** novel.
  - N2 shows the general idea "fall back to the full image when segmentation fails" in natural images. Our claim is therefore the medical instance, the ensemble-disagreement signal fitted per fold to maximise "crop wrong, full right", and the rigorous evaluation. It is not the routing idea in general.
- **Action for the thesis:** cite N1 and N2 in related work and discuss both explicitly.
  - Read N1's full text before submission: which arm is 93.8 %, and whether any input switching happens.
  - Consider the patient-level conformal point from N1. Our EXP-007 conformal calibration is slice-level [I, check EXP-006/007 log].
- For publication with the supervisor: re-run on Scopus / Google Scholar from a university login.

## 2. Reference checks
| Item | Result | Source opened |
|---|---|---|
| Cheng 2015 correction (PLOS ONE 10(12): e0144479, 2 Dec 2015) | **Funding section only**; no change to figures, numbers or methods → cite e0140381 as is (optionally mention the correction) | journals.plos.org/plosone/article?id=10.1371/journal.pone.0144479 [V] |
| Badža & Barjaktarović 2020, *Appl. Sci.* 10(6):1999 | **Verified from the full PDF** (Kareem supplied it, 2026-12-04), Table 2, 10-fold CV (60/20/20 train/val/test), small custom CNN, whole images. **Subject-wise:** original data acc **84.45 %**, avg recall 82.72 %, F1 81.86 %; augmented acc **88.48 %**, avg recall **87.82 %**, F1 86.97 %. Record-wise: original 95.40 %; augmented **96.56 %**. Text: errors 15.7 % / 11.5 % (Figs 6–7 show 84.3 % / 88.5 %, a slight mismatch with Table 2's 84.45 %). Meningioma has the lowest sensitivity in all four settings. Their conclusion (2020): no earlier paper reported subject-wise k-fold on this database. **Use for the thesis:** the record-wise vs subject-wise gap (~8 points) is published evidence of leakage inflation, like our EXP-000 (~11 points). Their 'average recall' equals macro recall, i.e. balanced accuracy, so it compares with our 0.941 [0.916, 0.961], with caveats: 10-fold vs 5-fold, different splits, no CI. | `applsci-10-01999.pdf` (full text) [V]; abstract via api.semanticscholar.org [V] |
| Abdusalomov et al. 2023, *Cancers* 15(16):4172, doi:10.3390/cancers15164172 (replaces semester-1 ref [12]) | Confirmed: YOLOv7 + CBAM/SPPF+/BiFPN **detection**; Kaggle set 10,288 images (4 classes incl. no tumour), 80/20 split; 99.5 % accuracy. Note: a different dataset and task from ours, so not a like-for-like comparison. | pmc.ncbi.nlm.nih.gov/articles/PMC10453020 [V] |

Badža: resolved with the PDF Kareem supplied (2026-12-04).

## 3. Nguyen et al. 2026: full text read (2026-12-04, PDF supplied by Kareem; CC BY) [V]
- **Authors:** Ngan V. T. Nguyen, Tuan Van Huynh, Liet Van Dang (HCMUS / Dong Nai University). Published 2 Sep 2026. The bib entry is corrected (first author was wrongly "N. L.").
- **Setup (§III):**
  - **Data and splits:** Figshare 3,064 slices / 233 patients; 5-fold patient-level CV with a **separate patient-disjoint calibration set per fold** (e.g. fold 0: 159 / 29 / 45 patients); images 224².
  - **Metric:** results are reported as **patient-level balanced accuracy (majority vote)**, not per slice.
  - **Models:** BasicUNet localiser, Dice 0.76 (median 0.86); classifier ConvNeXt-Tiny (also ResNet-50, EfficientNet-B0).
- **Input (§III-B):** the LCC bounding box + 16 px margin is cropped. "When the segmenter returns an empty mask, the whole image is used as a fallback." **No quality-based switching between crop and full image** → our routing claim stands.
- **The 93.8 % arm** = whole-image ConvNeXt-Tiny (Table 1): 93.75 → 96.12 (predicted mask) → 96.95 (oracle), patient-level.
- **Directly relevant findings:**
  1. §IV-C: confidence + localisation-quality features (mask area, #components, emptiness) did **not** improve selective risk (AUGRC 0.023 vs 0.018; |r| < 0.13 with error). Consistent with our EXP-005 (segmentation uncertainty does not predict classifier errors). Our router uses the quality signal for *input choice*, not referral.
  2. The predicted-mask ROI **raises AUGRC** (0.0175 vs whole image 0.0113): mislocalised crops give confident errors. This is exactly the failure mode our router targets.
  3. Fig. 5: ROI is more reliable than the whole image up to moderate shift and **worse at extreme severity**. That matches our crop collapse under heavy blur (EXP-008) and is the regime where our router helps.
  4. §IV-E: slice-level conformal calibration meets the per-patient target in 27 % of 1,000 resamples (mean coverage 0.81); patient-level calibration in 84 % (0.95). **Our conformal calibration is slice-level → state as a limitation; patient-level calibration is future work.**
  5. BRISC tumour classes overlap Figshare by 84–99 %; "the public datasets for this task belong to a single source family". This independently supports our BDNeuro contamination finding (EXP-009/012); they had **no genuine external test**, whereas we have 733 truly new images.
- **Positioning for the thesis:**
  - They: always-crop + reliability layer, patient-level metrics, a separate calibration set.
  - We: **choose the input by mask quality**, worst-case robustness over 13 shifts, a truly external test after a dihedral duplicate audit, and pre-specified negative signal studies.
  - Our metrics are per slice, so the numbers are **not directly comparable** with their patient-level majority vote.
