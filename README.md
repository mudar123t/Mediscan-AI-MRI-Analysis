# Mediscan AI: Automated Brain Tumor Analysis
## A Two-Stage Deep Learning Pipeline for MRI Segmentation and Classification

## 📌 Project Overview
Mediscan AI is an intelligent medical imaging system developed to assist in the early diagnosis of brain tumors. This project implements a sophisticated two-stage pipeline: a U-Net architecture for pixel-level segmentation to localize the tumor, followed by a CNN to classify the detected tumor into specific categories.
In semester 2, the classifier uses two views of every slice: a context crop around the predicted tumor and the full image. Their calibrated predictions are averaged, and uncertain cases are flagged for referral. Masking the tumor out completely, the semester-1 approach, removed useful context and lowered accuracy (−0.079 vs the full image; see Results).

## 🚀 Key Features
**Standardized Preprocessing:** Full pipeline including grayscale conversion, intensity normalization (0 to 1), resizing to 256 × 256, and noise reduction via Gaussian filtering.
**Pixel-Level Segmentation:** Utilizes a U-Net architecture with symmetric encoder-decoder structures and skip connections to preserve fine spatial details.
**Automated ROI Extraction:** Isolates tumor regions from original MRI slices using predicted segmentation masks to enhance classification accuracy.
**Multi-Class Classification:** Categorizes tumors into three primary types: Glioma, Meningioma, and Pituitary Tumor.
**Comprehensive Evaluation:** Independent performance monitoring for segmentation (using Dice Coefficient and IoU) and classification (using Accuracy and Confusion Matrices).

## 🧠 Model Architecture & Methodology
![Mediscan AI Workflow](images/workflow_diagram.png)
The project validates an end-to-end framework through a modular strategy:
**Segmentation (U-Net):** Extracts high-level semantic information while maintaining boundary precision.
**ROI Generation:** Compares classification performance using full images vs. ground-truth ROIs vs. predicted ROIs to analyze how segmentation quality affects diagnostic results.
**Classification (CNN):** A high-performance classifier trained on localized tumor features.

## 📂 Dataset
The project uses the **Figshare brain tumor dataset** by Jun Cheng: 3,064 T1-weighted contrast-enhanced slices from 233 patients (meningioma 708, glioma 1,426, pituitary 930), with tumor masks and patient IDs.
- **Source:** https://doi.org/10.6084/m9.figshare.1512427 (licence CC BY 4.0).
- **Please cite:** J. Cheng et al., "Enhanced Performance of Brain Tumor Classification via Tumor Region Augmentation and Partition," *PLoS ONE* 10(10): e0140381, 2015, https://doi.org/10.1371/journal.pone.0140381.
- **Not included in this repository** (size). Download the archive and extract it so that `dataset/dataset/data/1.mat … 3064.mat` and `dataset/dataset/cvind.mat` exist.
- **Changes we make:** the semester-2 pipeline converts the `.mat` files to 256×256 arrays (area resampling for images, nearest-neighbour for masks) and uses the dataset's own patient-disjoint 5-fold split (`cvind.mat`).

## ⚙️ Setup (semester 2)
Requires Python 3.11+ and, for training, an NVIDIA GPU (developed on an RTX 3050 Laptop, 4 GB).
```bash
python -m venv .venv
.venv\Scripts\activate            # Windows (Linux/macOS: source .venv/bin/activate)
pip install torch==2.9.1 torchvision==0.24.1 --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
pip install -e . --no-deps
pytest                             # data/GPU tests are skipped when the data or GPU is missing
```
Semester-1 scripts are frozen in [`legacy/semester1/`](legacy/semester1/README.md).

## 🖥️ Local demo (semester 2)
A Gradio app runs the full pipeline on one uploaded slice:
- the predicted tumour mask;
- the segmentation-uncertainty map, from an ensemble of 3 U-Nets;
- the mask-quality score and the 32 px context crop around the mask;
- the tumour type: the calibrated average of the crop classifier and the full-image classifier;
- a conformal **"refer to a radiologist"** flag. By default it uses per-class calibration ([EXP-020](project-log/experiments/EXP-020-conditional-conformal.md)) at α = 0.10, which with these models refers more cases (8.8 % vs 5.5 %) and gives fewer wrong answers (2.2 % vs 3.5 %) than α = 0.05, at lower coverage (0.890 vs 0.936); α = 0.05 can be chosen under Settings, as can the standard rule of the thesis chapter 5;
- a **training-data check**: the copy detector of [EXP-016](project-log/experiments/EXP-016-detector-validation.md) looks for the slice, or a flipped, rotated, cropped or resized copy of it, among the 3,064 Figshare slices and says whether the demo models were trained on it. It needs the detector files in `outputs/exp016` and `outputs/exp017` (not released) and is switched off without them;
- a **comparison with the expert** for slices it recognises as Figshare slices (the provided examples, or an upload the training-data check matches, also flipped or rotated): the expert's outline drawn next to the model's, the Dice on that slice, and whether the answer matches the expert's tumour type. It reads `data/processed/figshare_256/` when present (made by the data pipeline; not released); otherwise it uses the expert masks of the 5 example slices shipped in the weights zip;
- an "About the model" tab with the main results and their limits.

It is a research prototype and **not a medical device**. It **assumes the slice shows a tumour**: all training slices contain a glioma, meningioma or pituitary tumour, so it always answers one of these types and cannot tell that a brain is healthy. The app says so on every result, and more strongly when the segmenter finds no tumour region.

![The demo on a held-out slice it gets wrong: tumour type with per-class referral, training-data check, comparison with the expert and the image outputs](images/demo_app.png)

![Demo outputs: predicted mask, uncertainty map and classifier input for an uncertain (top) and a confident (bottom) case](images/demo_outputs.png)

The model weights are not in git. They are published as a release asset: [`demo-weights-fold3-v2`](https://github.com/mudar123t/Mediscan-AI-MRI-Analysis/releases/tag/demo-weights-fold3-v2), 356 MB, SHA-256 `30edb5626e56175a16b4c941067946003936b7c8a33a0a0dec9e8bbe8853b117`. v2 adds the expert masks of the 5 example slices; the weights are identical to [v1](https://github.com/mudar123t/Mediscan-AI-MRI-Analysis/releases/tag/demo-weights-fold3-v1). After the setup above:
```bash
gh release download demo-weights-fold3-v2 --repo mudar123t/Mediscan-AI-MRI-Analysis   # or download the zip from the release page
unzip mediscan-demo-weights-fold3-v2.zip   # restores runs/<run>/fold3/ and app/examples/ (+ masks/) (Windows: Expand-Archive)
python app/demo_app.py                     # open http://127.0.0.1:7860 (add --device cpu without a GPU)
```
Clicking a provided example switches "Normalise intensities" off (they are already preprocessed); uploading your own image switches it back on. `--preview app/examples/<file>.png` opens the app with that example already analysed. If you trained the models yourself, `python scripts/export_demo_params.py --config configs/demo.yaml` refits the policy parameters and re-exports the examples.
The demo uses the models of one cross-validation fold (`configs/demo.yaml`). Its example slices come from that fold's test patients. Example images: Figshare brain tumour dataset (Cheng et al., CC BY 4.0).

## 📊 Results (semester 2)
All numbers come from **patient-disjoint 5-fold cross-validation** (3,064 slices, 233 patients; no patient appears in both training and test). Brackets are 95 % patient-bootstrap confidence intervals. Classification is reported as balanced accuracy, the mean recall over the three classes.

| | Semester-1 recipe, re-evaluated fairly | Semester 2 |
|---|---|---|
| Segmentation Dice | 0.508 [0.475, 0.541] | **0.786 [0.766, 0.806]** (ResNet-34 U-Net) |
| Classification, balanced accuracy | 0.733 [0.703, 0.765] | **0.949 [0.926, 0.966]** (average of a 32 px context-crop and a full-image ResNet-18; the crop classifier alone: 0.941) |
| External test (BDNeuro-MRI, 733 images that are not copies of Figshare slices) | — | **0.841** (fold mean, final averaged system) |

The semester-1 results reported earlier were inflated: images were split by image, not by patient, so the same patients appeared in training and test, and the test folder contained training images. The left column re-runs the semester-1 recipe on the fair split.

### Research question: should the classifier's input be chosen by segmentation quality?
- **Idea:** an ensemble of 3 U-Nets estimates how much the predicted mask can be trusted; a router gives the classifier a context crop when the mask is trusted and the full image otherwise. In our literature searches (November and December 2026) we found no prior work on brain-tumor MRI that chooses the classifier's input in this way. The closest work, [Nguyen et al. 2026](https://doi.org/10.1109/ACCESS.2026.3729887), always classifies the crop; falling back to the full image when segmentation fails has been proposed for natural images ([Janouskova et al.](https://arxiv.org/abs/2411.15933)).
- **Answer: no advantage over averaging.**
  - On clean data the router ties the crop classifier (0.935 vs 0.941).
  - Under 12 synthetic image corruptions (13 conditions including clean data), any policy that uses both views is far more robust than either view alone: worst case router 0.607, average 0.594, crop 0.535, full image 0.581.
  - A random choice of view at the router's rate is almost as robust (0.600), and the average is at least as good as the router on every summary: best clean accuracy, best mean under corruption, best referral ranking, and 0.841 vs 0.821 on the external data ([EXP-013](project-log/experiments/EXP-013-review2-controls.md), [EXP-014](project-log/experiments/EXP-014-averaging-baseline.md)).
  - The final system therefore averages the two classifiers; the mask-quality score is shown as information.
- **Referral:** a conformal-prediction rule refers about 10 % of the slices at α = 0.1 and raises the accuracy on the answered slices from 0.958 to 0.984. Under strong corruption it refers far more slices, but its coverage is not kept.
- **Data-quality finding:** of BDNeuro-MRI's 5,154 glioma/meningioma/pituitary images, 1,682 are direct copies and 2,296 are mirrored (flipped) copies of Figshare slices. Only 733 images remain once these copies and the ambiguous matches are removed, and only those are used for the external test. An earlier version of this README reported 0.931 on 3,030 images; that figure still included the mirrored copies ([EXP-012](project-log/experiments/EXP-012-review-checks.md)).
- **Pre-specified extras** (both negative, both reported). Neither beats the 3-U-Net ensemble as a mask-quality signal:
  - **Grad-CAM explainability:** the crop classifier puts about 70 % of its attribution on the tumour and its border, against 22 % for the full image.
  - **MedSAM second opinion.**

Full experiment logs, configurations and per-class results are in [`project-log/experiments/`](project-log/experiments/results-summary.md).

### Semester 1 (pilot study)
Qualitative segmentation examples from the semester-1 U-Net:
![Segmentation Comparison](images/segmentation_results1.png)

![Segmentation Comparison](images/segmentation_results2.png)

## 🗺️ Project Roadmap (2-Semester Research)
### Phase 1: Foundation (Semester 1 - Completed, tag `v1.0-semester1`)
- Established a functional Phase 1 system with a pilot dataset.
- Implemented core U-Net and CNN architectures.
- Validated the feasibility of the segmentation-classification pipeline.

### Phase 2: Contribution and rigorous evaluation (Semester 2 - Completed, tag `v2.0-semester2`)
- Patient-disjoint 5-fold cross-validation, bootstrap confidence intervals, external test set, and synthetic distribution shift.
- Stronger models: ResNet-34 U-Net segmenter, ResNet-18 classifier, temperature-scaled probabilities.
- A study of segmentation-quality-aware routing (negative against averaging) and conformal referral; final system: averaged crop and full-image classifiers.
- Pre-specified extra studies: Grad-CAM diagnostic, MedSAM second opinion.
- Local Gradio demo with released model weights.

## 📄 License
- **Code:** [MIT](LICENSE) © 2026 mudar123t.
- **Released model weights** ([demo-weights-fold3-v2](https://github.com/mudar123t/Mediscan-AI-MRI-Analysis/releases/tag/demo-weights-fold3-v2); v1 has the same weights): also MIT. They were trained on the Figshare brain tumour dataset (Cheng et al. 2015, DOI [10.6084/m9.figshare.1512427](https://doi.org/10.6084/m9.figshare.1512427), CC BY 4.0). Please cite that dataset when you use them.
- **Not for clinical use.** This is a research prototype, not a medical device, and must not be used for diagnosis.
