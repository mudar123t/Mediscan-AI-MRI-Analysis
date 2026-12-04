# Mediscan AI: Automated Brain Tumor Analysis
## A Two-Stage Deep Learning Pipeline for MRI Segmentation and Classification

## 📌 Project Overview
Mediscan AI is an intelligent medical imaging system developed to assist in the early diagnosis of brain tumors. This project implements a sophisticated two-stage pipeline: a U-Net architecture for pixel-level segmentation to localize the tumor, followed by a CNN to classify the detected tumor into specific categories.
In semester 2, the segmentation is used to **route** the classifier. When the predicted mask is trustworthy, the classifier sees a context crop around the tumour; otherwise it sees the full image. Uncertain cases are flagged for referral. Masking the tumour out completely, the semester-1 approach, removed useful context and lowered accuracy (−0.079 vs the full image; see Results).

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

## 🖥️ Local demo (semester 2, M2)
A Gradio app runs the full pipeline on one uploaded slice:
- the predicted tumour mask;
- the segmentation-uncertainty map, from an ensemble of 3 U-Nets;
- the **routing decision**: if the mask is trusted, the classifier sees a 32 px context crop around it; otherwise it sees the full image. The reason is shown;
- the calibrated class probabilities;
- a conformal **"refer to a radiologist"** flag.

It is a research prototype and **not a medical device**.

![Demo outputs: predicted mask, uncertainty map and classifier input for an uncertain (top) and a confident (bottom) case](images/demo_outputs.png)

The model weights are not in git. They are published as a release asset: [`demo-weights-fold3-v1`](https://github.com/mudar123t/Mediscan-AI-MRI-Analysis/releases/tag/demo-weights-fold3-v1), 356 MB, SHA-256 `da2c6928b294cf7a14e4df5c18b6dca1914684970f3cc9e363c2e248db1cf8eb`. After the setup above:
```bash
gh release download demo-weights-fold3-v1 --repo mudar123t/Mediscan-AI-MRI-Analysis   # or download the zip from the release page
unzip mediscan-demo-weights-fold3.zip      # restores runs/<run>/fold3/ and app/examples/ (Windows: Expand-Archive)
python app/demo_app.py                     # open http://127.0.0.1:7860 (add --device cpu without a GPU)
```
For the provided examples, untick "Apply intensity normalisation", because they are already preprocessed. If you trained the models yourself, `python scripts/export_demo_params.py --config configs/demo.yaml` refits the policy parameters and re-exports the examples.
The demo uses the models of one cross-validation fold (`configs/demo.yaml`). Its example slices come from that fold's test patients. Example images: Figshare brain tumour dataset (Cheng et al., CC BY 4.0).

## 📊 Results (semester 2)
All numbers come from **patient-disjoint 5-fold cross-validation** (3,064 slices, 233 patients; no patient appears in both training and test). Brackets are 95 % patient-bootstrap confidence intervals. Classification is reported as balanced accuracy, the mean recall over the three classes.

| | Semester-1 recipe, re-evaluated fairly | Semester 2 |
|---|---|---|
| Segmentation Dice | 0.508 [0.475, 0.541] | **0.786 [0.766, 0.806]** (ResNet-34 U-Net) |
| Classification, balanced accuracy | 0.733 [0.703, 0.765] | **0.941 [0.916, 0.961]** (ResNet-18, 32 px context crop from predicted masks) |
| External test (BDNeuro-MRI, 733 images that are not copies of Figshare slices) | — | **0.845** (fold mean, crop classifier) |

The semester-1 results reported earlier were inflated: images were split by image, not by patient, so the same patients appeared in training and test, and the test folder contained training images. The left column re-runs the semester-1 recipe on the fair split.

### Contribution: segmentation-quality-aware routing
- **What it does:** an ensemble of 3 U-Nets estimates how much the predicted mask can be trusted.
  - If the mask is trusted, the classifier sees a context crop around the tumour; otherwise it sees the full image.
  - A conformal-prediction rule flags uncertain cases for referral to a radiologist.
- **Novelty:** in our literature searches (November and December 2026) we found no prior work on brain-tumour MRI that chooses the classifier's input from segmentation quality.
  - The closest work, [Nguyen et al. 2026](https://doi.org/10.1109/ACCESS.2026.3729887), uses the same dataset with a segmentation-guided crop, conformal prediction and abstention, but it always classifies the crop.
  - Falling back to the full image when segmentation fails has been proposed for natural images ([Janouskova et al.](https://arxiv.org/abs/2411.15933)).
- **Findings:**
  - **On clean in-distribution data**, the router ties the best single view (0.935 vs 0.941, not significant). It lowers the referral risk compared with the full image: AURC −0.0115 [−0.0327, −0.0006].
  - **Under 12 synthetic image corruptions** (noise, blur, gamma, bias field; 13 conditions including clean data), it is the most robust policy. Its worst-case balanced accuracy is **0.607**, against 0.535 for the crop and 0.581 for the full image. Worst case vs the crop: +0.072 [+0.051, +0.110]. Heavy blur vs the crop: +0.145 [+0.103, +0.186].
  - **Oracle routing** would reach 0.974. The limiting factor is the routing signal.
- **Data-quality finding:** of BDNeuro-MRI's 5,154 glioma/meningioma/pituitary images, 1,682 are direct copies and 2,296 are mirrored (flipped) copies of Figshare slices. Only 733 images remain once these copies and the ambiguous matches are removed, and only those are used for the external test. An earlier version of this README reported 0.931 on 3,030 images; that figure still included the mirrored copies ([EXP-012](project-log/experiments/EXP-012-review-checks.md)).
- **Pre-specified extras** (both negative, both reported). Neither beats the 3-U-Net ensemble as a routing signal:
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
- Segmentation-quality-aware routing with conformal referral (main contribution).
- Pre-specified extra studies: Grad-CAM diagnostic, MedSAM second opinion.
- Local Gradio demo with released model weights.

## 📄 License
- **Code:** [MIT](LICENSE) © 2026 mudar123t.
- **Released model weights** ([demo-weights-fold3-v1](https://github.com/mudar123t/Mediscan-AI-MRI-Analysis/releases/tag/demo-weights-fold3-v1)): also MIT. They were trained on the Figshare brain tumour dataset (Cheng et al. 2015, DOI [10.6084/m9.figshare.1512427](https://doi.org/10.6084/m9.figshare.1512427), CC BY 4.0). Please cite that dataset when you use them.
- **Not for clinical use.** This is a research prototype, not a medical device, and must not be used for diagnosis.
