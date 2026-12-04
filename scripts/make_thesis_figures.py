"""Thesis / slide figures (pre-thesis item 5): pipeline diagram, leakage illustration, semester 1 vs now.

All numbers are read from the experiment results files (EXP-002, EXP-003), not typed in.
Outputs go to ``images/`` (300 dpi PNG + PDF).

Usage:
    .venv/Scripts/python scripts/make_thesis_figures.py
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle

EXP = Path("project-log/experiments")
OUT = Path("images")

# Same roles and colours as the experiment figures (eval_exp006.py): grey = baseline, blue = crop, orange = router.
BLUE, ORANGE, GREY = "#2a78d6", "#eb6834", "#6b6a65"
INK, INK2, RULE, PANEL = "#1f1e1c", "#55534e", "#d9d7d2", "#f4f3f0"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.edgecolor": RULE,
                     "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2, "text.color": INK})


def save(fig: plt.Figure, name: str) -> None:
    OUT.mkdir(exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"{name}.{ext}", dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("wrote", OUT / f"{name}.png")


# ---------------------------------------------------------------- 1. pipeline
def box(ax, x, y, w, h, text, edge=RULE, face="white", lw=1.0, bold=False, size=9.5):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08",
                                ec=edge, fc=face, lw=lw))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=size,
            fontweight="bold" if bold else "normal", color=INK, linespacing=1.35)


def arrow(ax, p, q, text=None, color=INK2, toff=(0, 0.12)):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=11, lw=1.2, color=color,
                                 shrinkA=2, shrinkB=2))
    if text:
        ax.text((p[0] + q[0]) / 2 + toff[0], (p[1] + q[1]) / 2 + toff[1], text, ha="center", va="bottom",
                fontsize=8.5, color=INK2)


def fig_pipeline() -> None:
    fig, ax = plt.subplots(figsize=(11, 4.6))
    ax.set_xlim(0, 11)
    ax.set_ylim(0, 4.6)
    ax.axis("off")
    h = 0.95
    # row 1: input -> preprocessing -> segmentation ensemble
    box(ax, 0.1, 3.3, 1.6, h, "MRI slice\n(T1-CE)")
    box(ax, 2.2, 3.3, 1.9, h, "Preprocessing\n256 × 256, intensity\nnormalization")
    box(ax, 4.6, 3.3, 2.6, h, "Segmentation: 3 × U-Net\n(ResNet-34 encoder) → mask\n(threshold 0.5 + largest\nconnected component)", size=8.8)
    box(ax, 7.7, 3.3, 3.1, h, "Mask-quality score u\n= disagreement of the 3 U-Nets\n(shown to the user; routing by u\nstudied in Chapter 5)", edge=GREY, lw=1.1, size=8.8)
    ax.patches[-1].set_linestyle((0, (4, 3)))
    arrow(ax, (1.7, 3.78), (2.2, 3.78))
    arrow(ax, (4.1, 3.78), (4.6, 3.78))
    arrow(ax, (7.2, 3.78), (7.7, 3.78))
    # row 2: two classifiers on every slice
    box(ax, 4.0, 2.25, 3.0, 0.85, "Classifier A: ResNet-18 on a\ncrop around the mask (+32 px)", edge=BLUE, lw=1.4)
    box(ax, 4.0, 1.15, 3.0, 0.85, "Classifier B: ResNet-18 on the\nfull image", edge=GREY, lw=1.4)
    arrow(ax, (5.5, 3.3), (5.5, 3.1))
    box(ax, 7.7, 1.55, 3.1, 1.2, "Average of the two\ntemperature-scaled\nprobability vectors", edge=ORANGE, lw=1.6)
    arrow(ax, (7.0, 2.67), (7.7, 2.3))
    arrow(ax, (7.0, 1.57), (7.7, 1.95))
    # row 3: conformal -> output
    box(ax, 0.1, 1.15, 3.3, 1.95, "Conformal prediction set\nfrom the averaged probabilities\n(risk level α, threshold fitted\non validation)")
    ax.add_patch(FancyArrowPatch((9.25, 1.55), (3.4, 1.35), connectionstyle="arc3,rad=-0.25", arrowstyle="-|>",
                                 mutation_scale=11, lw=1.2, color=INK2))
    box(ax, 0.1, 0.1, 1.55, 0.75, "1 class:\nreport the\ntumor type", face=PANEL, size=9)
    box(ax, 1.85, 0.1, 1.55, 0.75, "0 or ≥ 2 classes:\nREFER to a\nradiologist", face=PANEL, size=9)
    arrow(ax, (0.88, 1.15), (0.88, 0.85))
    arrow(ax, (2.62, 1.15), (2.62, 0.85))
    # legend
    ax.add_patch(Rectangle((4.0, 0.33), 0.32, 0.2, ec=ORANGE, fc="white", lw=1.6))
    ax.text(4.42, 0.43, "final decision step", va="center", fontsize=8.5, color=INK2)
    r = Rectangle((6.6, 0.33), 0.32, 0.2, ec=GREY, fc="white", lw=1.1)
    r.set_linestyle((0, (4, 3)))
    ax.add_patch(r)
    ax.text(7.02, 0.43, "information only (alternative studied)", va="center", fontsize=8.5, color=INK2)
    save(fig, "fig_pipeline")


# ---------------------------------------------------------------- 2. leakage
def fig_leakage() -> None:
    rng = np.random.default_rng(3)
    n_pat, n_sl = 6, 8
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.9))
    titles = ["Semester 1: split by image", "Semester 2: split by patient"]
    for ax, title, mode in zip(axes, titles, ["image", "patient"]):
        ax.set_xlim(-2.2, n_sl + 0.3)
        ax.set_ylim(-1.3, n_pat + 0.2)
        ax.axis("off")
        ax.set_title(title, fontsize=11.5, fontweight="bold", loc="left", color=INK)
        test_pat = {1, 4}
        for p in range(n_pat):
            y = n_pat - 1 - p
            ax.text(-0.25, y + 0.4, f"Patient {p + 1}", ha="right", va="center", fontsize=9, color=INK2)
            if mode == "image":
                test = set(rng.choice(n_sl, size=2, replace=False).tolist())
            else:
                test = set(range(n_sl)) if p in test_pat else set()
            for s in range(n_sl):
                is_test = s in test
                ax.add_patch(Rectangle((s + 0.06, y + 0.06), 0.88, 0.7, lw=0,
                                       fc=BLUE if is_test else "#d9d7d2"))
            if mode == "image":
                ax.text(n_sl + 0.15, y + 0.4, "!", ha="left", va="center", fontsize=11, color=ORANGE, fontweight="bold")
        note = ("Every patient has slices in both training and test:\nthe test score partly measures recognising the patient."
                if mode == "image" else
                "Test patients are never seen in training:\nthe score measures generalisation to new patients.")
        ax.text(-2.1, -0.85, note, ha="left", va="center", fontsize=9, color=INK2)
    # shared legend
    fig.legend(handles=[Rectangle((0, 0), 1, 1, fc="#d9d7d2", lw=0), Rectangle((0, 0), 1, 1, fc=BLUE, lw=0)],
               labels=["training slice", "test slice"], loc="upper right", frameon=False, ncol=2, fontsize=9)
    fig.subplots_adjust(wspace=0.25)
    save(fig, "fig_leakage")


# ---------------------------------------------------------------- 3. semester 1 vs now
def fig_sem1_vs_now() -> None:
    seg = json.loads((EXP / "EXP-002-segmentation/results.json").read_text())["runs"]
    cls = json.loads((EXP / "EXP-003-classification/results.json").read_text())["ci"]["balanced_accuracy"]
    seg_rows = [("Semester-1 U-Net, semester-1 training", seg["exp002a_unet_s1_old"]["pooled"]["dice"], GREY),
                ("Semester-1 U-Net, new training recipe", seg["exp002b_unet_s1_new"]["pooled"]["dice"], BLUE),
                ("ResNet-34 U-Net (semester 2)", seg["exp002c_unet_r34"]["pooled"]["dice"], BLUE)]
    cls_rows = [("Semester-1 SimpleCNN, full image", cls["exp003a_simplecnn_old:gt"], GREY),
                ("ResNet-18, background removed\n(semester-1 ROI idea)", cls["exp003_r18_masked:pred"], BLUE),
                ("ResNet-18, full image", cls["exp003_r18_full:gt"], BLUE),
                ("ResNet-18, 32 px context crop\n(semester 2)", cls["exp003_r18_crop32:pred"], BLUE)]
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.6), gridspec_kw={"width_ratios": [1, 1]})
    for ax, rows, title, xlabel in [
            (axes[0], seg_rows, "Segmentation", "Dice (pooled 5-fold, 95 % patient-bootstrap CI)"),
            (axes[1], cls_rows, "Tumor-type classification", "Balanced accuracy (5-fold, 95 % CI)")]:
        ys = np.arange(len(rows))[::-1]
        for y, (label, m, color) in zip(ys, rows):
            ax.barh(y, m["estimate"], height=0.56, color=color, lw=0)
            ax.errorbar(m["estimate"], y, xerr=[[m["estimate"] - m["ci_low"]], [m["ci_high"] - m["estimate"]]],
                        fmt="none", ecolor=INK, elinewidth=1, capsize=3)
            ax.text(m["ci_high"] + 0.015, y, f"{m['estimate']:.3f}", va="center", fontsize=9.5, color=INK)
        ax.set_yticks(ys, [r[0] for r in rows], fontsize=9)
        ax.set_xlim(0, 1.08)
        ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0])
        ax.set_xlabel(xlabel, fontsize=9)
        ax.set_title(title, fontsize=11.5, fontweight="bold", loc="left")
        ax.grid(axis="x", color=RULE, lw=0.6)
        ax.set_axisbelow(True)
        for s in ("top", "right", "left"):
            ax.spines[s].set_visible(False)
        ax.tick_params(axis="y", length=0)
    fig.legend(handles=[Rectangle((0, 0), 1, 1, fc=GREY), Rectangle((0, 0), 1, 1, fc=BLUE)],
               labels=["semester-1 method, re-evaluated fairly", "semester-2 changes"],
               loc="lower center", bbox_to_anchor=(0.5, -0.16), ncol=2, frameon=False, fontsize=9)
    fig.subplots_adjust(wspace=0.95)
    save(fig, "fig_sem1_vs_now")


# ---------------------------------------------------------------- 4. example slices (needs local data)
def fig_examples() -> None:
    """Three slices per class with the expert outline; same rows as EXP-001 samples.png, no per-panel labels."""
    proc = Path("data/processed/figshare_256")
    if not (proc / "images.npy").exists():
        print("skip fig_examples: processed data not found")
        return
    import cv2
    import pandas as pd

    imgs, masks = np.load(proc / "images.npy"), np.load(proc / "masks.npy")
    rows = {"Meningioma": [193, 365, 453], "Glioma": [736, 2794, 2562], "Pituitary": [1587, 1810, 1416]}
    meta = pd.read_csv(proc / "metadata.csv")
    fig, axes = plt.subplots(3, 3, figsize=(7.2, 7.4))
    for r, (name, files) in enumerate(rows.items()):
        for c, f in enumerate(files):
            i = int(meta.index[meta.file == f][0])
            rgb = np.repeat(imgs[i][..., None], 3, axis=2).copy()
            cnts, _ = cv2.findContours(masks[i].astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            cv2.drawContours(rgb, cnts, -1, (235, 104, 52), 1)
            ax = axes[r, c]
            ax.imshow(rgb)
            ax.set_xticks([])
            ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_visible(False)
            if c == 0:
                ax.set_ylabel(name, fontsize=12, fontweight="bold", color=INK)
    fig.subplots_adjust(wspace=0.03, hspace=0.03)
    save(fig, "fig_examples")


# ---------------------------------------------------------------- 5. use-case diagram
def fig_usecases() -> None:
    fig, ax = plt.subplots(figsize=(10, 5.4))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 5.4)
    ax.axis("off")

    def actor(x, y, name):
        ax.add_patch(plt.Circle((x, y + 0.55), 0.17, fill=False, lw=1.4, color=INK))
        ax.plot([x, x], [y + 0.38, y - 0.05], color=INK, lw=1.4)
        ax.plot([x - 0.28, x + 0.28], [y + 0.25, y + 0.25], color=INK, lw=1.4)
        ax.plot([x, x - 0.22], [y - 0.05, y - 0.4], color=INK, lw=1.4)
        ax.plot([x, x + 0.22], [y - 0.05, y - 0.4], color=INK, lw=1.4)
        ax.text(x, y - 0.65, name, ha="center", va="top", fontsize=10, color=INK)

    ax.add_patch(FancyBboxPatch((2.1, 0.25), 5.8, 4.9, boxstyle="round,pad=0.02,rounding_size=0.1", ec=RULE, fc="white", lw=1.2))
    ax.text(5.0, 4.95, "Mediscan AI (research prototype)", ha="center", fontsize=10.5, fontweight="bold", color=INK2)
    ucs = [(5.0, 4.2, "UC1 Analyze an MRI slice"), (5.0, 3.35, "UC2 Inspect mask, uncertainty\nand routing decision"),
           (5.0, 2.45, "UC3 Receive referral when uncertain"), (5.0, 1.55, "UC4 Train and evaluate models\n(5-fold, patient-disjoint)"),
           (5.0, 0.75, "UC5 Reproduce a reported result")]
    for x, y, t in ucs:
        ax.add_patch(matplotlib_ellipse(x, y))
        ax.text(x, y, t, ha="center", va="center", fontsize=9, color=INK, linespacing=1.2)
    actor(0.9, 3.2, "Radiologist\n(end user)")
    actor(9.1, 3.2, "Researcher /\ndeveloper")
    actor(9.1, 0.9, "Examiner /\nreviewer")
    for y in (4.2, 3.35, 2.45):
        ax.plot([1.25, 3.25], [3.4, y], color=INK2, lw=0.9)
    for y in (4.2, 1.55, 0.75):
        ax.plot([8.75, 6.75], [3.4, y], color=INK2, lw=0.9)
    ax.plot([8.75, 6.75], [1.1, 0.75], color=INK2, lw=0.9)
    save(fig, "fig_usecases")


# ---------------------------------------------------------------- 6. UML component diagram
def fig_components() -> None:
    fig, ax = plt.subplots(figsize=(11, 6.2))
    ax.set_xlim(0, 11)
    ax.set_ylim(0, 6.2)
    ax.axis("off")

    def comp(x, y, w, h, title, body, edge=RULE):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="square,pad=0", ec=edge, fc="white", lw=1.3))
        ax.add_patch(Rectangle((x + w - 0.42, y + h - 0.32), 0.26, 0.18, ec=INK2, fc="white", lw=0.8))
        ax.text(x + 0.12, y + h - 0.22, title, fontsize=9.5, fontweight="bold", color=INK, va="center")
        ax.text(x + 0.12, y + h - 0.42, body, fontsize=8, color=INK2, va="top", linespacing=1.3)

    def dep(p, q):
        ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=10, lw=1, color=INK2, linestyle=(0, (4, 3))))

    ax.text(0.1, 6.0, "Applications", fontsize=9, color=INK2, style="italic")
    comp(0.1, 4.55, 3.0, 1.3, "Demo app (Gradio)", "app/demo_app.py\nupload → result view")
    comp(3.5, 4.55, 3.6, 1.3, "Experiment scripts (25)", "prepare, train, evaluate,\none analysis script per EXP")
    comp(7.5, 4.55, 3.4, 1.3, "Configuration", "configs/*.yaml, split files,\nrun folders (config + env)")
    ax.text(0.1, 4.25, "mediscan library", fontsize=9, color=INK2, style="italic")
    comp(0.1, 2.5, 2.5, 1.55, "pipeline / demo", "FoldModels: 3 U-Nets,\nviews, classifiers;\nanalyse, decide", edge=ORANGE)
    comp(2.8, 2.5, 2.5, 1.55, "router / policy_eval", "route, fit τ, conformal\nsets; fit and apply\nall policy parameters", edge=ORANGE)
    comp(5.5, 2.5, 2.5, 1.55, "uncertainty", "ensemble, MC dropout,\nTTA scores (u);\ncalibration (temperature)")
    comp(8.2, 2.5, 2.7, 1.55, "models / views", "U-Net (ResNet-34),\nResNet-18; full image,\nmasked, context crops")
    comp(0.1, 0.35, 2.5, 1.7, "data", "Figshare reader,\npatient-disjoint splits\n(+ leakage check),\ndatasets, augmentation")
    comp(2.8, 0.35, 2.5, 1.7, "metrics / stats", "Dice, IoU, HD95, NSD;\nbalanced acc., ECE;\nAURC; patient\nbootstrap CIs")
    comp(5.5, 0.35, 2.5, 1.7, "corrupt / degrade", "synthetic shifts;\ncontrolled mask\ndegradation")
    comp(8.2, 0.35, 2.7, 1.7, "xai / medsam", "Grad-CAM shares;\nMedSAM second\nopinion (studies)")
    dep((1.6, 4.55), (1.4, 4.05))
    dep((5.3, 4.55), (4.05, 4.05))
    dep((6.75, 4.55), (6.75, 4.05))
    dep((2.6, 3.25), (2.8, 3.25))
    dep((1.35, 2.5), (1.35, 2.05))
    dep((5.3, 3.0), (5.5, 3.0))
    dep((4.05, 2.5), (4.05, 2.05))
    dep((9.55, 4.55), (9.55, 4.05))
    save(fig, "fig_components")


# ---------------------------------------------------------------- 7. UML sequence diagram (one slice)
def fig_sequence() -> None:
    fig, ax = plt.subplots(figsize=(11, 6.0))
    ax.set_xlim(0, 11)
    ax.set_ylim(0, 6.0)
    ax.axis("off")
    lanes = [("Radiologist", 0.8), ("Demo app", 2.6), ("FoldModels", 4.5), ("3 × U-Net", 6.3), ("Classifiers", 8.0), ("Averaging", 9.8)]
    for name, x in lanes:
        ax.add_patch(Rectangle((x - 0.7, 5.45), 1.4, 0.4, ec=INK, fc="white", lw=1.1))
        ax.text(x, 5.65, name, ha="center", va="center", fontsize=9, color=INK)
        ax.plot([x, x], [0.2, 5.45], color=RULE, lw=1, linestyle=(0, (4, 3)))
    msgs = [(0.8, 2.6, 5.05, "upload slice"), (2.6, 4.5, 4.65, "analyse(image)"), (4.5, 6.3, 4.25, "segment"),
            (6.3, 4.5, 3.85, "masks B₁–B₃, mask M, score u"), (4.5, 8.0, 3.45, "crop and full image"),
            (8.0, 9.8, 3.05, "two calibrated probability vectors"), (9.8, 4.5, 2.65, "average p, conformal set C(x)"),
            (4.5, 2.6, 1.85, "result (mask, u, crop, p, set)"), (2.6, 0.8, 1.2, "tumor type or REFER + reason")]
    for x0, x1, y, t in msgs:
        ax.add_patch(FancyArrowPatch((x0, y), (x1, y), arrowstyle="-|>", mutation_scale=10, lw=1.1,
                                     color=ORANGE if t.startswith(("two", "average")) else INK2,
                                     linestyle="-" if x1 > x0 else (0, (4, 2))))
        ax.text((x0 + x1) / 2, y + 0.08, t, ha="center", va="bottom", fontsize=8.5, color=INK)
    save(fig, "fig_sequence")


def matplotlib_ellipse(x, y):
    from matplotlib.patches import Ellipse

    return Ellipse((x, y), 3.5, 0.72, ec=BLUE, fc="white", lw=1.3)


if __name__ == "__main__":
    fig_pipeline()
    fig_leakage()
    fig_sem1_vs_now()
    fig_examples()
    fig_usecases()
    fig_components()
    fig_sequence()
