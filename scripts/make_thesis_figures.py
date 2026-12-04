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
    box(ax, 2.2, 3.3, 1.9, h, "Preprocessing\n256 × 256, intensity\nnormalisation")
    box(ax, 4.6, 3.3, 2.6, h, "Segmentation: 3 × U-Net\n(ResNet-34 encoder) → mask\n(threshold 0.5 + largest\nconnected component)", size=8.8)
    box(ax, 7.7, 3.3, 3.1, h, "Mask-quality score u\n= disagreement between the\n3 U-Net masks", edge=ORANGE, lw=1.6)
    arrow(ax, (1.7, 3.78), (2.2, 3.78))
    arrow(ax, (4.1, 3.78), (4.6, 3.78))
    arrow(ax, (7.2, 3.78), (7.7, 3.78))
    # row 2: router
    box(ax, 7.7, 1.85, 3.1, 0.95, "Router\nis the mask trustworthy?\nu ≤ τ₁ (τ₁ fitted on validation)", edge=ORANGE, lw=1.6, bold=False)
    arrow(ax, (9.25, 3.3), (9.25, 2.8))
    box(ax, 4.0, 2.25, 3.0, 0.85, "Classifier A: ResNet-18 on a\ncrop around the mask (+32 px)", edge=BLUE, lw=1.4)
    box(ax, 4.0, 1.15, 3.0, 0.85, "Classifier B: ResNet-18 on the\nfull image", edge=GREY, lw=1.4)
    arrow(ax, (7.7, 2.5), (7.0, 2.62), "yes", toff=(0, 0.04))
    arrow(ax, (7.7, 2.15), (7.0, 1.6), "no", toff=(0.05, -0.28))
    # row 3: calibration -> conformal -> output
    box(ax, 0.1, 1.15, 3.3, 1.95, "Temperature-scaled\nprobabilities\n↓\nConformal prediction set\n(risk level α, fitted on validation)")
    arrow(ax, (4.0, 2.67), (3.4, 2.4))
    arrow(ax, (4.0, 1.57), (3.4, 1.85))
    box(ax, 0.1, 0.1, 1.55, 0.75, "1 class:\nreport the\ntumour type", face=PANEL, size=9)
    box(ax, 1.85, 0.1, 1.55, 0.75, "0 or ≥ 2 classes:\nREFER to a\nradiologist", face=PANEL, size=9)
    arrow(ax, (0.88, 1.15), (0.88, 0.85))
    arrow(ax, (2.62, 1.15), (2.62, 0.85))
    # legend for the outline roles
    ax.add_patch(Rectangle((4.0, 0.33), 0.32, 0.2, ec=ORANGE, fc="white", lw=1.6))
    ax.text(4.42, 0.43, "new: segmentation-quality-aware routing", va="center", fontsize=8.5, color=INK2)
    ax.add_patch(Rectangle((8.0, 0.33), 0.32, 0.2, ec=RULE, fc="white", lw=1.0))
    ax.text(8.42, 0.43, "established techniques", va="center", fontsize=8.5, color=INK2)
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
            (axes[1], cls_rows, "Tumour-type classification", "Balanced accuracy (5-fold, 95 % CI)")]:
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


if __name__ == "__main__":
    fig_pipeline()
    fig_leakage()
    fig_sem1_vs_now()
