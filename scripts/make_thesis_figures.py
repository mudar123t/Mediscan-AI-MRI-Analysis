"""Thesis / slide figures: pipeline, leakage illustration, semester 1 vs now, examples, UML diagrams.

All numbers are read from the experiment results files (EXP-002, EXP-003), not typed in.
The diagrams are drawn about 8.5 in wide so that the text stays readable when the thesis prints
them 14-16 cm wide (v0.4 figure review). Outputs go to ``images/`` (300 dpi PNG + PDF).

Usage:
    .venv/Scripts/python scripts/make_thesis_figures.py
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Ellipse, FancyArrowPatch, FancyBboxPatch, Polygon, Rectangle

EXP = Path("project-log/experiments")
OUT = Path("images")

# Same roles and colours as the experiment figures: grey = baseline, blue = crop, orange = decision step.
BLUE, ORANGE, GREY = "#2a78d6", "#eb6834", "#6b6a65"
INK, INK2, RULE, PANEL = "#1f1e1c", "#55534e", "#bdbab3", "#f4f3f0"
FS = 10.5  # body text of the diagrams
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": FS, "axes.edgecolor": RULE,
                     "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2, "text.color": INK})
DASH = (0, (4, 3))


def save(fig: plt.Figure, name: str) -> None:
    OUT.mkdir(exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"{name}.{ext}", dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("wrote", OUT / f"{name}.png")


def canvas(w_in: float, xmax: float, ymin: float, ymax: float):
    fig, ax = plt.subplots(figsize=(w_in, w_in * (ymax - ymin) / xmax))
    ax.set_xlim(0, xmax)
    ax.set_ylim(ymin, ymax)
    ax.axis("off")
    fig.subplots_adjust(0, 0, 1, 1)
    return fig, ax


def box(ax, x, y, w, h, text, edge=RULE, face="white", lw=1.1, size=FS, ls="-"):
    p = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08", ec=edge, fc=face, lw=lw)
    p.set_linestyle(ls)
    ax.add_patch(p)
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=size, color=INK, linespacing=1.3)


def arrow(ax, p, q, color=INK2, ls="-", head="-|>", lw=1.2):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle=head, mutation_scale=12, lw=lw, color=color,
                                 shrinkA=0, shrinkB=0, linestyle=ls))


# ---------------------------------------------------------------- 1. pipeline (Figure 1.2)
def fig_pipeline() -> None:
    fig, ax = canvas(8.6, 11, 0.15, 6.2)
    # top row: input -> preprocessing -> segmentation -> (information) mask-quality score
    box(ax, 0.1, 4.9, 1.4, 1.2, "MRI slice\n(T1-CE)")
    box(ax, 1.85, 4.9, 2.4, 1.2, "Preprocessing\n256 × 256, intensity\nnormalization")
    box(ax, 4.6, 4.9, 2.8, 1.2, "Segmentation: 3 × U-Net\n(ResNet-34 encoder);\nmask = threshold 0.5 +\nlargest component")
    box(ax, 7.75, 4.9, 3.15, 1.2, "Mask-quality score u:\ndisagreement of the 3 U-Nets\n(shown to the user; routing\nby u is studied in Ch. 5)",
        edge=GREY, ls=DASH)
    arrow(ax, (1.5, 5.5), (1.85, 5.5))
    arrow(ax, (4.25, 5.5), (4.6, 5.5))
    arrow(ax, (7.4, 5.5), (7.75, 5.5))
    # middle: two classifiers on every slice
    box(ax, 4.6, 3.15, 2.8, 1.0, "Classifier A: ResNet-18\non a crop around the\nmask (+32 px)", edge=GREY, lw=1.4)
    box(ax, 4.6, 1.75, 2.8, 1.0, "Classifier B: ResNet-18\non the full image", edge=GREY, lw=1.4)
    arrow(ax, (6.0, 4.9), (6.0, 4.15))                       # mask defines the crop
    ax.plot([3.05, 3.05], [4.9, 2.25], color=INK2, lw=1.2)   # preprocessed image -> classifier B
    arrow(ax, (3.05, 2.25), (4.6, 2.25))
    # right column: average -> conformal set -> outcome
    box(ax, 7.75, 3.15, 3.15, 1.0, "Average of the two\ncalibrated probability\nvectors", edge=ORANGE, lw=1.7)
    box(ax, 7.75, 1.75, 3.15, 1.0, "Conformal prediction set\n(risk level α, threshold\nfitted on validation)", edge=ORANGE, lw=1.7)
    arrow(ax, (7.4, 3.65), (7.75, 3.65))
    arrow(ax, (7.4, 2.45), (7.75, 3.25))
    arrow(ax, (9.3, 3.15), (9.3, 2.75))
    box(ax, 7.3, 0.3, 1.75, 1.0, "1 class:\nreport the\ntumor type", face=PANEL)
    box(ax, 9.2, 0.3, 1.75, 1.0, "0 or ≥ 2 classes:\nREFER to a\nradiologist", face=PANEL)
    arrow(ax, (8.5, 1.75), (8.2, 1.3))
    arrow(ax, (10.1, 1.75), (10.1, 1.3))
    # legend
    ax.add_patch(Rectangle((0.15, 1.0), 0.45, 0.28, ec=ORANGE, fc="white", lw=1.7))
    ax.text(0.75, 1.14, "final decision step", va="center", fontsize=FS - 0.5, color=INK2)
    r = Rectangle((0.15, 0.45), 0.45, 0.28, ec=GREY, fc="white", lw=1.1)
    r.set_linestyle(DASH)
    ax.add_patch(r)
    ax.text(0.75, 0.59, "information only\n(alternative studied)", va="center", fontsize=FS - 0.5, color=INK2)
    save(fig, "fig_pipeline")


# ---------------------------------------------------------------- 2. leakage (Figure 5.1)
def fig_leakage() -> None:
    rng = np.random.default_rng(3)
    n_pat, n_sl = 6, 8
    fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.9))
    titles = ["Semester 1: split by image", "Semester 2: split by patient"]
    for ax, title, mode in zip(axes, titles, ["image", "patient"]):
        ax.set_xlim(-2.4, n_sl + 0.4)
        ax.set_ylim(-2.0, n_pat + 0.2)
        ax.axis("off")
        ax.set_title(title, fontsize=12, fontweight="bold", loc="left", color=INK)
        test_pat = {1, 4}
        for p in range(n_pat):
            y = n_pat - 1 - p
            ax.text(-0.25, y + 0.4, f"Patient {p + 1}", ha="right", va="center", fontsize=10, color=INK2)
            if mode == "image":
                test = set(rng.choice(n_sl, size=2, replace=False).tolist())
            else:
                test = set(range(n_sl)) if p in test_pat else set()
            for s in range(n_sl):
                ax.add_patch(Rectangle((s + 0.06, y + 0.06), 0.88, 0.7, lw=0, fc=BLUE if s in test else "#d9d7d2"))
            if mode == "image":
                ax.text(n_sl + 0.15, y + 0.4, "!", ha="left", va="center", fontsize=12, color=ORANGE, fontweight="bold")
        note = ("Every patient has slices in both training\nand test, so the test score partly measures\nrecognizing the patient."
                if mode == "image" else
                "Test patients are never seen in training,\nso the score measures generalization\nto new patients.")
        ax.text(-2.3, -1.15, note, ha="left", va="center", fontsize=10, color=INK2, linespacing=1.3)
    fig.legend(handles=[Rectangle((0, 0), 1, 1, fc="#d9d7d2", lw=0), Rectangle((0, 0), 1, 1, fc=BLUE, lw=0)],
               labels=["training slice", "test slice"], loc="upper right", frameon=False, ncol=2, fontsize=10)
    fig.subplots_adjust(wspace=0.12, left=0.02, right=0.98)
    save(fig, "fig_leakage")


# ---------------------------------------------------------------- 3. semester 1 vs now (Figure 5.2)
def fig_sem1_vs_now() -> None:
    seg = json.loads((EXP / "EXP-002-segmentation/results.json").read_text())["runs"]
    cls = json.loads((EXP / "EXP-003-classification/results.json").read_text())["ci"]["balanced_accuracy"]
    seg_rows = [("Semester-1 U-Net,\nsemester-1 training", seg["exp002a_unet_s1_old"]["pooled"]["dice"], GREY),
                ("Semester-1 U-Net,\nnew training recipe", seg["exp002b_unet_s1_new"]["pooled"]["dice"], BLUE),
                ("ResNet-34 U-Net\n(semester 2)", seg["exp002c_unet_r34"]["pooled"]["dice"], BLUE)]
    cls_rows = [("Semester-1 SimpleCNN,\nfull image", cls["exp003a_simplecnn_old:gt"], GREY),
                ("ResNet-18, tumor region\nonly (semester-1 input)", cls["exp003_r18_masked:pred"], BLUE),
                ("ResNet-18,\nfull image", cls["exp003_r18_full:gt"], BLUE),
                ("ResNet-18, 32 px context\ncrop (semester 2)", cls["exp003_r18_crop32:pred"], BLUE)]
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.9))
    xl = "{} (pooled 5-fold,\n95 % patient-bootstrap CI)"
    for ax, rows, title, xlabel in [(axes[0], seg_rows, "Segmentation", xl.format("Dice")),
                                    (axes[1], cls_rows, "Tumor-type classification", xl.format("Balanced accuracy"))]:
        ys = np.arange(len(rows))[::-1]
        for y, (label, m, color) in zip(ys, rows):
            ax.barh(y, m["estimate"], height=0.56, color=color, lw=0)
            ax.errorbar(m["estimate"], y, xerr=[[m["estimate"] - m["ci_low"]], [m["ci_high"] - m["estimate"]]],
                        fmt="none", ecolor=INK, elinewidth=1, capsize=3)
            ax.text(m["ci_high"] + 0.02, y, f"{m['estimate']:.3f}", va="center", fontsize=10, color=INK)
        ax.set_yticks(ys, [r[0] for r in rows], fontsize=10)
        ax.set_xlim(0, 1.18)
        ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0], ["0", "0.25", "0.5", "0.75", "1"], fontsize=10)
        ax.set_xlabel(xlabel, fontsize=10)
        ax.set_title(title, fontsize=12, fontweight="bold", loc="left")
        ax.grid(axis="x", color="#d9d7d2", lw=0.6)
        ax.set_axisbelow(True)
        for s in ("top", "right", "left"):
            ax.spines[s].set_visible(False)
        ax.tick_params(axis="y", length=0)
    fig.legend(handles=[Rectangle((0, 0), 1, 1, fc=GREY), Rectangle((0, 0), 1, 1, fc=BLUE)],
               labels=["semester-1 method, re-evaluated fairly", "semester-2 changes"],
               loc="lower center", bbox_to_anchor=(0.5, -0.1), ncol=2, frameon=False, fontsize=10)
    fig.tight_layout(w_pad=2.0)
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


# ---------------------------------------------------------------- 5. use-case diagram (Figure 3.1)
def fig_usecases() -> None:
    fig, ax = canvas(7.8, 10, 0.0, 5.6)

    def actor(x, y, name):
        ax.add_patch(plt.Circle((x, y + 0.55), 0.17, fill=False, lw=1.4, color=INK))
        ax.plot([x, x], [y + 0.38, y - 0.05], color=INK, lw=1.4)
        ax.plot([x - 0.28, x + 0.28], [y + 0.25, y + 0.25], color=INK, lw=1.4)
        ax.plot([x, x - 0.22], [y - 0.05, y - 0.4], color=INK, lw=1.4)
        ax.plot([x, x + 0.22], [y - 0.05, y - 0.4], color=INK, lw=1.4)
        ax.text(x, y - 0.55, name, ha="center", va="top", fontsize=FS, color=INK)

    ax.add_patch(FancyBboxPatch((2.15, 0.1), 5.7, 5.3, boxstyle="round,pad=0.02,rounding_size=0.1", ec=RULE, fc="white", lw=1.2))
    ax.text(5.0, 5.12, "Mediscan AI (research prototype)", ha="center", fontsize=FS + 0.5, fontweight="bold", color=INK2)
    ucs = [(4.3, "UC1 Analyze an MRI slice"), (3.35, "UC2 Inspect mask,\nuncertainty and decision"),
           (2.4, "UC3 Receive a referral\nwhen uncertain"), (1.45, "UC4 Train and evaluate models\n(5-fold, patient-disjoint)"),
           (0.55, "UC5 Reproduce a\nreported result")]
    for y, t in ucs:
        ax.add_patch(Ellipse((5.0, y), 4.2, 0.82, ec=BLUE, fc="white", lw=1.3))
        ax.text(5.0, y, t, ha="center", va="center", fontsize=FS, color=INK, linespacing=1.15)
    actor(0.85, 3.2, "Radiologist\n(end user)")
    actor(9.15, 3.2, "Researcher /\ndeveloper")
    actor(9.15, 0.95, "Examiner /\nreviewer")
    for y in (4.3, 3.35, 2.4):
        ax.plot([1.2, 2.9], [3.4, y], color=INK2, lw=0.9)
    for y in (4.3, 1.45, 0.55):
        ax.plot([8.8, 7.1], [3.4, y], color=INK2, lw=0.9)
    ax.plot([8.8, 7.1], [1.1, 0.55], color=INK2, lw=0.9)
    save(fig, "fig_usecases")


# ---------------------------------------------------------------- 6. UML component diagram (Figure 4.1)
def fig_components() -> None:
    fig, ax = canvas(8.8, 12, -1.0, 7.35)

    def icon(x, y):  # UML component icon at (x, y) = top-right corner of the box
        ax.add_patch(Rectangle((x - 0.42, y - 0.36), 0.28, 0.22, ec=INK2, fc="white", lw=0.8))
        for dy in (0.04, 0.12):
            ax.add_patch(Rectangle((x - 0.47, y - 0.36 + dy), 0.1, 0.06, ec=INK2, fc="white", lw=0.8))

    def comp(x, y, w, h, title, body, edge=RULE, stereo="«component»", tsize=FS + 0.5):
        ax.add_patch(Rectangle((x, y), w, h, ec=edge, fc="white", lw=1.6 if edge == ORANGE else 1.2))
        if stereo == "«component»":
            icon(x + w, y + h)
        else:  # «artifact»: document icon with a folded corner
            ax.add_patch(Polygon([(x + w - 0.42, y + h - 0.14), (x + w - 0.42, y + h - 0.44), (x + w - 0.18, y + h - 0.44),
                                  (x + w - 0.18, y + h - 0.22), (x + w - 0.26, y + h - 0.14)], closed=True, ec=INK2, fc="white", lw=0.8))
        ax.text(x + 0.12, y + h - 0.2, stereo, fontsize=FS - 1.5, color=INK2, va="center")
        ax.text(x + 0.12, y + h - 0.47, title, fontsize=tsize, fontweight="bold", color=INK, va="center")
        ax.text(x + 0.12, y + h - 0.7, body, fontsize=FS - 0.5, color=INK2, va="top", linespacing=1.25)

    def dep(p, q):
        arrow(ax, p, q, ls=(0, (4, 2.5)), head="->", lw=1.1)

    # top layer: applications, configuration artifact, scripts
    comp(0.3, 5.9, 3.4, 1.35, "Demo app", "app/demo_app.py (Gradio):\nresult, copy check, expert outline")
    comp(4.3, 5.9, 3.3, 1.35, "configs/*.yaml", "settings of every run,\ncopied into the run folder", stereo="«artifact»")
    comp(8.2, 5.9, 3.5, 1.35, "Scripts (40)", "prepare, train, evaluate;\none analysis script per EXP")
    # library package frame
    ax.add_patch(Rectangle((0.1, 0.0), 11.8, 5.4, ec=INK2, fc="none", lw=1.1))
    ax.text(11.75, 5.15, "«library» mediscan", ha="right", va="center", fontsize=FS + 0.5, fontweight="bold", color=INK2)
    # row A
    yA, hA = 2.95, 1.85
    comp(0.35, yA, 2.65, hA, "demo", "analyse(), decide():\naverage, conformal set,\nreport or refer", edge=ORANGE)
    comp(3.3, yA, 2.6, hA, "pipeline", "FoldModels: loads the\nU-Nets and classifiers;\ninfer() → mask, u, logits")
    comp(6.2, yA, 2.6, hA, "uncertainty", "scores u (ensemble,\nMC dropout, TTA);\ncalibration by\ntemperature scaling")
    comp(9.1, yA, 2.6, hA, "router / policy_eval", "fit τ, temperatures and\nconformal thresholds;\nevaluate all policies", edge=ORANGE)
    # row B
    yB, hB, wB = 0.3, 1.75, 2.22
    xs = [0.3, 2.63, 4.96, 7.29, 9.62]
    rowB = [("data", "Figshare reader,\npatient-disjoint\nsplits, leakage\ncheck, augmentation"),
            ("models / views", "U-Net (ResNet-34),\nResNet-18;\nfull image and\ncontext crops"),
            ("metrics / stats", "Dice, HD95, NSD,\nbalanced acc., ECE,\nAURC; patient-\nbootstrap CIs"),
            ("corrupt / degrade", "synthetic image\nshifts; controlled\nmask degradation"),
            ("xai / medsam", "Grad-CAM shares;\nMedSAM second\nopinion (studies)")]
    for x, (t, b) in zip(xs, rowB):
        comp(x, yB, wB, hB, t, b, tsize=FS)
    # dependencies (verified against the imports in app/, scripts/ and src/mediscan/)
    dep((1.4, 5.9), (1.4, yA + hA))          # demo app -> demo
    dep((3.3, 5.9), (4.3, yA + hA))          # demo app -> pipeline
    dep((3.7, 6.55), (4.3, 6.55))            # demo app -> configs
    dep((8.2, 6.55), (7.6, 6.55))            # scripts -> configs
    dep((9.0, 5.9), (9.0, 5.4))              # scripts -> whole library
    ax.text(9.1, 5.66, "uses all packages", fontsize=FS - 1.5, color=INK2, va="center", style="italic")
    dep((1.4, yA), (1.4, yB + hB))           # demo -> data
    dep((4.0, yA), (4.0, yB + hB))           # pipeline -> models/views
    dep((5.6, yA), (5.6, yB + hB))           # pipeline -> metrics (largest component)
    dep((5.9, 3.85), (6.2, 3.85))            # pipeline -> uncertainty
    dep((9.1, 3.85), (8.8, 3.85))            # policy_eval -> calibration / uncertainty
    dep((9.6, yA), (6.9, yB + hB))           # policy_eval -> metrics / stats
    # legend
    ax.add_patch(Rectangle((0.35, -0.72), 0.45, 0.3, ec=ORANGE, fc="white", lw=1.6))
    ax.text(0.95, -0.57, "decision logic (averaging, conformal referral)", va="center", fontsize=FS - 0.5, color=INK2)
    dep((6.9, -0.57), (7.7, -0.57))
    ax.text(7.85, -0.57, "uses (dependency)", va="center", fontsize=FS - 0.5, color=INK2)
    save(fig, "fig_components")


# ---------------------------------------------------------------- 7. UML sequence diagram (Figure 4.2)
def fig_sequence() -> None:
    fig, ax = canvas(8.8, 11.4, -0.55, 6.45)
    lanes = {"rad": 0.5, "app": 2.1, "demo": 3.75, "fold": 5.4, "unet": 7.05, "cls": 8.7, "chk": 10.4}
    names = {"app": ": DemoApp", "demo": ": demo", "fold": ": FoldModels", "unet": ": UNet ×3", "cls": ": Classifier ×2",
             "chk": ": CopyChecker"}
    top, bottom = 5.45, -0.45
    for k, x in lanes.items():
        ax.plot([x, x], [bottom, 5.3 if k == "rad" else top], color=RULE, lw=1, linestyle=DASH, zorder=0)
        if k == "rad":  # actor
            y = 5.55
            ax.add_patch(plt.Circle((x, y + 0.42), 0.12, fill=False, lw=1.3, color=INK))
            ax.plot([x, x], [y + 0.3, y + 0.05], color=INK, lw=1.3)
            ax.plot([x - 0.2, x + 0.2], [y + 0.22, y + 0.22], color=INK, lw=1.3)
            ax.plot([x, x - 0.15], [y + 0.05, y - 0.15], color=INK, lw=1.3)
            ax.plot([x, x + 0.15], [y + 0.05, y - 0.15], color=INK, lw=1.3)
            ax.text(x, y + 0.6, "Radiologist", ha="center", va="bottom", fontsize=FS - 0.5)
        else:
            ax.add_patch(Rectangle((x - 0.76, top), 1.52, 0.45, ec=INK, fc="white", lw=1.1))
            ax.text(x, top + 0.225, names[k], ha="center", va="center", fontsize=FS - 0.5)
    bars = [("app", 5.05, -0.3), ("demo", 4.75, 1.25), ("fold", 4.45, 2.3), ("unet", 4.15, 3.85), ("cls", 2.9, 2.6),
            ("chk", 0.95, 0.65)]
    for k, y0, y1 in bars:
        ax.add_patch(Rectangle((lanes[k] - 0.08, y1), 0.16, y0 - y1, ec=INK, fc="white", lw=0.9, zorder=2))
    half = 0.08

    def msg(a, b, y, text, ret=False, color=INK2, mono=False):
        xa, xb = lanes[a], lanes[b]
        sa = half if xb > xa else -half
        if a == "rad":
            sa = 0
        sb = -half if xb > xa else half
        if b == "rad":
            sb = 0
        arrow(ax, (xa + sa, y), (xb + sb, y), color=color, ls=DASH if ret else "-", head="->" if ret else "-|>")
        ax.text((xa + xb) / 2, y + 0.05, text, ha="center", va="bottom", fontsize=FS - 1, color=INK if color == INK2 else color,
                family="DejaVu Sans Mono" if mono else "DejaVu Sans")

    def self_msg(k, y0, y1, text, color=INK2):
        x = lanes[k] + half
        ax.plot([x, x + 0.35, x + 0.35], [y0, y0, y1], color=color, lw=1.2)
        arrow(ax, (x + 0.35, y1), (x, y1), color=color)
        ax.text(x + 0.45, (y0 + y1) / 2, text, ha="left", va="center", fontsize=FS - 1, color=color, linespacing=1.2,
                bbox=dict(fc="white", ec="none", pad=1.0), zorder=3)

    msg("rad", "app", 5.05, "upload slice")
    msg("app", "demo", 4.75, "analyse(image)", mono=True)
    msg("demo", "fold", 4.45, "infer(image)", mono=True)
    msg("fold", "unet", 4.15, "segment")
    msg("unet", "fold", 3.85, "masks B₁–B₃", ret=True)
    self_msg("fold", 3.6, 3.3, "post-process:\nmask M, score u")
    msg("fold", "cls", 2.9, "crop and full image")
    msg("cls", "fold", 2.6, "two logit vectors", ret=True)
    msg("fold", "demo", 2.3, "M, u, logits", ret=True)
    self_msg("demo", 2.05, 1.5, "decide(): calibrate,\naverage p, conformal\nset C(x), report or REFER", color=ORANGE)
    msg("demo", "app", 1.25, "result + reason", ret=True)
    msg("app", "chk", 0.95, "check(image)", mono=True)
    msg("chk", "app", 0.65, "Figshare copy? test / train / new", ret=True)
    self_msg("app", 0.45, 0.1, "expert outline\n(if known)")
    msg("app", "rad", -0.3, "type or REFER", ret=True)
    save(fig, "fig_sequence")


if __name__ == "__main__":
    fig_pipeline()
    fig_leakage()
    fig_sem1_vs_now()
    fig_examples()
    fig_usecases()
    fig_components()
    fig_sequence()
