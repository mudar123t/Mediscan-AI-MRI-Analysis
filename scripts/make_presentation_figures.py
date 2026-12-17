"""Slide figures for the final jury presentation (dark, clinical style).

Every number is read from a project results file (``project-log/experiments/**/results*.json`` or
``data/processed/bdneuro_256/report.json``). The only typed values are in ``MD_ONLY`` below, with the
file and line they come from. One message per figure; the slide carries the title, so the images have none.

Outputs: ``presentation/figures/<name>.png`` (200 dpi, 16:9-friendly, dark facecolor).

Usage (from the repository root):
    .venv/Scripts/python scripts/make_presentation_figures.py
"""

from __future__ import annotations

import json
import textwrap
from pathlib import Path
from typing import Any

import cv2
import matplotlib.pyplot as plt
import numpy as np

EXP = Path("project-log/experiments")
OUT = Path("presentation/figures")
EXAMPLES = Path("app/examples")
BDNEURO_REPORT = Path("data/processed/bdneuro_256/report.json")  # local only (git-ignored)

# ---------------------------------------------------------------- style (decided: dark, clinical)
BG = "#0B0F14"      # near-black, like an MRI viewer
INK = "#E6EDF3"     # text
MUTED = "#7D8590"   # secondary text, baselines, "before"
TEAL = "#00C2A8"    # the one accent: our result / now
WARN = "#FF6B6B"    # only for leak / copies / wrong
RULE = "#2A313A"    # faint axis line on the dark surface
DPI = 200
FS_AX = 20          # axis labels / tick labels
FS_VAL = 26         # value labels
FS_NOTE = 17        # footnotes (source / set size)

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": FS_AX, "text.color": INK, "axes.labelcolor": INK,
    "axes.edgecolor": RULE, "xtick.color": MUTED, "ytick.color": INK, "axes.facecolor": BG,
    "figure.facecolor": BG, "savefig.facecolor": BG,
})

# Values that exist only in an EXP markdown file (not in any results file).
MD_ONLY: dict[str, Any] = {
    # EXP-009-external.md line 23: "Duplicate = correlation >= 0.96: 1,682 images" -- also in
    # data/processed/bdneuro_256/report.json (corr_audit.groups); the JSON is used when present.
    "bdneuro_direct_copies": 1682,
    # EXP-009-external.md line 24: "Ambiguous = 0.90-0.96: 442 images, excluded" (same JSON fallback).
    "bdneuro_ambiguous": 442,
    # EXP-009-external.md line 20: "5,154 in total" (same JSON fallback).
    "bdneuro_total": 5154,
}


def load(rel: str) -> dict:
    """Read a JSON file under project-log/experiments."""
    return json.loads((EXP / rel).read_text(encoding="utf-8"))


def save(fig: plt.Figure, name: str) -> None:
    """Write one PNG with the dark facecolor (no transparent background)."""
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f"{name}.png", dpi=DPI, facecolor=BG)
    plt.close(fig)
    print("wrote", OUT / f"{name}.png")


def footer(fig: plt.Figure, text: str, width: int = 112) -> None:
    """Small grey source note at the bottom left, wrapped so it never runs off the image."""
    lines = textwrap.wrap(text.replace("\n", " "), width)
    fig.text(0.03, 0.02, "\n".join(lines), fontsize=FS_NOTE - 3, color=MUTED, ha="left", va="bottom")


def clean_axes(ax: plt.Axes, keep_bottom: bool = True) -> None:
    """No grid, no top/right/left spines; a faint baseline only."""
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_visible(keep_bottom)
    ax.spines["bottom"].set_color(RULE)
    ax.tick_params(axis="both", length=0)
    ax.grid(False)


def ci_line(ax: plt.Axes, x: float, lo: float, hi: float, cap: float = 0.06) -> None:
    """Thin 95 % CI whisker in the text colour."""
    ax.plot([x, x], [lo, hi], color=INK, lw=2, solid_capstyle="butt", zorder=5)
    for y in (lo, hi):
        ax.plot([x - cap, x + cap], [y, y], color=INK, lw=2, zorder=5)


def vbars(ax: plt.Axes, rows: list[tuple[str, dict, str]], ymin: float, ymax: float,
          fmt: str = "{:.3f}", width: float = 0.62) -> None:
    """Vertical bars with CI whiskers and a value label above each bar.

    rows: (tick label, {"estimate", optional "ci_low", "ci_high"}, colour).
    """
    for i, (_, m, col) in enumerate(rows):
        ax.bar(i, m["estimate"] - ymin, bottom=ymin, width=width, color=col, lw=0)
        top = m["estimate"]
        if "ci_low" in m:
            ci_line(ax, i, m["ci_low"], m["ci_high"])
            top = m["ci_high"]
        ax.text(i, top + (ymax - ymin) * 0.025, fmt.format(m["estimate"]), ha="center", va="bottom",
                fontsize=FS_VAL, fontweight="bold", color=INK)
    ax.set_xticks(range(len(rows)), [r[0] for r in rows], fontsize=FS_AX, color=INK)
    ax.set_xlim(-0.6, len(rows) - 0.4)
    ax.set_ylim(ymin, ymax)
    clean_axes(ax)


# ---------------------------------------------------------------- 1. external reveal
def fig_external_reveal() -> None:
    """crop32 on BDNeuro as the copies are removed: 3,030 -> 733 -> 374; delivered system on the 374."""
    b = load("EXP-012-review-checks/results_b.json")["external_refiltered"]["fold_mean"]["crop32+MSP"]
    n_all = load("EXP-012-review-checks/results_b.json")["external_refiltered"]["per_fold"]["fold0"]["crop32+MSP"]
    c1 = load("EXP-022-ground-truth-corrections/results_c1.json")
    ind = load("EXP-014-averaging-baseline/results.json")["in_distribution"]["crop32|bal_acc"]["estimate"]
    r374 = c1["R374"]["fold_mean"]
    rows = [
        (f"{n_all['n_all']:,} images\n'clean' after\nfirst screen", b["all_clean"], WARN),
        (f"{n_all['n_kept']:,} images\nmirrored copies\nremoved", b["not_flagged"], WARN),
        (f"{c1['R374']['n']:,} images\nhidden copies\nremoved", r374["crop32|bal_acc"], TEAL),
    ]
    fig, ax = plt.subplots(figsize=(12, 6.75))
    fig.subplots_adjust(left=0.08, right=0.97, top=0.95, bottom=0.30)
    ymin, ymax = 0.5, 1.0
    for i, (_, v, col) in enumerate(rows):
        ax.bar(i, v - ymin, bottom=ymin, width=0.56, color=col, lw=0)
        ax.text(i, v - 0.012, f"{v:.3f}", ha="center", va="top", fontsize=FS_VAL + 4, fontweight="bold", color=BG)
    # delivered (averaged) system on the same 374 images, as a marker beside the last bar
    avg = r374["average|bal_acc"]
    ax.plot([2.34, 2.58], [avg, avg], color=INK, lw=4, solid_capstyle="butt")
    ax.text(2.63, avg, f"{avg:.3f}\ndelivered\nsystem", ha="left", va="center", fontsize=FS_NOTE + 1, color=INK, linespacing=1.1)
    # in-distribution reference (patient-disjoint Figshare test, same crop32 classifier)
    ax.axhline(ind, color=MUTED, lw=1.8, ls=(0, (5, 4)), zorder=0)
    ax.text(3.15, ind + 0.008, f"Figshare test (in distribution) {ind:.3f}", ha="right", va="bottom", fontsize=FS_NOTE, color=MUTED)
    ax.set_xticks(range(3), [r[0] for r in rows], fontsize=FS_AX, color=INK)
    ax.set_xlim(-0.6, 3.15)
    ax.set_ylim(ymin, ymax)
    ax.set_yticks([0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
    ax.tick_params(axis="y", labelcolor=MUTED)
    ax.set_ylabel("balanced accuracy", fontsize=FS_AX, color=MUTED)
    clean_axes(ax)
    footer(fig, "BDNeuro external test, crop-32 classifier, mean of 5 fold models. Red = set still contains Figshare copies.\n"
             "Axis starts at 0.5. Sources: EXP-012 results_b.json, EXP-022 results_c1.json, EXP-014 results.json.")
    save(fig, "fig_external_reveal")


# ---------------------------------------------------------------- 2. BDNeuro composition
def fig_bdneuro_copies() -> None:
    """One stacked bar of the 5,154 BDNeuro tumour images: copies vs excluded vs new to Figshare."""
    if BDNEURO_REPORT.exists():
        g = json.loads(BDNEURO_REPORT.read_text(encoding="utf-8"))
        total, direct, ambiguous = g["n_images"], g["corr_audit"]["groups"]["duplicate"], g["corr_audit"]["groups"]["ambiguous"]
    else:
        total, direct, ambiguous = MD_ONLY["bdneuro_total"], MD_ONLY["bdneuro_direct_copies"], MD_ONLY["bdneuro_ambiguous"]
    rb = load("EXP-012-review-checks/results_b.json")
    mirrored, mirrored_amb, patients = rb["counts"]["mirrored_duplicate"], rb["counts"]["mirrored_ambiguous"], rb["flagged_patients"]
    hidden = load("EXP-016-detector-validation/thresholds_repair.json")["removed_db_ids"]
    hidden = len(hidden) if isinstance(hidden, list) else int(hidden)
    new = load("EXP-022-ground-truth-corrections/results_c1.json")["R374"]["n"]
    excluded = ambiguous + mirrored_amb
    assert direct + mirrored + hidden + excluded + new == total, "BDNeuro parts do not add up"
    copies = direct + mirrored + hidden
    segs = [("direct\ncopies", direct, WARN, 1.0), ("mirrored\ncopies", mirrored, WARN, 0.78),
            ("hidden copies\n(found later)", hidden, WARN, 0.56), ("unclear,\nexcluded", excluded, MUTED, 0.55),
            ("not copies\nof Figshare", new, TEAL, 1.0)]
    x0, wfig = 0.04, 0.92
    fig = plt.figure(figsize=(12, 6.75))
    ax = fig.add_axes([x0, 0.42, wfig, 0.22])
    left, gap = 0, total * 0.003
    small_x = iter([0.62, 0.78, 0.935])  # label centres (fraction of the bar) for the three small segments
    for name, n, col, a in segs:
        ax.barh(0, n - gap, left=left, height=1, color=col, alpha=a, lw=0)
        mid = left + (n - gap) / 2
        if n / total > 0.2:
            ax.text(mid, 0.08, f"{n:,}", ha="center", va="bottom", fontsize=FS_VAL + 2, fontweight="bold", color=BG)
            ax.text(mid, -0.02, name.replace("\n", " "), ha="center", va="top", fontsize=FS_AX, color=BG)
        else:
            lx = next(small_x) * total
            ax.annotate(f"{n:,}\n{name}", xy=(mid, -0.5), xytext=(lx, -0.85), ha="center", va="top",
                        fontsize=FS_NOTE + 1, color=INK, linespacing=1.15, annotation_clip=False,
                        arrowprops=dict(arrowstyle="-", color=MUTED, lw=1.5, shrinkA=2, shrinkB=0))
        left += n
    ax.set_xlim(0, total)
    ax.set_ylim(-0.5, 0.5)
    ax.axis("off")
    # bracket over the copies
    by = 0.68
    ax.plot([0, copies - gap], [by, by], color=WARN, lw=3, clip_on=False)
    for x in (0, copies - gap):
        ax.plot([x, x], [by, by - 0.14], color=WARN, lw=3, clip_on=False)
    fig.text(x0, 0.80, f"{copies / total:.0%} are copies of Figshare", ha="left", va="bottom",
             fontsize=FS_VAL + 14, fontweight="bold", color=INK)
    fig.text(x0, 0.735, f"{copies:,} of {total:,} images, traced to at least {patients} of the 233 Figshare patients",
             ha="left", va="bottom", fontsize=FS_AX + 2, color=MUTED)
    footer(fig, "BDNeuro tumour images. Sources: EXP-009 (bdneuro report.json: direct, unclear), EXP-012 results_b.json\n"
             "(mirrored, patients), EXP-016 thresholds_repair.json (hidden), EXP-022 results_c1.json (374).")
    save(fig, "fig_bdneuro_copies")


# ---------------------------------------------------------------- 3. segmentation before / after
def fig_seg_before_after() -> None:
    """Dice on slices without fold leakage: semester-1 U-Net -> final ResNet-34 U-Net (EXP-022 C2)."""
    c2 = load("EXP-022-ground-truth-corrections/results_c2.json")["primary"]
    m = c2["metrics"]
    rows = [("Semester 1\nU-Net", m["exp002a|dice|nonleaky"], MUTED),
            ("Final ResNet-34\nU-Net (semester 2)", m["exp002c|dice|nonleaky"], TEAL)]
    fig, ax = plt.subplots(figsize=(12, 6.75))
    fig.subplots_adjust(left=0.10, right=0.97, top=0.95, bottom=0.27)
    vbars(ax, rows, 0.0, 1.0, width=0.5)
    ax.set_xlim(-0.7, 1.7)
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0], ["0", "0.25", "0.5", "0.75", "1"])
    ax.tick_params(axis="y", labelcolor=MUTED)
    ax.set_ylabel("Dice (overlap with expert)", fontsize=FS_AX, color=MUTED)
    fin = m["exp002c|dice|nonleaky"]
    ax.text(1, fin["ci_low"] - 0.05, f"[{fin['ci_low']:.3f}, {fin['ci_high']:.3f}]", ha="center", va="top",
            fontsize=FS_NOTE + 1, color=BG)
    all_old, all_new = m["exp002a|dice|all"]["estimate"], m["exp002c|dice|all"]["estimate"]
    footer(fig, f"Slices without fold leakage ({c2['n_leaky']} removed). On all slices: {all_old:.3f} → {all_new:.3f}. "
                "233 patients, patient-disjoint 5 folds; whiskers = 95 % bootstrap CI over patient groups. "
                "Source: EXP-022 results_c2.json.")
    save(fig, "fig_seg_before_after")


# ---------------------------------------------------------------- 4. classification before / after
def fig_cls_before_after() -> None:
    """Balanced accuracy: semester-1 CNN -> ResNet-18 full -> crop32 (pred masks) -> delivered average."""
    ci = load("EXP-003-classification/results.json")["ci"]["balanced_accuracy"]
    avg = load("EXP-014-averaging-baseline/results.json")["in_distribution"]["average|bal_acc"]
    rows = [("Semester 1\nCNN", ci["exp003a_simplecnn_old:gt"], MUTED),
            ("ResNet-18,\nfull image", ci["exp003_r18_full:gt"], MUTED),
            ("ResNet-18,\ncrop + 32 px", ci["exp003_r18_crop32:pred"], MUTED),
            ("Delivered\nsystem", avg, TEAL)]
    fig, ax = plt.subplots(figsize=(12, 6.75))
    fig.subplots_adjust(left=0.10, right=0.97, top=0.95, bottom=0.27)
    vbars(ax, rows, 0.5, 1.0)
    ax.set_yticks([0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
    ax.tick_params(axis="y", labelcolor=MUTED)
    ax.set_ylabel("balanced accuracy", fontsize=FS_AX, color=MUTED)
    footer(fig, f"Same 233 patients, patient-disjoint 5 folds; whiskers = 95 % patient-bootstrap CI. Delivered system "
             f"{avg['estimate']:.3f} [{avg['ci_low']:.3f}, {avg['ci_high']:.3f}].\nAxis starts at 0.5. "
             "Crop uses the predicted mask. Sources: EXP-003 results.json, EXP-014 results.json.")
    save(fig, "fig_cls_before_after")


# ---------------------------------------------------------------- 5. context margin
def fig_context_margin() -> None:
    """Balanced accuracy vs crop margin (GT masks), with the full image as a reference line."""
    ci = load("EXP-003-classification/results.json")["ci"]["balanced_accuracy"]
    keys = [("tumour\nonly", "exp003_r18_masked:gt"), ("crop\n0 px", "exp003_r18_crop0:gt"), ("crop\n+8 px", "exp003_r18_crop8:gt"),
            ("crop\n+16 px", "exp003_r18_crop16:gt"), ("crop\n+32 px", "exp003_r18_crop32:gt")]
    full = ci["exp003_r18_full:gt"]
    fig, ax = plt.subplots(figsize=(12, 6.75))
    fig.subplots_adjust(left=0.10, right=0.85, top=0.95, bottom=0.31)
    x = np.arange(len(keys))
    est = np.array([ci[k]["estimate"] for _, k in keys])
    lo = np.array([ci[k]["ci_low"] for _, k in keys])
    hi = np.array([ci[k]["ci_high"] for _, k in keys])
    ax.fill_between(x, lo, hi, color=TEAL, alpha=0.18, lw=0)
    ax.plot(x, est, color=TEAL, lw=3.5, zorder=3)
    ax.scatter(x, est, s=170, color=TEAL, edgecolor=BG, linewidth=2.5, zorder=4)
    for xi, e in zip(x, est):
        ax.text(xi, e + 0.012, f"{e:.3f}", ha="center", va="bottom", fontsize=FS_VAL - 2, fontweight="bold", color=INK)
    ax.axhline(full["estimate"], color=MUTED, lw=2, ls=(0, (5, 4)), zorder=1)
    ax.text(len(keys) - 0.55, full["estimate"], f"full image\n{full['estimate']:.3f}", ha="left", va="center",
            fontsize=FS_NOTE + 1, color=MUTED, clip_on=False)
    ax.set_xticks(x, [k[0] for k in keys], fontsize=FS_AX, color=INK)
    ax.set_xlim(-0.35, len(keys) - 0.65)
    ax.set_ylim(0.80, 1.0)
    ax.set_yticks([0.80, 0.85, 0.90, 0.95, 1.0])
    ax.tick_params(axis="y", labelcolor=MUTED)
    ax.set_ylabel("balanced accuracy", fontsize=FS_AX, color=MUTED)
    ax.set_xlabel("how much surrounding brain the classifier sees  →", fontsize=FS_AX, color=MUTED, labelpad=12)
    clean_axes(ax)
    footer(fig, "ResNet-18, expert (ground-truth) masks, 233 patients, 5 folds; band = 95 % patient-bootstrap CI. "
             "Axis starts at 0.8. Source: EXP-003 results.json.")
    save(fig, "fig_context_margin")


# ---------------------------------------------------------------- 6. referral
def fig_referral() -> None:
    """Per-class conformal referral (M1), averaged system, in distribution: alpha 0.05 vs 0.10."""
    d = load("EXP-020-conditional-conformal/results.json")["in_distribution"]
    vals = {}
    for a in ("a0.05", "a0.1"):
        ref = d[f"main|average|{a}|M1|referral"]
        acc = d[f"main|average|{a}|M1|acc_answered"]["estimate"]
        vals[a] = {"ref": ref, "wrong": (1 - ref["estimate"]) * (1 - acc)}  # wrong answers = answered and wrong
    fig, axes = plt.subplots(1, 2, figsize=(12, 6.75))
    fig.subplots_adjust(left=0.05, right=0.97, top=0.84, bottom=0.25, wspace=0.35)
    labels = ["α 0.05", "α 0.10\n(demo default)"]
    for ax, key, title in [(axes[0], "ref", "sent to a radiologist"), (axes[1], "wrong", "wrong answers given")]:
        for i, a in enumerate(("a0.05", "a0.1")):
            v = vals[a][key]
            est = v["estimate"] if isinstance(v, dict) else v
            col = TEAL if a == "a0.1" else MUTED
            ax.bar(i, est * 100, width=0.6, color=col, lw=0)
            top = est * 100
            if isinstance(v, dict):
                ci_line(ax, i, v["ci_low"] * 100, v["ci_high"] * 100)
                top = v["ci_high"] * 100
            ax.text(i, top + 0.35, f"{est * 100:.1f} %", ha="center", va="bottom", fontsize=FS_VAL + 2, fontweight="bold", color=INK)
        ax.set_xticks([0, 1], labels, fontsize=FS_AX, color=INK)
        ax.set_xlim(-0.6, 1.6)
        ax.set_ylim(0, 13)
        ax.set_yticks([])
        clean_axes(ax)
        ax.set_title(title, fontsize=FS_AX + 4, color=INK, pad=18, loc="center")
    footer(fig, "Per-class conformal referral, delivered system, 3,064 slices, 5 folds; whiskers = 95 % patient-bootstrap CI.\n"
             "Wrong answers = (1 − referred) × (1 − accuracy on answered slices); no CI stored. Source: EXP-020 results.json.")
    save(fig, "fig_referral")


def wilson(acc: float, n: int, z: float = 1.96) -> tuple[float, float]:
    """95 % Wilson interval for a proportion (as used in EXP-000.md)."""
    centre = (acc + z * z / (2 * n)) / (1 + z * z / n)
    half = z * np.sqrt(acc * (1 - acc) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return centre - half, centre + half


# ---------------------------------------------------------------- 7. semester-1 audit
def fig_semester1_audit() -> None:
    """Semester-1 accuracy on test images that were in training vs on clean ones (EXP-000)."""
    c = load("EXP-000-semester1-checkpoint-eval/results.json")["classification"]
    groups = [("Full-image classifier", "full"), ("Tumour-region classifier", "roi_pred")]
    fig, ax = plt.subplots(figsize=(12, 6.75))
    fig.subplots_adjust(left=0.05, right=0.97, top=0.90, bottom=0.34)
    w = 0.36
    for gi, (gname, key) in enumerate(groups):
        for j, (split, col, nm) in enumerate([("leaked60", WARN, "seen in training"), ("clean50", TEAL, "clean")]):
            r = c[f"{key}/test/{split}"]
            x = gi + (j - 0.5) * (w + 0.04)
            ax.bar(x, r["accuracy"] * 100, width=w, color=col, lw=0)
            lo, hi = wilson(r["accuracy"], r["n"])
            ci_line(ax, x, lo * 100, hi * 100)
            ax.text(x, hi * 100 + 2, f"{r['accuracy'] * 100:.0f} %", ha="center", va="bottom",
                    fontsize=FS_VAL + 2, fontweight="bold", color=INK)
            ax.text(x, -4, f"{nm}\n(n = {r['n']})", ha="center", va="top", fontsize=FS_NOTE, color=INK, linespacing=1.15)
        ax.text(gi, -21, gname, ha="center", va="top", fontsize=FS_AX + 1, color=INK, fontweight="bold", linespacing=1.15)
    ax.set_xlim(-0.6, 1.6)
    ax.set_ylim(0, 118)
    ax.set_xticks([])
    ax.set_yticks([])
    clean_axes(ax)
    footer(fig, "Semester-1 checkpoints on the semester-1 test folder (110 images: 60 were also training images, 50 were not).\n"
             "Tumour-region classifier = semester-1 CNN on the region cut out by the semester-1 U-Net mask. Plain accuracy; whiskers = 95 % Wilson CI. Source: EXP-000 results.json.")
    save(fig, "fig_semester1_audit")


# ---------------------------------------------------------------- 8. MRI examples
def fig_mri_examples() -> None:
    """Three slices (glioma / meningioma / pituitary) with the expert outline in teal."""
    picks = [("Glioma", "fold3_row739_glioma_crop.png"), ("Meningioma", "fold3_row9_meningioma_crop.png"),
             ("Pituitary", "fold3_row954_pituitary_crop.png")]
    teal_bgr = tuple(int(TEAL[i:i + 2], 16) for i in (5, 3, 1))
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.9))
    fig.subplots_adjust(left=0.01, right=0.99, top=0.99, bottom=0.12, wspace=0.04)
    for ax, (name, f) in zip(axes, picks):
        img = cv2.imread(str(EXAMPLES / f), cv2.IMREAD_GRAYSCALE)
        mask = cv2.imread(str(EXAMPLES / "masks" / f), cv2.IMREAD_GRAYSCALE)
        up = 4  # upsample so the outline is smooth at slide size
        img = cv2.resize(img, None, fx=up, fy=up, interpolation=cv2.INTER_CUBIC)
        mask = cv2.resize((mask > 127).astype(np.uint8), None, fx=up, fy=up, interpolation=cv2.INTER_NEAREST)
        rgb = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(rgb, cnts, -1, teal_bgr, 5, lineType=cv2.LINE_AA)
        ax.imshow(cv2.cvtColor(rgb, cv2.COLOR_BGR2RGB))
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_visible(False)
        ax.set_xlabel(name, fontsize=FS_AX + 4, color=INK, labelpad=10)
    save(fig, "fig_mri_examples")


if __name__ == "__main__":
    fig_external_reveal()
    fig_bdneuro_copies()
    fig_seg_before_after()
    fig_cls_before_after()
    fig_context_margin()
    fig_referral()
    fig_semester1_audit()
    fig_mri_examples()
