"""Thesis versions of the Chapter 5 result plots (v0.4 figure review).

Redraws, from stored results only (no retraining, no new GPU inference):
* fig_mask_quality   EXP-004 controlled degradation + real predicted masks (2 x 3 grid)
* fig_risk_coverage  clean test risk-coverage curves, incl. the averaged final system (ADR-0011)
* fig_severity       balanced accuracy vs corruption severity for full / crop / router / average
* fig_attribution    EXP-010 Grad-CAM attribution shares
Outputs: images/<name>.png and .pdf (300 dpi).

Usage:
    .venv/Scripts/python scripts/make_thesis_result_figures.py
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from mediscan import policy_eval as pe
from mediscan.corrupt import KINDS
from mediscan.metrics import cls as clsm

OUT = Path("images")
EXP = Path("project-log/experiments")
BLUE, ORANGE, GREY, GREEN, YELLOW = "#2a78d6", "#eb6834", "#6b6a65", "#1baf7a", "#eda100"
INK, INK2, RULE = "#1f1e1c", "#55534e", "#d9d7d2"
RAMP = ["#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"]
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.edgecolor": RULE, "axes.labelcolor": INK2,
                     "xtick.color": INK2, "ytick.color": INK2, "text.color": INK})


def save(fig, name):
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"{name}.{ext}", dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("wrote", OUT / f"{name}.png")


def tidy(ax):
    ax.grid(alpha=0.25, lw=0.5)
    ax.spines[["top", "right"]].set_visible(False)


# ---------------------------------------------------------------- mask quality
def fig_mask_quality():
    d = EXP / "EXP-004-mask-quality"
    A = pd.read_csv(d / "controlled.csv")
    B = pd.read_csv(d / "predicted_by_dice.csv")
    full = json.loads((d / "results.json").read_text())["full_reference"]
    views = ["exp003_r18_masked", "exp003_r18_crop0", "exp003_r18_crop8", "exp003_r18_crop16", "exp003_r18_crop32"]
    label = {"exp003_r18_masked": "tumor region only", "exp003_r18_crop0": "crop 0 px", "exp003_r18_crop8": "crop 8 px",
             "exp003_r18_crop16": "crop 16 px", "exp003_r18_crop32": "crop 32 px"}
    kinds = [("erode", "eroded"), ("dilate", "dilated"), ("shift", "shifted"), ("blob", "false blob added")]
    fig, axes = plt.subplots(2, 3, figsize=(8.6, 6.4), sharey=True)
    for ax, (k, name) in zip(axes.flat[:4], kinds):
        ax.axhspan(full["ci_low"], full["ci_high"], color=GREY, alpha=0.12, lw=0)
        ax.axhline(full["estimate"], color=GREY, lw=1.6, ls="--", label="full image (no mask)")
        for col, v in zip(RAMP, views):
            s = A[(A.view == v) & ((A.kind == k) | (A.kind == "none"))].sort_values("achieved_dice_mean")
            ax.plot(s.achieved_dice_mean, s.bal_acc_estimate, "-o", color=col, lw=1.6, ms=4, label=label[v])
        ax.set_title(f"Ground-truth mask\n{name}", fontsize=10.5)
        ax.set_xlabel("Dice of degraded mask")
        ax.invert_xaxis()
        tidy(ax)
    ax = axes.flat[4]
    bins = [0.0, 0.3, 0.5, 0.7, 0.85, 1.0]
    centers = [(a + b) / 2 for a, b in zip(bins[:-1], bins[1:])]
    for col, v in zip(RAMP, views):
        ax.plot(centers, B[B.view == v].bal_acc_view_estimate, "-o", color=col, lw=1.6, ms=4, label=label[v])
    ax.plot(centers, B[B.view == views[0]].bal_acc_full, "--o", color=GREY, lw=1.6, ms=4, label="full image (no mask)")
    ax.set_title("Real predicted masks,\nby Dice bin", fontsize=10.5)
    ax.set_xlabel("Dice of predicted mask\n(bin center)")
    ax.invert_xaxis()
    tidy(ax)
    for a in axes[:, 0]:
        a.set_ylabel("balanced accuracy")
    leg = axes.flat[5]
    leg.axis("off")
    h, l = axes.flat[0].get_legend_handles_labels()
    leg.legend(h, l, loc="center", frameon=False, fontsize=10, title="Classifier input", title_fontsize=10.5)
    fig.tight_layout()
    save(fig, "fig_mask_quality")


# ---------------------------------------------------------------- shared policy data
def load_params():
    score = json.loads((EXP / "EXP-006-router/results.json").read_text(encoding="utf-8"))["score"]
    frames = {k: pe.load_fold_frames(k, Path("runs"), [score.split(":")[0]]) for k in range(5)}
    return score, frames, {k: pe.fit_params(frames[k]["val"], score) for k in range(5)}


def risk_curve(conf, ok, covs):
    o = np.argsort(-conf)
    okc = ok[o]
    return [1 - okc[: max(1, int(round(c * len(ok))))].mean() for c in covs]


def fig_risk_coverage(frames, params):
    te = pd.concat([pe.apply_params(params[k], frames[k]["test"]) for k in range(5)], ignore_index=True)
    y = te.y.to_numpy()
    pol = pe.policies(te)
    pol["average"] = (te.pred_average.to_numpy(), te.conf_average.to_numpy())
    show = [("full+MSP", "full image", GREY, "-"), ("crop32+MSP", "crop (32 px)", BLUE, "-"), ("router", "router", ORANGE, "-"),
            ("router+combined", "router + combined ranking", ORANGE, ":"), ("average", "average (final system)", GREEN, "-"),
            ("oracle-router", "oracle router (uses labels)", INK2, "--")]
    covs = np.linspace(0.5, 1.0, 101)
    fig, ax = plt.subplots(figsize=(6.6, 4.3))
    for key, name, col, ls in show:
        pred, conf = pol[key]
        ax.plot(covs, risk_curve(conf, pred == y, covs), ls, color=col, lw=2, label=name)
    ax.set_xlabel("coverage (fraction of slices answered)")
    ax.set_ylabel("error rate on answered slices (risk)")
    ax.legend(frameon=False, fontsize=9.5)
    tidy(ax)
    save(fig, "fig_risk_coverage")


def fig_severity(params):
    pols = [("full", "Full image"), ("crop32", "Crop (32 px)"), ("router", "Router"), ("average", "Average (final system)")]
    kcol = {"noise": BLUE, "blur": ORANGE, "gamma": GREEN, "bias": YELLOW}
    kname = {"noise": "noise", "blur": "blur", "gamma": "gamma", "bias": "bias field"}
    clean = pd.concat([pe.apply_params(params[k], pd.read_csv(Path("runs/exp008_shift") / f"clean_s0_fold{k}.csv")) for k in range(5)])
    res = {p: {} for p, _ in pols}
    base = {p: clsm.balanced_accuracy_c(clsm.confusion(clean.y.to_numpy(), clean[f"pred_{p}"].to_numpy())) for p, _ in pols}
    for kind in KINDS:
        for p, _ in pols:
            res[p][kind] = [base[p]]
        for s in (1, 2, 3):
            d = pd.concat([pe.apply_params(params[k], pd.read_csv(Path("runs/exp008_shift") / f"{kind}_s{s}_fold{k}.csv")) for k in range(5)])
            for p, _ in pols:
                res[p][kind].append(clsm.balanced_accuracy_c(clsm.confusion(d.y.to_numpy(), d[f"pred_{p}"].to_numpy())))
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 6.0), sharey=True, sharex=True)
    for ax, (p, title) in zip(axes.flat, pols):
        for kind in KINDS:
            ax.plot([0, 1, 2, 3], res[p][kind], "-o", color=kcol[kind], lw=2, ms=5, label=kname[kind])
        ax.set_title(title, fontsize=11)
        ax.set_xticks([0, 1, 2, 3], ["clean", "1", "2", "3"])
        tidy(ax)
    for a in axes[:, 0]:
        a.set_ylabel("balanced accuracy")
    for a in axes[1]:
        a.set_xlabel("severity")
    axes[0, 0].legend(frameon=False, fontsize=9.5, loc="lower left")
    fig.tight_layout()
    save(fig, "fig_severity")


# ---------------------------------------------------------------- attribution
def fig_attribution():
    r = json.loads((EXP / "EXP-010-xai-diagnostic/results.json").read_text())["A_descriptive"]
    n = {"crop32": {"correct": 3064 - r["crop32"]["n_wrong"], "wrong": r["crop32"]["n_wrong"]},
         "full": {"correct": 3064 - r["full"]["n_wrong"], "wrong": r["full"]["n_wrong"]}}
    rows = [(v, g) for v in ("crop32", "full") for g in ("correct", "wrong")]
    cols = {"in": BLUE, "ring": YELLOW, "out": "#b9b7b2"}
    names = {"in": "inside tumor", "ring": "16 px border", "out": "elsewhere"}
    fig, ax = plt.subplots(figsize=(7.0, 3.0))
    for i, (v, g) in enumerate(rows):
        left = 0.0
        for part in ("in", "ring", "out"):
            w = r[v][g][part]
            ax.barh(i, w, left=left, color=cols[part], edgecolor="white", height=0.66, label=names[part] if i == 0 else None)
            if w >= 0.08:
                ax.text(left + w / 2, i, f"{w:.2f}", ha="center", va="center", fontsize=9.5, color="white" if part != "out" else INK)
            else:
                ax.text(left + w + 0.005, i - 0.42, f"{w:.2f}", ha="left", va="center", fontsize=9, color=INK)
            left += w
    ax.set_yticks(range(len(rows)), [f"{'crop 32 px' if v == 'crop32' else 'full image'} · {g} (n = {n[v][g]:,})" for v, g in rows])
    ax.invert_yaxis()
    ax.set_xlim(0, 1)
    ax.set_xlabel("share of Grad-CAM attribution")
    ax.legend(ncol=3, frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.0), fontsize=9.5)
    ax.spines[["top", "right"]].set_visible(False)
    save(fig, "fig_attribution")


if __name__ == "__main__":
    fig_mask_quality()
    fig_attribution()
    _, frames, params = load_params()
    fig_risk_coverage(frames, params)
    fig_severity(params)
