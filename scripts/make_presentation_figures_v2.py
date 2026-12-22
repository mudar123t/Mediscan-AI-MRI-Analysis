"""Two figures for deck v2 (presentation/build/build_deck_v2.js). Nothing here computes a result.

1. ``presentation/figures/fig_duplicate_ids_v2.png``: one image pair per EXP-022 subject group, read from
   ``project-log/experiments/EXP-023-duplicate-id-review/figure_pairs.csv`` (written by
   ``scripts/exp023_id_review.py figure``). Pairs flagged ``weak`` (MR040240B | MR040240D) are left out, so
   group 5 is not shown. For a group with several pairs (group 4) the pair with the most SIFT inliers is shown.
   The original ``fig_duplicate_ids.png`` is not touched.
2. ``presentation/figures/fig_mirrored_pair.png``: one BDNeuro image and the Figshare slice it mirrors, from
   ``project-log/experiments/EXP-012-review-checks/mirrored_flags.csv`` (BDNeuro row 2970 = Figshare row 689
   flipped left-right, correlation 0.99994) and the pHash distance stored in
   ``data/processed/bdneuro_256/metadata.csv`` (``phash_min_dist_figshare``).

Usage (repository root):
    .venv/Scripts/python scripts/make_presentation_figures_v2.py
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

FIG_NPY = Path("data/processed/figshare_256/images.npy")
BDN_NPY = Path("data/processed/bdneuro_256/images.npy")
BDN_META = Path("data/processed/bdneuro_256/metadata.csv")
PAIRS = Path("project-log/experiments/EXP-023-duplicate-id-review/figure_pairs.csv")
MIRRORED = Path("project-log/experiments/EXP-012-review-checks/mirrored_flags.csv")
OUT = Path("presentation/figures")
BG, FG, GREY, ACCENT, RED = "#0B0F14", "#E6EDF3", "#7D8590", "#00C2A8", "#FF6B6B"
MIRROR_EXT_ROW = 2970  # chosen by eye from 12 random meningioma left-right copies with pHash distance 12


def fig_duplicate_ids() -> None:
    fig_imgs = np.load(FIG_NPY, mmap_mode="r")
    df = pd.read_csv(PAIRS)
    df = df[~df.weak].sort_values(["group", "inliers"], ascending=[True, False]).groupby("group").head(1)
    assert len(df) == 6 and 5 not in set(df.group), df
    fig, axes = plt.subplots(2, 6, figsize=(12, 4.9), facecolor=BG)
    for k, (_, x) in enumerate(df.iterrows()):
        r, c0 = divmod(k, 3)
        for j, (row, pid, fold) in enumerate(((x.row_a, x.pid_a, x.fold_a), (x.row_b, x.pid_b, x.fold_b))):
            ax = axes[r, 2 * c0 + j]
            ax.imshow(fig_imgs[int(row)], cmap="gray", vmin=0, vmax=255)
            ax.set_xticks([]), ax.set_yticks([])
            for s in ax.spines.values():
                s.set_color(ACCENT)
                s.set_linewidth(1.2)
            ax.set_title(f"ID {pid}\nfold {fold}", color=FG, fontsize=13, pad=4, linespacing=1.1)
    fig.subplots_adjust(left=0.01, right=0.99, top=0.88, bottom=0.02, wspace=0.08, hspace=0.34)
    # thin separators between the three pair columns
    for xs in (1 / 3, 2 / 3):
        fig.add_artist(plt.Line2D([xs, xs], [0.04, 0.96], color="#30363D", lw=1.5))
    out = OUT / "fig_duplicate_ids_v2.png"
    fig.savefig(out, dpi=200, facecolor=BG)
    plt.close(fig)
    print(df[["group", "pid_pair", "fold_a", "fold_b", "inliers", "ncc"]].to_string(index=False))
    print("->", out)


def fig_mirrored_pair() -> None:
    fig_imgs = np.load(FIG_NPY, mmap_mode="r")
    bdn = np.load(BDN_NPY, mmap_mode="r")
    m = pd.read_csv(MIRRORED)
    r = m[m.ext_row == MIRROR_EXT_ROW].iloc[0]
    ph = int(pd.read_csv(BDN_META).phash_min_dist_figshare.iloc[MIRROR_EXT_ROW])
    assert r["transform"] == "flip_lr", r
    fig, axes = plt.subplots(1, 2, figsize=(8, 4.3), facecolor=BG)
    for ax, im, t in ((axes[0], fig_imgs[int(r.fig_row)], "Figshare slice (training data)"),
                      (axes[1], bdn[MIRROR_EXT_ROW], "BDNeuro image (\"external\")")):
        ax.imshow(im, cmap="gray", vmin=0, vmax=255)
        ax.set_xticks([]), ax.set_yticks([])
        for s in ax.spines.values():
            s.set_color("#30363D")
        ax.set_title(t, color=FG, fontsize=17, pad=6)
    fig.subplots_adjust(left=0.01, right=0.99, top=0.9, bottom=0.02, wspace=0.06)
    out = OUT / "fig_mirrored_pair.png"
    fig.savefig(out, dpi=200, facecolor=BG)
    plt.close(fig)
    print(f"BDNeuro row {MIRROR_EXT_ROW} = Figshare row {int(r.fig_row)} ({r.fig_pid}, {r.fig_label}), "
          f"{r['transform']}, corr {r['corr']:.5f}, pHash distance {ph}")
    print("->", out)


if __name__ == "__main__":
    fig_duplicate_ids()
    fig_mirrored_pair()
