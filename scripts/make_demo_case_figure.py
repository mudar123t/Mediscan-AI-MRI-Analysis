"""Thesis figure of the demo output on the provided example slices (ADR-0011 averaged policy).

Runs the real demo code path (FoldModels + demo.analyse) on two example slices of test fold 3 and
draws: predicted mask, ensemble uncertainty, context crop, and the decision text.

Usage (needs the fold-3 weights in runs/ and app/params_fold3.json):
    .venv/Scripts/python scripts/make_demo_case_figure.py
"""

from __future__ import annotations

from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np

from mediscan.demo import CLASS_NAMES, analyse, crop_box_view, load_params, overlay_mask, overlay_uncertainty
from mediscan.pipeline import FoldModels

EXAMPLES = ["fold3_row8_meningioma_referred.png", "fold3_row954_pituitary_crop.png"]


def main() -> None:
    params = load_params(Path("app/params_fold3.json"))
    models = FoldModels(3, Path("runs"), [params["score"].split(":")[0]], params["ensemble_runs"], views=("crop32", "full"))
    fig, axes = plt.subplots(len(EXAMPLES), 4, figsize=(12, 3.3 * len(EXAMPLES)),
                             gridspec_kw={"width_ratios": [1, 1, 1, 1.35]})
    for r, name in enumerate(EXAMPLES):
        x = cv2.imread(str(Path("app/examples") / name), cv2.IMREAD_GRAYSCALE)
        res = analyse(x, models, params, 0.1)
        panels = [overlay_mask(x, res.mask), overlay_uncertainty(x, res.uncertainty), crop_box_view(x, res.mask)]
        titles = ["Predicted mask", "Segmentation uncertainty", "Context crop"]
        for c, (img, t) in enumerate(zip(panels, titles)):
            ax = axes[r, c]
            ax.imshow(img, cmap="gray")
            ax.set_xticks([])
            ax.set_yticks([])
            if r == 0:
                ax.set_title(t, fontsize=11)
        true = name.split("_")[2]
        pa = res.probs["average"]
        decision = "REFER to a radiologist" if res.refer else f"report: {CLASS_NAMES[res.pred]}"
        cset = ", ".join(CLASS_NAMES[c] for c in res.conformal_set) or "empty"
        txt = (f"True class: {true}\n\nAveraged probabilities\n"
               + "\n".join(f"  {CLASS_NAMES[c]}: {pa[c]:.2f}" for c in range(3))
               + f"\n\nConformal set (α = 0.1): {{{cset}}}\nDecision: {decision}\n\nMask-quality score u = {res.u:.3f}")
        ax = axes[r, 3]
        ax.axis("off")
        ax.text(0.02, 0.95, txt, va="top", fontsize=10.5, family="DejaVu Sans")
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(f"images/fig_demo_cases.{ext}", dpi=300, bbox_inches="tight", facecolor="white")
    print("wrote images/fig_demo_cases.png")


if __name__ == "__main__":
    main()
