"""Thesis figures from the real demo code path (FoldModels + demo.analyse, fold-3 weights).

* fig_demo_cases     (Figure 4.3) demo output on two example slices: mask, uncertainty, crop, decision text
* fig_router_examples (Figure 3.2) what the router would give the classifier: u > tau -> full image,
                      u <= tau -> 32 px context crop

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

DEMO_EXAMPLES = ["fold3_row8_meningioma_referred.png", "fold3_row954_pituitary_crop.png"]
ROUTER_EXAMPLES = ["fold3_row185_meningioma_full.png", "fold3_row954_pituitary_crop.png"]


def save(fig: plt.Figure, name: str) -> None:
    for ext in ("png", "pdf"):
        fig.savefig(f"images/{name}.{ext}", dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"wrote images/{name}.png")


def clean(ax) -> None:
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(False)


def demo_cases(models, params) -> None:
    """Printed 16 cm wide: the figure is 9 in wide, so 12.5 pt text prints at about 9 pt."""
    fig, axes = plt.subplots(len(DEMO_EXAMPLES), 4, figsize=(9.0, 2.35 * len(DEMO_EXAMPLES)),
                             gridspec_kw={"width_ratios": [1, 1, 1, 1.45], "wspace": 0.04, "hspace": 0.08})
    for r, name in enumerate(DEMO_EXAMPLES):
        x = cv2.imread(str(Path("app/examples") / name), cv2.IMREAD_GRAYSCALE)
        res = analyse(x, models, params, 0.1, rule="M1")
        panels = [overlay_mask(x, res.mask), overlay_uncertainty(x, res.uncertainty), crop_box_view(x, res.mask)]
        for c, (img, t) in enumerate(zip(panels, ["Predicted mask", "Segmentation\nuncertainty", "Context crop"])):
            ax = axes[r, c]
            ax.imshow(img, cmap="gray")
            clean(ax)
            if r == 0:
                ax.set_title(t, fontsize=12.5)
        pa = res.probs["average"]
        decision = "REFER" if res.refer else f"report {CLASS_NAMES[res.pred]}"
        cset = "{" + ", ".join(CLASS_NAMES[c] for c in res.conformal_set) + "}" if res.conformal_set else "empty set"
        txt = (f"True class: {name.split('_')[2]}\nAveraged probabilities:\n"
               + "\n".join(f"  {CLASS_NAMES[c]} {pa[c]:.2f}" for c in range(3))
               + f"\nSet (per-class, α = 0.1): {cset}\nDecision: {decision}\nu = {res.u:.3f}")
        ax = axes[r, 3]
        ax.axis("off")
        ax.text(0.06, 0.5, txt, va="center", fontsize=12.5, linespacing=1.25)
    save(fig, "fig_demo_cases")


def router_examples(models, params) -> None:
    fig, axes = plt.subplots(2, 3, figsize=(7.2, 5.0), gridspec_kw={"wspace": 0.03, "hspace": 0.04})
    for r, name in enumerate(ROUTER_EXAMPLES):
        x = cv2.imread(str(Path("app/examples") / name), cv2.IMREAD_GRAYSCALE)
        res = analyse(x, models, params, 0.1, rule="M1")
        print(name, "u =", round(res.u, 4), "tau =", round(res.tau1, 4), "crop" if res.used_crop else "full")
        expected_crop = r == 1
        assert res.used_crop == expected_crop, f"{name}: row label would be wrong"
        view = crop_box_view(x, res.mask) if res.used_crop else np.repeat(x[..., None], 3, axis=2)
        for c, img in enumerate([overlay_mask(x, res.mask), overlay_uncertainty(x, res.uncertainty), view]):
            ax = axes[r, c]
            ax.imshow(img, cmap="gray")
            clean(ax)
            if r == 0:
                ax.set_title(["Predicted mask", "U-Net disagreement", "Classifier input"][c], fontsize=12)
        axes[r, 0].set_ylabel("u > τ: full image" if r == 0 else "u ≤ τ: 32-px crop", fontsize=12)
    save(fig, "fig_router_examples")


def main() -> None:
    params = load_params(Path("app/params_fold3.json"))
    models = FoldModels(3, Path("runs"), [params["score"].split(":")[0]], params["ensemble_runs"], views=("crop32", "full"))
    router_examples(models, params)
    demo_cases(models, params)


if __name__ == "__main__":
    main()
