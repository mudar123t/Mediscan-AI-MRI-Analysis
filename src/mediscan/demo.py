"""Demo logic: one uploaded slice -> mask, uncertainty, mask-quality note, class, referral.

Pure functions around ``mediscan.pipeline.FoldModels`` so the Gradio app stays thin.
The policy parameters (temperatures, tau1, conformal thresholds) are the EXP-006
frozen-protocol values of one fold, fitted on that fold's validation data and exported by
``scripts/export_demo_params.py``. Research prototype, not a medical device.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from mediscan.data.figshare import normalize_intensity, to_uint8
from mediscan.metrics.cls import softmax

CLASS_NAMES = ("meningioma", "glioma", "pituitary")


def preprocess_upload(img: np.ndarray, size: int = 256, low_pct: float = 0.5, high_pct: float = 99.5) -> np.ndarray:
    """Any greyscale/RGB(A) image -> uint8 (size, size), exactly as the data pipeline (EXP-001, BDNeuro)."""
    img = np.asarray(img)
    if img.ndim == 3:
        if img.shape[2] == 4:
            img = cv2.cvtColor(img, cv2.COLOR_RGBA2GRAY)
        elif img.shape[2] == 3:
            img = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
        else:
            img = img[..., 0]
    h, w = img.shape
    x = normalize_intensity(img, low_pct, high_pct)
    if (h, w) != (size, size):
        x = cv2.resize(x, (size, size), interpolation=cv2.INTER_AREA if max(h, w) > size else cv2.INTER_LINEAR)
    return to_uint8(x)


def load_params(path: Path) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


@dataclass
class DemoResult:
    image: np.ndarray                 # uint8 (H, W), preprocessed input
    mask: np.ndarray                  # uint8 (H, W) reference mask (0.5 + largest component)
    uncertainty: np.ndarray           # float (H, W) entropy (bits) of the ensemble-mean probability
    u: float                          # image-level score (frozen EXP-006 score); NaN-filled
    tau1: float
    used_crop: bool
    probs: dict[str, np.ndarray]      # calibrated class probabilities per view, and "average"
    pred: int
    confidence: float
    conformal_set: list[int]
    answer: int | None                # the single class of a one-class set (the system's answer), else None
    alpha: float
    refer: bool
    reason_route: str
    reason_refer: str
    extra: dict[str, Any] = field(default_factory=dict)


def _entropy_bits(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return -(p * np.log2(p) + (1 - p) * np.log2(1 - p))


RULES = {"M1": "per-class", "M0": "standard"}


def thresholds(params: dict[str, Any], alpha: float, rule: str = "M1") -> np.ndarray:
    """Conformal thresholds (one per class) of the averaged system for ``rule`` and ``alpha``.

    M0 (standard, marginal LAC; thesis Ch. 5) uses one threshold for all classes; M1 (class-conditional,
    EXP-020, ADR-0013) uses one threshold per class.
    """
    if rule == "M0":
        return np.full(3, float(params["q"][f"average@{alpha}"]))
    if rule == "M1":
        return np.asarray(params["q_m1"][str(alpha)], dtype=float)
    raise ValueError(f"unknown referral rule {rule!r}")


def decide(rec: dict, params: dict[str, Any], alpha: float, rule: str = "M1") -> dict[str, Any]:
    """Final decision for one record of ``FoldModels.infer`` (ADR-0011, ADR-0013).

    The prediction averages the calibrated probabilities of the crop32 and full-image classifiers;
    the conformal referral uses the averaged probabilities and the thresholds of ``rule``. The
    mask-quality score u and the router's choice (u <= tau1 -> crop) are reported as information only.
    """
    score = params["score"]
    u_raw = rec.get(score, float("nan"))
    u = float(params["fill"]) if u_raw is None or not np.isfinite(u_raw) else float(u_raw)
    tau1 = float(params["tau1"])
    probs = {}
    for v in ("crop32", "full"):
        lg = np.array([rec[f"l_{v}_{c}"] for c in range(3)], dtype=float)
        probs[v] = softmax(lg[None] / float(params["temps"][v]))[0]
    probs["average"] = 0.5 * (probs["crop32"] + probs["full"])
    used_crop = bool(u <= tau1)
    q = thresholds(params, alpha, rule)
    cset = [int(c) for c in np.flatnonzero(1.0 - probs["average"] <= q)]
    pred = int(np.argmax(probs["average"]))
    quality = "trusted" if used_crop else "doubtful"
    route = (f"Mask-quality score u = {u:.3f} (threshold {tau1:.3f}): the mask looks {quality}. "
             "The prediction averages the 32 px context-crop and full-image classifiers.")
    if rec.get("pred_area", 1) == 0:
        route = "The segmenter found no tumor region, so the crop classifier also sees the full image. " + route
    how = f"{RULES[rule]} calibration, α = {alpha}"
    answer = cset[0] if len(cset) == 1 else None
    if answer is not None and answer != pred:
        # Possible with per-class thresholds only: the single class that passes its own threshold is the
        # answer, as in the EXP-020 evaluation (an answered slice is scored by its one-class set).
        refer, why = False, (f"Only {CLASS_NAMES[answer]} passes its own threshold ({how}), although "
                             f"{CLASS_NAMES[pred]} has the highest probability: the answer is "
                             f"{CLASS_NAMES[answer]}, no referral.")
    elif answer is not None:
        refer, why = False, f"Only one class is plausible ({CLASS_NAMES[answer]}; {how}): no referral."
    elif len(cset) == 0:
        refer, why = True, f"No class is plausible enough ({how}): an atypical case, refer to a radiologist."
    else:
        names = " / ".join(CLASS_NAMES[c] for c in cset)
        refer, why = True, f"More than one class is plausible ({names}; {how}): refer to a radiologist."
    return {"u": u, "tau1": tau1, "used_crop": used_crop, "probs": probs, "pred": pred,
            "confidence": float(probs["average"][pred]), "conformal_set": cset, "answer": answer, "refer": refer,
            "reason_route": route, "reason_refer": why}


def analyse(image_u8: np.ndarray, models: Any, params: dict[str, Any], alpha: float = 0.05,
            rule: str = "M1") -> DemoResult:
    """Run the pipeline on one preprocessed uint8 (256, 256) slice."""
    recs, arrays = models.infer(image_u8[None])
    d = decide(recs[0], params, alpha, rule)
    method = params["score"].split(":")[0]
    samples = arrays.get(f"samples_{method}", arrays["samples_det"])[:, 0]
    unc = _entropy_bits(samples.mean(0))
    return DemoResult(image=image_u8, mask=arrays["ref"][0].astype(np.uint8), uncertainty=unc, alpha=alpha,
                      extra={"record": recs[0]}, **{k: d[k] for k in ("u", "tau1", "used_crop", "probs", "pred",
                                                                      "confidence", "conformal_set", "answer", "refer",
                                                                      "reason_route", "reason_refer")})


def overlay_mask(image_u8: np.ndarray, mask: np.ndarray, color: tuple[int, int, int] = (42, 120, 214)) -> np.ndarray:
    """RGB image with a 2 px mask contour and a light fill."""
    rgb = cv2.cvtColor(image_u8, cv2.COLOR_GRAY2RGB)
    if mask.any():
        fill = rgb.copy()
        fill[mask > 0] = color
        rgb = cv2.addWeighted(fill, 0.25, rgb, 0.75, 0)
        contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(rgb, contours, -1, color, 2)
    return rgb


def overlay_compare(image_u8: np.ndarray, pred: np.ndarray, expert: np.ndarray,
                    pred_color: tuple[int, int, int] = (42, 120, 214),
                    expert_color: tuple[int, int, int] = (250, 204, 21)) -> np.ndarray:
    """RGB image with the expert outline (yellow) and the predicted outline (blue), 2 px contours only."""
    rgb = cv2.cvtColor(image_u8, cv2.COLOR_GRAY2RGB)
    for m, c in ((expert, expert_color), (pred, pred_color)):
        if m.any():
            contours, _ = cv2.findContours((m > 0).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            cv2.drawContours(rgb, contours, -1, c, 2)
    return rgb


def overlay_uncertainty(image_u8: np.ndarray, unc: np.ndarray, color: tuple[int, int, int] = (235, 104, 52)) -> np.ndarray:
    """RGB image tinted by pixel uncertainty (0 = transparent, 1 bit = full colour); one hue, light to strong."""
    rgb = cv2.cvtColor(image_u8, cv2.COLOR_GRAY2RGB).astype(np.float32)
    a = np.clip(unc, 0, 1)[..., None] * 0.85
    out = rgb * (1 - a) + np.array(color, np.float32) * a
    return out.astype(np.uint8)


def crop_box_view(image_u8: np.ndarray, mask: np.ndarray, margin: int = 32) -> np.ndarray:
    """The crop the classifier saw (for display), or the full image if the mask is empty."""
    from mediscan.views import context_crop

    return context_crop(image_u8, mask, margin)
