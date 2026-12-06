"""Split-conformal prediction sets with group-conditional and patient-weighted calibration (EXP-020).

All methods use the LAC non-conformity score ``s = 1 - p_y`` (Angelopoulos & Bates, gentle intro).
A threshold ``q`` defines the set ``{k : 1 - p_k <= q}``. Calibration is "Mondrian" when a separate
threshold is fitted for each group (true class, mask-quality bin, or both).
"""

from __future__ import annotations

from typing import Hashable

import numpy as np

METHODS = ("M0", "M1", "M2", "M3", "M4")


def lac_scores(p: np.ndarray, y: np.ndarray) -> np.ndarray:
    return 1.0 - p[np.arange(len(y)), y]


def weighted_threshold(scores: np.ndarray, alpha: float, weights: np.ndarray | None = None,
                       test_weight: float = 1.0) -> float:
    """Smallest calibration score ``s`` with cumulative weight / (W + test_weight) >= 1 - alpha.

    With unit weights this is the usual split-conformal quantile, the ``ceil((n + 1)(1 - alpha))``-th
    smallest score. The test point's mass sits at +inf, so the threshold is +inf when the level
    cannot be reached (too few calibration points).
    """
    s = np.asarray(scores, float)
    w = np.ones_like(s) if weights is None else np.asarray(weights, float)
    if len(s) == 0:
        return float("inf")
    o = np.argsort(s, kind="stable")
    cum = np.cumsum(w[o]) / (w.sum() + test_weight)
    k = np.searchsorted(cum, 1 - alpha - 1e-12, side="left")
    return float(s[o][k]) if k < len(s) else float("inf")


def patient_weights(pids: np.ndarray) -> np.ndarray:
    """Weight 1 / (number of slices of the patient), so every patient has total weight 1."""
    _, inv, cnt = np.unique(pids, return_inverse=True, return_counts=True)
    return 1.0 / cnt[inv]


def tertile_cuts(u: np.ndarray) -> np.ndarray:
    return np.quantile(np.asarray(u, float), [1 / 3, 2 / 3])


def bin_of(u: np.ndarray, cuts: np.ndarray) -> np.ndarray:
    """Bin 0, 1 or 2 (low, middle, high mask disagreement)."""
    return np.searchsorted(cuts, np.asarray(u, float), side="right")


def mondrian_thresholds(scores: np.ndarray, groups: np.ndarray, alpha: float) -> dict[Hashable, float]:
    return {g: weighted_threshold(scores[groups == g], alpha) for g in np.unique(groups)}


def fit(method: str, p: np.ndarray, y: np.ndarray, u: np.ndarray, pids: np.ndarray, alpha: float,
        n_classes: int = 3) -> dict:
    """Fit one method on calibration data (probabilities ``p``, labels ``y``, mask score ``u``)."""
    s = lac_scores(p, y)
    if method == "M0":
        return {"method": method, "q": weighted_threshold(s, alpha)}
    if method == "M4":
        return {"method": method, "q": weighted_threshold(s, alpha, patient_weights(pids))}
    cuts = tertile_cuts(u)
    b = bin_of(u, cuts)
    if method == "M1":
        q = {k: weighted_threshold(s[y == k], alpha) for k in range(n_classes)}
    elif method == "M2":
        q = {g: weighted_threshold(s[b == g], alpha) for g in range(3)}
    elif method == "M3":
        q = {(k, g): weighted_threshold(s[(y == k) & (b == g)], alpha) for k in range(n_classes) for g in range(3)}
    else:
        raise ValueError(method)
    return {"method": method, "q": q, "cuts": cuts}


def predict_sets(model: dict, p: np.ndarray, u: np.ndarray) -> np.ndarray:
    """Boolean (n, K) set membership for test probabilities ``p`` and mask scores ``u``."""
    m, q = model["method"], model["q"]
    nc = 1.0 - p
    n, K = p.shape
    if m in ("M0", "M4"):
        return nc <= q
    if m == "M1":
        return nc <= np.array([q[k] for k in range(K)])[None, :]
    b = bin_of(u, model["cuts"])
    if m == "M2":
        return nc <= np.array([q[g] for g in range(3)])[b][:, None]
    if m == "M3":
        Q = np.array([[q[(k, g)] for k in range(K)] for g in range(3)])  # (bins, K)
        return nc <= Q[b]
    raise ValueError(m)
