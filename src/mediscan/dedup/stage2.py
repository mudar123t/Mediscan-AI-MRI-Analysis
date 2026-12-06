"""Stage-2 verification records and counting helpers for EXP-017 (session A3).

The decision rule is the frozen EXP-016 repair rule (``run_exp016.pair_verified`` with ``split=False``):
rule (a) = 64 x 64 dihedral Pearson correlation of the whole corpus image >= ``corr64_min``;
rule (b) = similarity-SIFT inliers >= m, NCC >= nu and overlap >= ``min_overlap``.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from mediscan.dedup import verify as V


def pair_record(corpus_prep: np.ndarray, corpus_feats: V.SiftFeatures, corpus_thumb: np.ndarray,
                db: V.DbEntry, lowe_ratio: float, reproj: float) -> dict[str, Any]:
    """Raw stage-2 evidence for one (corpus image, DB image) pair."""
    c = db.thumbs8 @ corpus_thumb
    k = int(np.argmax(c))
    lr = V.local_verify(corpus_prep, corpus_feats, db, lowe_ratio, reproj)
    return {"corr": float(c[k]), "corr_k": k, "inliers": lr.inliers, "ncc": float(lr.ncc),
            "overlap": float(lr.overlap), "flipped": bool(lr.flipped), "scale": float(lr.scale)}


def rule_a(corr: float, thr: dict) -> bool:
    return corr >= thr["corr64_min"]


def rule_b(inliers: int, ncc: float, overlap: float, thr: dict) -> bool:
    return inliers >= thr["m"] and ncc >= thr["nu"] and overlap >= thr["min_overlap"]


def decide_pair(rec: dict[str, Any], thr: dict) -> tuple[bool, float]:
    """Frozen decision and ranking score, identical to ``run_exp016.pair_verified(split=False)``."""
    a = rule_a(rec["corr"], thr)
    b = rule_b(rec["inliers"], rec["ncc"], rec["overlap"], thr)
    return a or b, max(rec["corr"] if a else -1.0, rec["ncc"] if b else -1.0)


def near_threshold(rec: dict[str, Any], thr: dict) -> bool:
    """A passing pair that passes by a small margin only (EXP-017 amendment 5)."""
    clear_a = rec["corr"] >= thr["corr64_min"] + 0.02
    clear_b = (rec["inliers"] >= thr["m"] + 2 and rec["ncc"] >= thr["nu"] * 1.1
               and rec["overlap"] >= thr["min_overlap"])
    return not (clear_a or clear_b)


def components(n: int, edges: np.ndarray) -> np.ndarray:
    """Connected-component label of each of ``n`` nodes given an (e, 2) edge array (union-find)."""
    parent = np.arange(n)

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for a, b in edges:
        ra, rb = find(int(a)), find(int(b))
        if ra != rb:
            parent[max(ra, rb)] = min(ra, rb)
    return np.array([find(i) for i in range(n)])


def dup_edges(thumbs1: np.ndarray, thumbs8: np.ndarray, min_corr: float, block: int = 512) -> np.ndarray:
    """Pairs (i < j) whose dihedral 64 x 64 correlation is >= ``min_corr`` (rule a between DB images).

    ``thumbs1``: (n, 4096) identity thumbnails; ``thumbs8``: (n, 8, 4096) all orientations.
    """
    n = len(thumbs1)
    flat = thumbs8.reshape(n * 8, -1)
    out = []
    for s in range(0, n, block):
        c = (thumbs1[s:s + block] @ flat.T).reshape(-1, n, 8).max(2)
        ii, jj = np.nonzero(c >= min_corr)
        ii = ii + s
        keep = ii < jj
        out.append(np.stack([ii[keep], jj[keep]], 1))
    return np.concatenate(out) if out else np.zeros((0, 2), int)
