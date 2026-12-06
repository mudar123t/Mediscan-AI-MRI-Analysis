"""Stage 1 of the copy detector: cosine scores between corpus images and DB images, and candidate rules.

The DB side holds 8 dihedral orientations per image (row ``8 * j + k``). A corpus image may have
several embedded units (the whole image plus V-split regions); its score against a DB image is the
maximum over its units and the DB image's 8 orientations.
"""

from __future__ import annotations

import numpy as np
import torch


@torch.no_grad()
def pooled_scores(units: np.ndarray, owner: np.ndarray, n_images: int, db8: np.ndarray,
                  device: str = "cuda", chunk: int = 4096) -> np.ndarray:
    """Return ``S`` of shape (n_images, n_db): max cosine over units and orientations (float32).

    ``units`` (n_units, d) and ``db8`` (8 * n_db, d) must be L2-normalised; ``owner[u]`` is the corpus
    image of unit ``u``.
    """
    if len(db8) % 8:
        raise ValueError("db8 must hold 8 orientations per DB image")
    n_db = len(db8) // 8
    d = torch.from_numpy(db8).to(device)
    out = torch.full((n_images, n_db), -2.0, device=device)
    own = torch.from_numpy(owner.astype(np.int64)).to(device)
    for b in range(0, len(units), chunk):
        q = torch.from_numpy(units[b:b + chunk]).to(device)
        s = (q @ d.T).view(len(q), n_db, 8).amax(2)
        idx = own[b:b + chunk, None].expand(-1, n_db)
        out.scatter_reduce_(0, idx, s, reduce="amax")
    return out.cpu().numpy()


def threshold_candidates(S: np.ndarray, tau1: float, top: int = 5) -> dict[int, list[int]]:
    """Rule (i): corpus images whose max cosine is >= ``tau1``, each with its ``top`` DB images."""
    mx = S.max(1)
    rows = np.flatnonzero(mx >= tau1)
    out: dict[int, list[int]] = {}
    for r in rows:
        k = min(top, S.shape[1])
        part = np.argpartition(-S[r], k - 1)[:k]
        out[int(r)] = [int(j) for j in part[np.argsort(-S[r, part])]]
    return out


def topk_per_db(S: np.ndarray, k: int = 10, rows: np.ndarray | None = None) -> dict[int, list[int]]:
    """Rule (ii): for each DB image, its ``k`` nearest corpus images (restricted to ``rows`` if given).

    Returns ``{corpus_row: [db, ...]}`` so it merges directly with rule (i).
    """
    sub = S if rows is None else S[rows]
    ids = np.arange(len(S)) if rows is None else np.asarray(rows)
    k = min(k, len(sub))
    part = np.argpartition(-sub, k - 1, axis=0)[:k]  # (k, n_db)
    out: dict[int, list[int]] = {}
    for j in range(sub.shape[1]):
        for r in part[:, j]:
            out.setdefault(int(ids[r]), []).append(j)
    return out


def merge_pairs(*maps: dict[int, list[int]]) -> dict[int, list[int]]:
    """Union of candidate maps, keeping DB order of first appearance."""
    out: dict[int, list[int]] = {}
    for m in maps:
        for r, js in m.items():
            cur = out.setdefault(r, [])
            for j in js:
                if j not in cur:
                    cur.append(j)
    return out


def tau_for_rate(max_cos: np.ndarray, rate: float) -> float:
    """Threshold so that a share ``rate`` of the given images reaches it (the 1 % budget rule)."""
    n = len(max_cos)
    k = max(1, int(round(rate * n)))
    return float(np.sort(max_cos)[::-1][k - 1])
