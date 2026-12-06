"""Baseline duplicate screens compared with the detector in EXP-016 (B1-B5).

B1  pHash Hamming <= 6, identity only (Asare 2026, stage 1)
B2  B1 + NCC >= 0.95 on 56 x 56 thumbnails (Asare's two-stage screen; EXP-015 S2)
B3  B2 made flip-aware over the 8 dihedral transforms (EXP-015 S3)
B4  global 64 x 64 dihedral correlation >= 0.96, exhaustive over the DB (EXP-012 rule)
B5  ResNet-50 ImageNet embeddings, 8 orientations, cosine >= 0.95, no verification (Uddin & Ferdouse 2026)
"""

from __future__ import annotations

import cv2
import imagehash
import numpy as np
from PIL import Image

from mediscan.dedup.transforms import dihedral

PHASH_MAX = 6
NCC56_MIN = 0.95
CORR64_MIN = 0.96
COS_RAW_MIN = 0.95


def phash_bits(grays: list[np.ndarray]) -> np.ndarray:
    return np.stack([imagehash.phash(Image.fromarray(np.ascontiguousarray(g))).hash.flatten()
                     for g in grays]).astype(np.uint8)


def thumbs56(grays: list[np.ndarray]) -> np.ndarray:
    x = np.stack([cv2.resize(np.ascontiguousarray(g), (56, 56), interpolation=cv2.INTER_AREA) for g in grays])
    x = x.reshape(len(grays), -1).astype(np.float32)
    x -= x.mean(1, keepdims=True)
    return x / (np.linalg.norm(x, axis=1, keepdims=True) + 1e-8)


def hash_screens(corpus: list[np.ndarray], db: list[np.ndarray], chunk: int = 512) -> dict[str, np.ndarray]:
    """B1, B2 and B3 flags for each corpus image against the DB (as stored)."""
    hd, td = phash_bits(db), thumbs56(db)
    n = len(corpus)
    b1 = np.zeros(n, bool)
    b2 = np.zeros(n, bool)
    b3 = np.zeros(n, bool)
    for s in range(0, n, chunk):
        part = corpus[s:s + chunk]
        for k in range(8):
            xs = [dihedral(g, k) for g in part]
            d = (phash_bits(xs)[:, None, :] != hd[None]).sum(2)
            ncc = thumbs56(xs) @ td.T
            two = ((d <= PHASH_MAX) & (ncc >= NCC56_MIN)).any(1)
            if k == 0:
                b1[s:s + chunk] = (d <= PHASH_MAX).any(1)
                b2[s:s + chunk] = two
            b3[s:s + chunk] |= two
    return {"B1": b1, "B2": b2, "B3": b3}


def corr64_screen(corpus_thumbs: np.ndarray, db_thumbs8: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """B4: max correlation of each corpus image over all DB images and orientations, and the flag."""
    flat = db_thumbs8.reshape(-1, db_thumbs8.shape[-1])
    mx = np.concatenate([(corpus_thumbs[s:s + 2048] @ flat.T).max(1) for s in range(0, len(corpus_thumbs), 2048)])
    return mx, mx >= CORR64_MIN
