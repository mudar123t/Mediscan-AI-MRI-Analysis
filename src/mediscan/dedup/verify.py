"""Stage 2 of the copy detector: pixel verification of (corpus image, DB image) pairs (EXP-016).

(a) Global rule (EXP-009/012): Pearson correlation of 64 x 64 versions, maximised over the 8 dihedral
    transforms.
(b) Local rule for crops, panels and overlays: SIFT keypoints of the DB image (as stored and flipped
    left-right), Lowe ratio test, RANSAC similarity transform from the corpus image into the DB frame
    (256 px), then NCC over the warped overlap.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from mediscan.dedup.transforms import dihedral

DB_SIZE = 256
MAX_CORPUS_SIDE = 1024


def thumb64(gray: np.ndarray) -> np.ndarray:
    """64 x 64 area resize, mean-centred and L2-normalised, so a dot product is the Pearson correlation."""
    x = cv2.resize(gray, (64, 64), interpolation=cv2.INTER_AREA).astype(np.float32).ravel()
    x -= x.mean()
    return x / (np.linalg.norm(x) + 1e-8)


def thumbs64_8(gray: np.ndarray) -> np.ndarray:
    """(8, 4096) thumbnails of the 8 dihedral orientations."""
    return np.stack([thumb64(dihedral(gray, k)) for k in range(8)])


def global_corr(corpus_thumb: np.ndarray, db_thumbs8: np.ndarray) -> float:
    """Max over orientations of the Pearson correlation (rule a)."""
    return float((db_thumbs8 @ corpus_thumb).max())


@dataclass
class SiftFeatures:
    kp: np.ndarray  # (n, 2) float32 point coordinates
    desc: np.ndarray | None  # (n, 128) float32


_SIFT = None


def _sift() -> cv2.SIFT:
    global _SIFT
    if _SIFT is None:
        _SIFT = cv2.SIFT_create()
    return _SIFT


def sift_features(gray: np.ndarray) -> SiftFeatures:
    kps, desc = _sift().detectAndCompute(gray, None)
    pts = np.array([k.pt for k in kps], np.float32).reshape(-1, 2)
    return SiftFeatures(pts, desc)


@dataclass
class DbEntry:
    """Precomputed verification data of one DB image (256 px, stored and flipped)."""

    img: np.ndarray  # (256, 256) uint8 as stored
    thumbs8: np.ndarray
    feats: tuple[SiftFeatures, SiftFeatures]  # (stored, flipped left-right)


def make_db_entry(gray: np.ndarray) -> DbEntry:
    img = cv2.resize(gray, (DB_SIZE, DB_SIZE), interpolation=cv2.INTER_AREA)
    return DbEntry(img, thumbs64_8(gray), (sift_features(img), sift_features(np.ascontiguousarray(np.fliplr(img)))))


def prepare_corpus(gray: np.ndarray) -> np.ndarray:
    """Cap the longer side at ``MAX_CORPUS_SIDE`` px for SIFT."""
    h, w = gray.shape
    s = MAX_CORPUS_SIDE / max(h, w)
    if s < 1:
        gray = cv2.resize(gray, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA)
    return gray


@dataclass
class LocalResult:
    inliers: int = 0
    ncc: float = -1.0
    overlap: float = 0.0
    flipped: bool = False
    scale: float = 0.0
    M: np.ndarray | None = None  # 2 x 3 transform from the corpus image into the (oriented) DB frame


_MATCHER = None


def _matcher() -> cv2.BFMatcher:
    global _MATCHER
    if _MATCHER is None:
        _MATCHER = cv2.BFMatcher(cv2.NORM_L2)
    return _MATCHER


def _ncc_masked(a: np.ndarray, b: np.ndarray, mask: np.ndarray) -> float:
    if mask.sum() < 64:
        return -1.0
    x = a[mask].astype(np.float64)
    y = b[mask].astype(np.float64)
    x -= x.mean()
    y -= y.mean()
    den = np.sqrt((x * x).sum() * (y * y).sum())
    return float((x * y).sum() / den) if den > 0 else -1.0


def local_verify(corpus_gray: np.ndarray, corpus_feats: SiftFeatures, db: DbEntry, ratio: float = 0.75,
                 reproj: float = 3.0, min_matches: int = 4, affine: bool = False) -> LocalResult:
    """Rule (b) evidence for one pair: the better of the stored and the flipped DB image (by inliers).

    ``affine=False`` fits a similarity transform (the detector); ``affine=True`` a full affine transform,
    which also aligns copies stretched along one axis (used by the EXP-016 ground-truth audits).
    """
    best = LocalResult()
    if corpus_feats.desc is None or len(corpus_feats.kp) < 2:
        return best
    for flipped, f in zip((False, True), db.feats):
        if f.desc is None or len(f.kp) < 2:
            continue
        knn = _matcher().knnMatch(corpus_feats.desc, f.desc, k=2)
        good = [m[0] for m in knn if len(m) == 2 and m[0].distance < ratio * m[1].distance]
        if len(good) < min_matches:
            continue
        src = corpus_feats.kp[[m.queryIdx for m in good]]
        dst = f.kp[[m.trainIdx for m in good]]
        fit = cv2.estimateAffine2D if affine else cv2.estimateAffinePartial2D
        M, inl = fit(src, dst, method=cv2.RANSAC, ransacReprojThreshold=reproj, maxIters=2000, confidence=0.995)
        if M is None or inl is None:
            continue
        n_in = int(inl.sum())
        if n_in <= best.inliers:
            continue
        ref = np.ascontiguousarray(np.fliplr(db.img)) if flipped else db.img
        warped = cv2.warpAffine(corpus_gray, M, (DB_SIZE, DB_SIZE), flags=cv2.INTER_LINEAR)
        valid = cv2.warpAffine(np.full(corpus_gray.shape, 255, np.uint8), M, (DB_SIZE, DB_SIZE),
                               flags=cv2.INTER_NEAREST)
        valid = cv2.erode(valid, np.ones((5, 5), np.uint8)) > 0
        best = LocalResult(n_in, _ncc_masked(warped, ref, valid), float(valid.mean()), flipped,
                           float(np.sqrt(abs(np.linalg.det(M[:, :2])))), M)
    return best


def local_pass(r: LocalResult, m: int, nu: float, min_overlap: float = 0.40) -> bool:
    return r.inliers >= m and r.ncc >= nu and r.overlap >= min_overlap
