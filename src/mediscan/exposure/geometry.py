"""Geometry helpers for EXP-018 (pure functions, no model weights).

Conventions
- Images are 2-D ``uint8`` arrays, masks 2-D ``{0, 1}`` ``uint8`` arrays of the same shape.
- Model outputs are 256 x 256 masks of the image resized (stretched) to 1024 x 1024, as in MedSAM's own
  inference and EXP-011. Reference masks are compared at 256 x 256 (nearest-neighbour resize).
- Box prompts are ``[x0, y0, x1, y1]`` (end-exclusive) in 1024 coordinates, taken from the 256 reference
  mask times 4 (``mediscan.medsam.box_from_mask``, as in EXP-011).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import cv2
import numpy as np

OUT = 256  # mask resolution of the comparison
PERTURBATIONS = ("orig", "hflip", "rot5", "scale09")


# ----------------------------------------------------------------------------- transform checks
@dataclass(frozen=True)
class SimilarityParams:
    rotation_deg: float
    scale: float
    tx: float
    ty: float


def similarity_params(M: np.ndarray) -> SimilarityParams:
    """Rotation (degrees), isotropic scale and translation of a 2 x 3 (partial) affine matrix."""
    a, b = float(M[0, 0]), float(M[1, 0])
    return SimilarityParams(math.degrees(math.atan2(b, a)), math.sqrt(abs(float(np.linalg.det(M[:, :2])))),
                            float(M[0, 2]), float(M[1, 2]))


def expected_scale(src_hw: tuple[int, int], dst_side: int = OUT) -> float:
    """Scale that maps a whole ``src_hw`` image onto a ``dst_side`` square (geometric mean of both axes)."""
    h, w = src_hw
    return dst_side / math.sqrt(h * w)


def near_identity(M: np.ndarray, flipped: bool, src_hw: tuple[int, int], max_rot_deg: float = 2.0,
                  max_scale_dev: float = 0.05, dst_side: int = OUT) -> bool:
    """EXP-018 rule: not mirrored, |rotation| <= 2 deg, isotropic scale within +-5 % of the size ratio."""
    if M is None or flipped:
        return False
    p = similarity_params(M)
    s0 = expected_scale(src_hw, dst_side)
    return abs(p.rotation_deg) <= max_rot_deg and abs(p.scale / s0 - 1.0) <= max_scale_dev


def compose_prescale(M: np.ndarray, s: float) -> np.ndarray:
    """Matrix applying an isotropic pre-scale ``s`` (original -> prepared image) and then ``M``."""
    out = M.astype(np.float64).copy()
    out[:, :2] *= s
    return out


def warp_mask(mask: np.ndarray, M: np.ndarray, side: int = OUT) -> np.ndarray:
    """Nearest-neighbour warp of a {0, 1} mask into a ``side`` x ``side`` frame."""
    return (cv2.warpAffine(mask.astype(np.uint8), M, (side, side), flags=cv2.INTER_NEAREST) > 0).astype(np.uint8)


def warp_image(img: np.ndarray, M: np.ndarray, side: int = OUT) -> tuple[np.ndarray, np.ndarray]:
    """Bilinear warp of an image and its validity mask (eroded by 5 x 5, as in EXP-016 ``local_verify``)."""
    warped = cv2.warpAffine(img, M, (side, side), flags=cv2.INTER_LINEAR)
    valid = cv2.warpAffine(np.full(img.shape, 255, np.uint8), M, (side, side), flags=cv2.INTER_NEAREST)
    return warped, cv2.erode(valid, np.ones((5, 5), np.uint8)) > 0


def ncc(a: np.ndarray, b: np.ndarray, valid: np.ndarray) -> float:
    """Normalised cross-correlation of two images over ``valid`` pixels (-1 if fewer than 64)."""
    if valid.sum() < 64:
        return -1.0
    x = a[valid].astype(np.float64)
    y = b[valid].astype(np.float64)
    x -= x.mean()
    y -= y.mean()
    den = math.sqrt(float((x * x).sum() * (y * y).sum()))
    return float((x * y).sum() / den) if den > 0 else -1.0


# ----------------------------------------------------------------------------- masks and boxes
def to_out(mask: np.ndarray, side: int = OUT) -> np.ndarray:
    """Nearest-neighbour resize of a {0, 1} mask to ``side`` x ``side``."""
    return (cv2.resize(mask.astype(np.uint8), (side, side), interpolation=cv2.INTER_NEAREST) > 0).astype(np.uint8)


def binarise(mask: np.ndarray, thr: int = 127) -> np.ndarray:
    """{0, 1} mask from a grey-level mask file (BRISC masks are JPEG-like: values near 0 or near 255)."""
    return (mask > thr).astype(np.uint8)


def union_box(a: np.ndarray, b: np.ndarray, scale: float = 4.0) -> np.ndarray | None:
    """Bounding box (1024 coordinates) of the union of two 256 masks; None if both are empty."""
    from mediscan.medsam import box_from_mask

    return box_from_mask(np.logical_or(a > 0, b > 0), scale)


def outward_jitter(box: np.ndarray, seed: list[int], k: int = 8, max_px: float = 20.0,
                   size: int = 1024) -> np.ndarray:
    """k boxes, each side moved outward by U(0, max_px) px (MedSAM's training perturbation), clipped.

    Box j uses ``np.random.default_rng(seed + [j])`` (EXP-018: ``[18, set_code, item, j]``).
    """
    out = np.empty((k, 4), np.float32)
    for j in range(k):
        d = np.random.default_rng(list(seed) + [j]).uniform(0.0, max_px, size=4)
        b = box.astype(np.float64) + np.array([-d[0], -d[1], d[2], d[3]])
        out[j] = np.clip(b, 0, size)
    return out


# ----------------------------------------------------------------------------- perturbations
def _about_centre(hw: tuple[int, int], angle_deg: float, scale: float) -> np.ndarray:
    h, w = hw
    return cv2.getRotationMatrix2D(((w - 1) / 2.0, (h - 1) / 2.0), angle_deg, scale)


def perturb(img: np.ndarray, mask: np.ndarray, kind: str) -> tuple[np.ndarray, np.ndarray]:
    """Apply one EXP-018 perturbation to an image and its mask together (native resolution).

    ``orig``: unchanged; ``hflip``: left-right mirror; ``rot5``: +5 deg (OpenCV sign: counter-clockwise)
    about the centre, bilinear image / nearest mask, zero fill; ``scale09``: isotropic 0.9 about the centre
    with zero padding.
    """
    if kind == "orig":
        return img, mask
    if kind == "hflip":
        return np.ascontiguousarray(np.fliplr(img)), np.ascontiguousarray(np.fliplr(mask))
    if kind in ("rot5", "scale09"):
        M = _about_centre(img.shape[:2], 5.0, 1.0) if kind == "rot5" else _about_centre(img.shape[:2], 0.0, 0.9)
        h, w = img.shape[:2]
        im = cv2.warpAffine(img, M, (w, h), flags=cv2.INTER_LINEAR, borderValue=0)
        mk = cv2.warpAffine(mask.astype(np.uint8), M, (w, h), flags=cv2.INTER_NEAREST, borderValue=0)
        return im, mk
    raise ValueError(f"unknown perturbation {kind!r}")


def pack(mask256: np.ndarray) -> np.ndarray:
    """Bit-pack a 256 x 256 {0, 1} mask (8,192 bytes)."""
    return np.packbits(mask256.astype(bool).ravel())


def unpack(bits: np.ndarray, side: int = OUT) -> np.ndarray:
    return np.unpackbits(bits)[: side * side].reshape(side, side)


def unmirror_matrix(M: np.ndarray, src_w: int, dst_side: int = OUT) -> np.ndarray:
    """Turn a map ``M`` (source -> left-right mirrored destination frame) into the map
    (mirrored-back source -> destination frame).

    Mirrors use the pixel-centre convention of ``np.fliplr`` (x -> W - 1 - x), so the result applies to
    ``np.fliplr(source)`` and lands in the un-mirrored ``dst_side`` frame.
    """
    fl_dst = np.array([[-1.0, 0.0, dst_side - 1.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
    fl_src = np.array([[-1.0, 0.0, src_w - 1.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
    M3 = np.vstack([M.astype(np.float64), [0.0, 0.0, 1.0]])
    return (fl_dst @ M3 @ fl_src)[:2]
