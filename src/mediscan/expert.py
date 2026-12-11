"""Expert reference for the demo: the Figshare expert mask and label of a slice, when the slice is known.

A slice is "known" when it is one of the 3,064 preprocessed Figshare slices (exact pixel match), or
when the training-data check matched it to a Figshare row and the uploaded image lines up with that
row in one of the 8 flip/rotation orientations (normalised correlation >= ``min_ncc``). The expert
mask is then turned the same way as the upload. Cropped or rescaled copies do not line up and get no
outline. Nothing here is learned or fitted; it only reads the dataset files.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np


def dihedral(a: np.ndarray, k: int) -> np.ndarray:
    """Orientation k (0..7) of a 2-D array: k % 4 quarter turns, then a left-right flip if k >= 4."""
    out = np.rot90(a, k % 4)
    return np.ascontiguousarray(np.fliplr(out) if k >= 4 else out)


def ncc(a: np.ndarray, b: np.ndarray) -> float:
    """Normalised correlation of two equally shaped arrays (0 when one is constant)."""
    a = a.astype(np.float64).ravel() - a.mean()
    b = b.astype(np.float64).ravel() - b.mean()
    d = np.sqrt((a * a).sum() * (b * b).sum())
    return float((a * b).sum() / d) if d > 0 else 0.0


def dice(pred: np.ndarray, ref: np.ndarray) -> float:
    """Dice of two binary masks; 1.0 when both are empty."""
    p, r = pred > 0, ref > 0
    s = int(p.sum() + r.sum())
    return 1.0 if s == 0 else 2.0 * int((p & r).sum()) / s


def _key(img: np.ndarray) -> str:
    return hashlib.sha1(np.ascontiguousarray(img, dtype=np.uint8).tobytes()).hexdigest()


@dataclass
class ExpertRef:
    row: int             # Figshare row (metadata.csv index)
    label: int           # class index (0 meningioma, 1 glioma, 2 pituitary)
    mask: np.ndarray     # uint8 (256, 256) expert mask, in the orientation of the upload
    how: str             # "exact" or "aligned (orientation k, NCC x)"


class ExpertLookup:
    """The preprocessed Figshare images, masks and labels, indexed by pixel content."""

    def __init__(self, images: np.ndarray, masks: np.ndarray, labels: np.ndarray, min_ncc: float = 0.95) -> None:
        self.images, self.masks, self.labels, self.min_ncc = images, masks, np.asarray(labels), min_ncc
        self.index = {_key(images[i]): i for i in range(len(images))}

    @classmethod
    def maybe(cls, cfg: dict[str, Any] | None) -> "ExpertLookup | None":
        """The lookup, or None when the section or one of its files is missing."""
        if not cfg or not all(Path(cfg[k]).is_file() for k in ("images", "masks", "meta")):
            return None
        import pandas as pd

        meta = pd.read_csv(cfg["meta"])
        return cls(np.load(cfg["images"], mmap_mode="r"), np.load(cfg["masks"], mmap_mode="r"),
                   meta["class_index"].to_numpy(), float(cfg.get("min_ncc", 0.95)))

    def _ref(self, row: int, k: int, how: str) -> ExpertRef:
        return ExpertRef(row=row, label=int(self.labels[row]), mask=dihedral(np.asarray(self.masks[row]), k), how=how)

    def find(self, x: np.ndarray, matched_row: int | None = None) -> ExpertRef | None:
        """Expert reference for a preprocessed uint8 (256, 256) slice ``x``.

        Exact pixel match first; otherwise, if the copy check matched ``matched_row``, the orientation of
        that row that best lines up with ``x`` (accepted when its NCC >= ``min_ncc``).
        """
        row = self.index.get(_key(x))
        if row is not None:
            return self._ref(row, 0, "exact")
        if matched_row is None or x.shape != self.images.shape[1:]:
            return None
        ref = np.asarray(self.images[matched_row])
        scores = [ncc(x, dihedral(ref, k)) for k in range(8)]
        k = int(np.argmax(scores))
        if scores[k] < self.min_ncc:
            return None
        return self._ref(int(matched_row), k, f"aligned (orientation {k}, NCC {scores[k]:.3f})")
