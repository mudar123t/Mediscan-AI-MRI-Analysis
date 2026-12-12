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

    def __init__(self, images: np.ndarray, masks: np.ndarray, labels: np.ndarray, min_ncc: float = 0.95,
                 rows: np.ndarray | None = None) -> None:
        self.images, self.masks, self.labels, self.min_ncc = images, masks, np.asarray(labels), min_ncc
        self.rows = np.arange(len(images)) if rows is None else np.asarray(rows)  # Figshare row of each entry
        self.pos = {int(r): i for i, r in enumerate(self.rows)}
        self.index = {_key(images[i]): i for i in range(len(images))}

    @classmethod
    def maybe(cls, cfg: dict[str, Any] | None) -> "ExpertLookup | None":
        """The lookup over all 3,064 slices; else over the example slices and their exported masks
        (``examples_dir`` + ``example_masks``, as in the released zip); None when neither is there."""
        if not cfg:
            return None
        min_ncc = float(cfg.get("min_ncc", 0.95))
        if all(Path(cfg[k]).is_file() for k in ("images", "masks", "meta")):
            import pandas as pd

            meta = pd.read_csv(cfg["meta"])
            return cls(np.load(cfg["images"], mmap_mode="r"), np.load(cfg["masks"], mmap_mode="r"),
                       meta["class_index"].to_numpy(), min_ncc)
        if cfg.get("examples_dir") and cfg.get("example_masks"):
            return cls.from_examples(Path(cfg["examples_dir"]), Path(cfg["example_masks"]), min_ncc)
        return None

    @classmethod
    def from_examples(cls, examples_dir: Path, masks_dir: Path, min_ncc: float = 0.95) -> "ExpertLookup | None":
        """Lookup over the example PNGs ``fold<k>_row<r>_<class>_<tag>.png`` with masks of the same name
        (0/255 PNG) in ``masks_dir``; examples without a mask are skipped. None when there is none."""
        import cv2

        from mediscan.demo import CLASS_NAMES

        imgs, masks, labels, rows = [], [], [], []
        for p in sorted(Path(examples_dir).glob("*.png")):
            mp = Path(masks_dir) / p.name
            if not mp.is_file():
                continue
            parts = p.stem.split("_")
            imgs.append(cv2.imread(str(p), cv2.IMREAD_GRAYSCALE))
            masks.append((cv2.imread(str(mp), cv2.IMREAD_GRAYSCALE) > 0).astype(np.uint8))
            labels.append(CLASS_NAMES.index(parts[2]))
            rows.append(int(parts[1].removeprefix("row")))
        if not imgs:
            return None
        return cls(np.stack(imgs), np.stack(masks), np.array(labels), min_ncc, rows=np.array(rows))

    def _ref(self, row: int, k: int, how: str) -> ExpertRef:
        """``row`` indexes the arrays; the reported row is the Figshare row."""
        return ExpertRef(row=int(self.rows[row]), label=int(self.labels[row]),
                         mask=dihedral(np.asarray(self.masks[row]), k), how=how)

    def find(self, x: np.ndarray, matched_row: int | None = None) -> ExpertRef | None:
        """Expert reference for a preprocessed uint8 (256, 256) slice ``x``.

        Exact pixel match first; otherwise, if the copy check matched ``matched_row``, the orientation of
        that row that best lines up with ``x`` (accepted when its NCC >= ``min_ncc``).
        """
        i = self.index.get(_key(x))
        if i is not None:
            return self._ref(i, 0, "exact")
        i = self.pos.get(int(matched_row)) if matched_row is not None else None
        if i is None or x.shape != self.images.shape[1:]:
            return None
        ref = np.asarray(self.images[i])
        scores = [ncc(x, dihedral(ref, k)) for k in range(8)]
        k = int(np.argmax(scores))
        if scores[k] < self.min_ncc:
            return None
        return self._ref(i, k, f"aligned (orientation {k}, NCC {scores[k]:.3f})")
