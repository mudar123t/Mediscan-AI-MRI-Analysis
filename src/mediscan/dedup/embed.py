"""Embedding models for stage 1 of the copy detector (EXP-016 bake-off) and PCA whitening.

Input handling is the same for every model (EXP-016 "Input handling"): grey -> 3 identical channels,
ImageNet mean/std, the shorter side resized to the model's size and the longer side rounded to a
multiple of the model's stride (so images of equal shape can be batched without cropping).
"""

from __future__ import annotations

import hashlib
import urllib.request
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Sequence

import cv2
import numpy as np
import torch

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

SSCD_URL = "https://dl.fbaipublicfiles.com/sscd-copy-detection/sscd_disc_mixup.torchscript.pt"
DINOV2_TIMM = "vit_small_patch14_dinov2.lvd142m"


@dataclass(frozen=True)
class ModelSpec:
    name: str
    short: int  # shorter side in pixels
    step: int  # the longer side is rounded to a multiple of this
    max_aspect: float = 3.0  # longer side is capped at short * max_aspect


SPECS: dict[str, ModelSpec] = {
    "sscd": ModelSpec("sscd", 288, 32),
    "dinov2_s14": ModelSpec("dinov2_s14", 224, 14),
    "resnet50": ModelSpec("resnet50", 224, 32),
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(2**20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_model(name: str, weights_dir: Path, device: str) -> tuple[torch.nn.Module, dict[str, str]]:
    """Load one of the bake-off models in eval mode; returns the model and a provenance record."""
    info: dict[str, str] = {"name": name}
    if name == "sscd":
        path = weights_dir / "sscd_disc_mixup.torchscript.pt"
        if not path.is_file():
            path.parent.mkdir(parents=True, exist_ok=True)
            urllib.request.urlretrieve(SSCD_URL, path)
        info.update(source=SSCD_URL, sha256=sha256_file(path))
        model = torch.jit.load(str(path), map_location=device)
    elif name == "dinov2_s14":
        import timm

        model = timm.create_model(DINOV2_TIMM, pretrained=True, num_classes=0, dynamic_img_size=True)
        info.update(source=f"timm/{DINOV2_TIMM} (Hugging Face)")
    elif name == "resnet50":
        from torchvision.models import ResNet50_Weights, resnet50

        model = resnet50(weights=ResNet50_Weights.IMAGENET1K_V1)
        model.fc = torch.nn.Identity()
        info.update(source="torchvision ResNet50_Weights.IMAGENET1K_V1")
    else:
        raise ValueError(f"unknown model {name}")
    return model.eval().to(device), info


def target_shape(h: int, w: int, spec: ModelSpec) -> tuple[int, int]:
    """(height, width) after resizing the shorter side to ``spec.short`` and rounding the longer side."""
    s = spec.short
    if h <= w:
        long_ = min(w * s / h, s * spec.max_aspect)
        return s, max(spec.step, int(round(long_ / spec.step)) * spec.step)
    long_ = min(h * s / w, s * spec.max_aspect)
    return max(spec.step, int(round(long_ / spec.step)) * spec.step), s


def preprocess(gray: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    """Grey uint8 -> float32 (3, H, W) normalised with ImageNet statistics."""
    th, tw = shape
    h, w = gray.shape
    interp = cv2.INTER_AREA if th * tw < h * w else cv2.INTER_LINEAR
    x = cv2.resize(gray, (tw, th), interpolation=interp).astype(np.float32) / 255.0
    x = np.repeat(x[None], 3, axis=0)
    mean = np.array(IMAGENET_MEAN, np.float32)[:, None, None]
    std = np.array(IMAGENET_STD, np.float32)[:, None, None]
    return (x - mean) / std


@torch.no_grad()
def embed(model: torch.nn.Module, spec: ModelSpec, n: int, get_gray: Callable[[int], np.ndarray],
          device: str, batch: int = 64, half: bool = True, chunk: int = 2048) -> np.ndarray:
    """Embed ``n`` images given by ``get_gray(i)``; images of equal target shape are batched together.

    Images are read ``chunk`` at a time to bound memory. Returns float32 ``(n, d)`` raw (un-whitened)
    embeddings in input order.
    """
    out: np.ndarray | None = None
    for c0 in range(0, n, chunk):
        shapes: dict[tuple[int, int], list[int]] = defaultdict(list)
        grays: dict[int, np.ndarray] = {}
        for i in range(c0, min(n, c0 + chunk)):
            g = get_gray(i)
            grays[i] = g
            shapes[target_shape(*g.shape, spec)].append(i)
        for shape, ids in shapes.items():
            for b in range(0, len(ids), batch):
                sel = ids[b:b + batch]
                x = torch.from_numpy(np.stack([preprocess(grays[i], shape) for i in sel])).to(device)
                with torch.autocast("cuda", dtype=torch.float16, enabled=half and device.startswith("cuda")):
                    f = model(x)
                f = f.float().cpu().numpy()
                if out is None:
                    out = np.zeros((n, f.shape[1]), np.float32)
                out[sel] = f
    assert out is not None
    return out


# ----------------------------------------------------------------------------- whitening
@dataclass
class Whitener:
    """Centring + PCA whitening + L2 normalisation, fitted on a separate corpus sample."""

    mean: np.ndarray
    proj: np.ndarray  # (d, d)

    @classmethod
    def fit(cls, x: np.ndarray, floor_frac: float = 0.01) -> "Whitener":
        """Fit on raw embeddings ``x``. Eigenvalues are floored at ``floor_frac`` x their mean (noise control)."""
        x = x.astype(np.float64)
        mu = x.mean(0)
        cov = np.cov(x - mu, rowvar=False)
        lam, vec = np.linalg.eigh(cov)
        lam = np.maximum(lam, floor_frac * lam.mean())
        return cls(mu.astype(np.float32), (vec / np.sqrt(lam)).astype(np.float32))

    def __call__(self, x: np.ndarray) -> np.ndarray:
        y = (x - self.mean) @ self.proj
        return l2n(y)


def l2n(x: np.ndarray) -> np.ndarray:
    return (x / (np.linalg.norm(x, axis=1, keepdims=True) + 1e-12)).astype(np.float32)


def db_orientations(grays: Sequence[np.ndarray]) -> Callable[[int], np.ndarray]:
    """``get_gray`` for the DB side: index ``8 * j + k`` is DB image ``j`` under dihedral element ``k``."""
    from mediscan.dedup.transforms import dihedral

    return lambda i: dihedral(grays[i // 8], i % 8)
