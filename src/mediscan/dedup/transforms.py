"""Dihedral group, image renderings and the synthetic copy families of EXP-016 (F1-F9).

All functions take and return ``uint8`` arrays. Greyscale images are ``(H, W)``; colour images are
OpenCV BGR ``(H, W, 3)``. Randomness always comes from an explicit ``numpy.random.Generator``.
"""

from __future__ import annotations

import string
from typing import Any

import cv2
import numpy as np

#: Names of the 8 dihedral elements, indexed by ``k`` (rotation ``k % 4`` after an optional left-right flip ``k // 4``).
DIHEDRAL_NAMES: tuple[str, ...] = (
    "identity", "rot90", "rot180", "rot270", "flip_lr", "flip_lr_rot90", "flip_lr_rot180", "flip_lr_rot270",
)

FAMILIES: tuple[str, ...] = ("F1", "F2", "F3", "F4", "F5", "F6", "F7", "F8", "F9")
CORE_FAMILIES: tuple[str, ...] = ("F1", "F2", "F3", "F4", "F5", "F6", "F7", "F9")


# ----------------------------------------------------------------------------- dihedral group
def dihedral(a: np.ndarray, k: int) -> np.ndarray:
    """Apply dihedral element ``k`` (0..7): optional left-right flip, then ``k % 4`` counter-clockwise quarter turns."""
    if not 0 <= k < 8:
        raise ValueError(f"dihedral index must be in 0..7, got {k}")
    if k >= 4:
        a = np.fliplr(a)
    return np.ascontiguousarray(np.rot90(a, k % 4))


def dihedral_inverse(k: int) -> int:
    """Index of the inverse element: reflections are self-inverse, rotations invert their turn count."""
    return k if k >= 4 else (4 - k) % 4


# ----------------------------------------------------------------------------- renderings
def minmax_u8(img: np.ndarray) -> np.ndarray:
    """Min-max scale any numeric image to ``uint8`` (the DB rendering of Figshare ``.mat`` slices)."""
    x = img.astype(np.float64)
    lo, hi = float(x.min()), float(x.max())
    if hi <= lo:
        return np.zeros(img.shape, np.uint8)
    return np.round((x - lo) / (hi - lo) * 255.0).astype(np.uint8)


def percentile_u8(img: np.ndarray, lo_pct: float = 1.0, hi_pct: float = 99.0) -> np.ndarray:
    """Window to the ``[lo_pct, hi_pct]`` percentiles and scale to ``uint8``."""
    x = img.astype(np.float64)
    lo, hi = np.percentile(x, [lo_pct, hi_pct])
    if hi <= lo:
        return minmax_u8(img)
    return np.round(np.clip((x - lo) / (hi - lo), 0.0, 1.0) * 255.0).astype(np.uint8)


def gamma_u8(img: np.ndarray, gamma: float) -> np.ndarray:
    """Apply ``out = 255 * (in / 255) ** gamma`` through a lookup table."""
    lut = np.round(255.0 * (np.arange(256) / 255.0) ** gamma).clip(0, 255).astype(np.uint8)
    return lut[img]


def to_gray(img: np.ndarray) -> np.ndarray:
    """BGR / BGRA / grey ``uint8`` -> grey ``uint8``."""
    if img.ndim == 2:
        return img
    if img.shape[2] == 4:
        return cv2.cvtColor(img, cv2.COLOR_BGRA2GRAY)
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)


def resize_short(img: np.ndarray, short: int) -> np.ndarray:
    """Resize so the shorter side equals ``short`` (area interpolation when shrinking)."""
    h, w = img.shape[:2]
    s = short / min(h, w)
    size = (max(1, round(w * s)), max(1, round(h * s)))
    interp = cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR
    return cv2.resize(img, size, interpolation=interp)


def encode_jpeg(img: np.ndarray, quality: int) -> bytes:
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, int(quality)])
    if not ok:
        raise RuntimeError("JPEG encoding failed")
    return buf.tobytes()


def decode_image(data: bytes) -> np.ndarray:
    """Decode image bytes to BGR or grey ``uint8``; raises on failure."""
    img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_UNCHANGED)
    if img is None:
        raise ValueError("cannot decode image")
    if img.dtype != np.uint8:
        img = minmax_u8(img)
    if img.ndim == 3 and img.shape[2] == 4:
        img = cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
    return img


def decode_gray(data: bytes) -> np.ndarray:
    return to_gray(decode_image(data))


# ----------------------------------------------------------------------------- edits
def crop_keep(img: np.ndarray, frac: float, rng: np.random.Generator) -> np.ndarray:
    """Keep ``frac`` of each side at a random position."""
    h, w = img.shape[:2]
    ch, cw = max(1, round(h * frac)), max(1, round(w * frac))
    y0 = int(rng.integers(0, h - ch + 1))
    x0 = int(rng.integers(0, w - cw + 1))
    return np.ascontiguousarray(img[y0:y0 + ch, x0:x0 + cw])


def window_stretch(img: np.ndarray, lo_pct: float = 5.0, hi_pct: float = 95.0) -> np.ndarray:
    return percentile_u8(img, lo_pct, hi_pct)


OVERLAY_COLOURS = {"white": (255, 255, 255), "yellow": (0, 255, 255)}  # BGR


def overlay(img: np.ndarray, rng: np.random.Generator, max_frac: float = 0.10) -> tuple[np.ndarray, dict[str, Any]]:
    """Draw an arrow plus 1-3 characters (white or yellow); the changed area stays <= ``max_frac``.

    Returns a BGR image and the drawing parameters.
    """
    base = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR) if img.ndim == 2 else img.copy()
    h, w = base.shape[:2]
    side = min(h, w)
    for attempt in range(20):
        out = base.copy()
        cname = str(rng.choice(list(OVERLAY_COLOURS)))
        col = OVERLAY_COLOURS[cname]
        shrink = 0.85 ** attempt
        length = side * rng.uniform(0.15, 0.25) * shrink
        ang = rng.uniform(0, 2 * np.pi)
        x1, y1 = rng.uniform(0.2, 0.8) * w, rng.uniform(0.2, 0.8) * h
        x0, y0 = x1 - length * np.cos(ang), y1 - length * np.sin(ang)
        thick = max(1, round(side / 128 * shrink))
        cv2.arrowedLine(out, (int(x0), int(y0)), (int(x1), int(y1)), col, thick, cv2.LINE_AA, tipLength=0.3)
        n_chars = int(rng.integers(1, 4))
        text = "".join(rng.choice(list(string.ascii_uppercase + string.digits), n_chars))
        scale = side / 256 * rng.uniform(0.5, 0.9) * shrink
        tx, ty = int(rng.uniform(0.03, 0.6) * w), int(rng.uniform(0.15, 0.95) * h)
        cv2.putText(out, text, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, scale, col, max(1, thick), cv2.LINE_AA)
        frac = float((np.abs(out.astype(np.int16) - base.astype(np.int16)).max(2) > 0).mean())
        if frac <= max_frac:
            return out, {"colour": cname, "text": text, "changed_frac": round(frac, 4)}
    raise RuntimeError("overlay exceeded the area limit 20 times")


def panel(tile: np.ndarray, fillers: list[np.ndarray], rng: np.random.Generator,
          gutter: int = 8) -> tuple[np.ndarray, dict[str, Any]]:
    """Place ``tile`` in one cell of a 1x2, 1x3 or 2x2 grid with white gutters; other cells get ``fillers``.

    Square cells; total width 450-700 px. Returns a BGR image and the layout.
    """
    rows, cols = [(1, 2), (1, 3), (2, 2)][int(rng.integers(0, 3))]
    width = int(rng.integers(450, 701))
    cell = (width - (cols - 1) * gutter) // cols
    height = rows * cell + (rows - 1) * gutter
    canvas = np.full((height, width, 3), 255, np.uint8)
    pos = int(rng.integers(0, rows * cols))
    need = rows * cols - 1
    if len(fillers) < need:
        raise ValueError(f"need {need} fillers, got {len(fillers)}")
    fill_iter = iter(fillers)
    for i in range(rows * cols):
        r, c = divmod(i, cols)
        src = tile if i == pos else next(fill_iter)
        if src.ndim == 2:
            src = cv2.cvtColor(src, cv2.COLOR_GRAY2BGR)
        cell_img = cv2.resize(src, (cell, cell), interpolation=cv2.INTER_AREA)
        y, x = r * (cell + gutter), c * (cell + gutter)
        canvas[y:y + cell, x:x + cell] = cell_img
    return canvas, {"grid": f"{rows}x{cols}", "width": width, "cell": cell, "pos": pos}


# ----------------------------------------------------------------------------- families
def make_copy(family: str, src: np.ndarray, rng: np.random.Generator, level: Any = None,
              fillers: list[np.ndarray] | None = None) -> tuple[bytes, dict[str, Any]]:
    """Create one synthetic copy of the source rendering ``src`` (grey ``uint8``).

    ``level`` selects the balanced sub-level where the family has one (F2: dihedral k in 1..7;
    F3: kept fraction; F4: short side; F6: "g0.6" / "g1.6" / "win"). Returns JPEG bytes and parameters.
    """
    p: dict[str, Any] = {"family": family}
    if family == "F1":
        return encode_jpeg(resize_short(src, 256), 95), p
    if family == "F2":
        k = int(level)
        p["k"] = k
        return encode_jpeg(dihedral(resize_short(src, 256), k), 95), p
    if family == "F3":
        p["keep"] = float(level)
        return encode_jpeg(crop_keep(resize_short(src, 256), float(level), rng), 95), p
    if family == "F4":
        p["short"] = int(level)
        return encode_jpeg(resize_short(src, int(level)), 75), p
    if family == "F5":
        return encode_jpeg(resize_short(src, 256), 30), p
    if family == "F6":
        x = resize_short(src, 256)
        p["intensity"] = str(level)
        x = window_stretch(x) if level == "win" else gamma_u8(x, float(str(level)[1:]))
        return encode_jpeg(x, 95), p
    if family == "F7":
        x, op = overlay(resize_short(src, 256), rng)
        p.update(op)
        return encode_jpeg(x, 95), p
    if family == "F8":
        x, op = panel(resize_short(src, 256), fillers or [], rng)
        p.update(op)
        return encode_jpeg(x, 90), p
    if family == "F9":
        return realistic_chain(src, rng)
    raise ValueError(f"unknown family {family}")


def realistic_chain(src: np.ndarray, rng: np.random.Generator) -> tuple[bytes, dict[str, Any]]:
    """F9: random dihedral + crop 85-95 % + resize to 224 + gamma U(0.8, 1.25) + 50 % overlay + JPEG 75."""
    k = int(rng.integers(0, 8))
    keep = float(rng.uniform(0.85, 0.95))
    g = float(rng.uniform(0.8, 1.25))
    x = crop_keep(dihedral(src, k), keep, rng)
    x = gamma_u8(resize_short(x, 224), g)
    p: dict[str, Any] = {"family": "F9", "k": k, "keep": round(keep, 4), "gamma": round(g, 4), "overlay": False}
    if rng.random() < 0.5:
        x, op = overlay(x, rng)
        p.update(overlay=True, **op)
    return encode_jpeg(x, 75), p
