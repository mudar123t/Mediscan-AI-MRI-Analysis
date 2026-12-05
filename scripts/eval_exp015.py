"""EXP-015: do flip-blind duplicate screens (pHash, pHash + NCC) miss mirrored copies?

Specified in ``project-log/experiments/EXP-015-flip-blind-dedup.md`` before running. Ground truth
is the stored EXP-009 (direct copies) and EXP-012 B (mirrored copies) audits; nothing is re-labelled.

Usage:
    .venv/Scripts/python scripts/eval_exp015.py --out project-log/experiments/EXP-015-flip-blind-dedup
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import imagehash
import numpy as np
import pandas as pd
from PIL import Image

DIHEDRAL = {
    "identity": lambda a: a, "rot90": lambda a: np.rot90(a, 1), "rot180": lambda a: np.rot90(a, 2),
    "rot270": lambda a: np.rot90(a, 3), "flip_lr": np.fliplr, "flip_ud": np.flipud,
    "transpose": lambda a: a.T, "anti_transpose": lambda a: np.rot90(a, 2).T,
}
HAMMING = [4, 6, 8, 10]
PRIMARY_H, NCC_T = 6, 0.95


def phash_bits(imgs: np.ndarray) -> np.ndarray:
    return np.stack([imagehash.phash(Image.fromarray(np.ascontiguousarray(i))).hash.flatten() for i in imgs]).astype(np.uint8)


def thumbs(imgs: np.ndarray) -> np.ndarray:
    """56x56 grayscale thumbnails, mean-centred and L2-normalised, so a dot product is the NCC."""
    x = np.stack([cv2.resize(np.ascontiguousarray(i), (56, 56), interpolation=cv2.INTER_AREA) for i in imgs])
    x = x.reshape(len(imgs), -1).astype(np.float32)
    x -= x.mean(1, keepdims=True)
    return x / (np.linalg.norm(x, axis=1, keepdims=True) + 1e-8)


def wilson(k: int, n: int, z: float = 1.959964) -> list[float]:
    if n == 0:
        return [float("nan"), float("nan")]
    p = k / n
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return [round(float(c - h), 4), round(float(c + h), 4)]


def screen(ext: np.ndarray, hf: np.ndarray, tf: np.ndarray, transforms: list[str]) -> dict[str, np.ndarray]:
    """Per external image: min Hamming over transforms (S1) and whether any pair passes Hamming<=6 and NCC>=0.95 (S2)."""
    n = len(ext)
    hmin = np.full(n, 99, int)
    two = np.zeros(n, bool)
    via = np.empty(n, dtype=object)
    for t in transforms:
        xs = np.stack([DIHEDRAL[t](i) for i in ext])
        d = (phash_bits(xs)[:, None, :] != hf[None, :, :]).sum(2)
        hmin = np.minimum(hmin, d.min(1))
        ncc = thumbs(xs) @ tf.T
        hit = ((d <= PRIMARY_H) & (ncc >= NCC_T)).any(1)
        via[hit & ~two] = t
        two |= hit
    return {"hmin": hmin, "two_stage": two, "via": via}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    fig = np.load("data/processed/figshare_256/images.npy")
    bimg = np.load("data/processed/bdneuro_256/images.npy")
    bmeta = pd.read_csv("data/processed/bdneuro_256/metadata.csv")
    mir = pd.read_csv("project-log/experiments/EXP-012-review-checks/mirrored_flags.csv")
    mir_rows = set(mir.loc[mir["corr"] >= 0.96, "ext_row"])
    flip_amb = set(mir.loc[mir["corr"] < 0.96, "ext_row"])
    group = np.where(bmeta.audit == "duplicate", "direct", np.where(bmeta.audit == "ambiguous", "ambiguous", "clean"))
    group = np.array([("mirrored" if i in mir_rows else "flip_ambiguous" if i in flip_amb else g)
                      for i, g in zip(bmeta.index, group)], dtype=object)
    counts = {g: int((group == g).sum()) for g in ("direct", "mirrored", "clean", "ambiguous", "flip_ambiguous")}
    print("groups", counts)
    assert counts["direct"] == 1682 and counts["mirrored"] == 2296 and counts["clean"] == 733, counts

    hf, tf = phash_bits(fig), thumbs(fig)
    blind = screen(bimg, hf, tf, ["identity"])
    aware = screen(bimg, hf, tf, list(DIHEDRAL))
    res: dict = {"groups": counts, "params": {"hamming_primary": PRIMARY_H, "ncc": NCC_T, "thumb": 56}}
    for g in ("direct", "mirrored", "clean", "ambiguous"):
        m = group == g
        n = int(m.sum())
        r = {"n": n}
        for h in HAMMING:
            k = int((blind["hmin"][m] <= h).sum())
            r[f"S1_pHash<={h}"] = {"k": k, "rate": round(k / n, 4), "wilson95": wilson(k, n)}
        for name, s in (("S2_two_stage", blind), ("S3_two_stage_flip_aware", aware)):
            k = int(s["two_stage"][m].sum())
            r[name] = {"k": k, "rate": round(k / n, 4), "wilson95": wilson(k, n)}
        r["S3_detections_by_transform"] = pd.Series(aware["via"][m & aware["two_stage"]]).value_counts().to_dict()
        r["median_min_hamming_flip_blind"] = float(np.median(blind["hmin"][m]))
        res[g] = r
    mr = res["mirrored"]["S2_two_stage"]
    res["decision"] = ("claim supported: flip-blind two-stage screen misses most mirrored copies"
                       if mr["wilson95"][1] < 0.5 else "claim not supported")
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "results.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
