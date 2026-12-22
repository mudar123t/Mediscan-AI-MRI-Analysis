"""EXP-024: image-level (not patient-disjoint) folds matched to the cvind folds.

For every class c and cvind fold k, n_kc = number of class-c slices in fold k. The
class-c slices are shuffled with ``numpy.random.default_rng(seed)`` and n_kc of them go
to image fold k, so each image fold has the slice count and class counts of cvind fold k
while patients cross folds. Rotation as ``mediscan.data.splits``: test k, val (k+1) % 5.

Usage:
    .venv/Scripts/python scripts/make_image_splits.py --seeds 1 2 3
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from mediscan.data.splits import N_FOLDS, Split, assert_row_partition, save_split


def image_folds(meta: pd.DataFrame, seed: int) -> np.ndarray:
    """Image-fold index per metadata row, matched to cvind on fold size and class counts."""
    rng = np.random.default_rng(seed)
    out = np.full(len(meta), -1)
    for c in sorted(meta.class_index.unique()):
        rows = meta.index[meta.class_index == c].to_numpy()
        rows = rows[rng.permutation(len(rows))]
        start = 0
        for k in range(N_FOLDS):
            n = int(((meta.fold == k) & (meta.class_index == c)).sum())
            out[rows[start:start + n]] = k
            start += n
        assert start == len(rows)
    assert (out >= 0).all()
    return out


def splits_from_folds(fold: np.ndarray) -> list[Split]:
    rows = np.arange(len(fold))
    res = []
    for k in range(N_FOLDS):
        v = (k + 1) % N_FOLDS
        res.append(Split(test_fold=k, val_fold=v,
                         train=sorted(int(i) for i in rows[(fold != k) & (fold != v)]),
                         val=sorted(int(i) for i in rows[fold == v]),
                         test=sorted(int(i) for i in rows[fold == k])))
    return res


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seeds", type=int, nargs="+", required=True)
    ap.add_argument("--processed", default="data/processed/figshare_256")
    ap.add_argument("--out-root", default="data")
    ap.add_argument("--hashes", default="project-log/experiments/EXP-024-image-vs-patient-split/split_hashes.json")
    a = ap.parse_args()
    meta = pd.read_csv(Path(a.processed) / "metadata.csv", dtype={"pid": str})
    hashes: dict[str, str] = {}
    for s in a.seeds:
        fold = image_folds(meta, s)
        for sp in splits_from_folds(fold):
            assert_row_partition(meta, sp)
            p = Path(a.out_root) / f"splits_image_s{s}" / f"figshare_fold{sp.test_fold}.json"
            save_split(sp, p)
            hashes[str(p).replace("\\", "/")] = hashlib.sha256(p.read_bytes()).hexdigest()
        cross = int((meta.assign(f=fold).groupby("pid").f.nunique() > 1).sum())
        print(f"seed {s}: {cross} of {meta.pid.nunique()} patient IDs span more than one image fold")
        hashes[f"seed{s}_ids_spanning_folds"] = str(cross)
    Path(a.hashes).write_text(json.dumps(hashes, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
