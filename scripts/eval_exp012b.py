"""EXP-012 B (post-review check): mirrored / rotated duplicates of Figshare slices in the BDNeuro clean set.

Specified in ``project-log/experiments/EXP-012-review-checks.md`` before running. Same 64x64
thumbnails as ``scripts/prepare_bdneuro.py``; the maximum Pearson correlation with all Figshare
slices is taken over the 8 dihedral transforms of each clean BDNeuro image. If images are
flagged, the EXP-009 external results are re-reported on the clean images that are not flagged.

Usage:
    .venv/Scripts/python scripts/eval_exp012b.py --out project-log/experiments/EXP-012-review-checks
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from mediscan import policy_eval as pe
from mediscan.metrics import cls as clsm
from mediscan.stats import paired_stat_bootstrap

DIHEDRAL = {
    "identity": lambda a: a, "rot90": lambda a: np.rot90(a, 1), "rot180": lambda a: np.rot90(a, 2),
    "rot270": lambda a: np.rot90(a, 3), "flip_lr": np.fliplr, "flip_ud": np.flipud,
    "transpose": lambda a: a.T, "anti_transpose": lambda a: np.rot90(a, 2).T,
}


def emb(a: np.ndarray) -> np.ndarray:
    """Exactly as prepare_bdneuro.py: 64x64 INTER_AREA, mean-centred, L2-normalised."""
    x = np.stack([cv2.resize(np.ascontiguousarray(i), (64, 64), interpolation=cv2.INTER_AREA) for i in a])
    x = x.reshape(len(a), -1).astype(np.float32)
    x -= x.mean(1, keepdims=True)
    return x / (np.linalg.norm(x, axis=1, keepdims=True) + 1e-8)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", required=True)
    ap.add_argument("--exp006", default="project-log/experiments/EXP-006-router/results.json")
    ap.add_argument("--n-boot", type=int, default=2000)
    args = ap.parse_args()
    out_dir = Path(args.out)
    t_dup, t_amb = 0.96, 0.90

    fig = np.load("data/processed/figshare_256/images.npy")
    fmeta = pd.read_csv("data/processed/figshare_256/metadata.csv", dtype={"pid": str})
    bmeta = pd.read_csv("data/processed/bdneuro_256/metadata.csv")
    bimg = np.load("data/processed/bdneuro_256/images.npy")
    clean = bmeta.index[bmeta.audit == "clean"].to_numpy()
    ef = emb(fig)

    best = np.full(len(clean), -1.0)
    best_t = np.empty(len(clean), dtype=object)
    best_row = np.zeros(len(clean), int)
    ident = None
    for name, fn in DIHEDRAL.items():
        c = emb(np.stack([fn(bimg[i]) for i in clean])) @ ef.T
        m, r = c.max(1), c.argmax(1)
        if name == "identity":
            ident = m
            continue
        upd = m > best
        best[upd], best_t[upd], best_row[upd] = m[upd], name, r[upd]
    assert ident is not None and float(ident.max()) < t_amb, f"identity check failed: max {ident.max():.4f}"

    flag = np.where(best >= t_dup, "mirrored_duplicate", np.where(best >= t_amb, "mirrored_ambiguous", "clean"))
    cls_names = bmeta.loc[clean, "class_name"].to_numpy()
    res: dict = {"identity_max_corr": float(ident.max()), "nonidentity_max_corr": float(best.max()),
                 "counts": pd.Series(flag).value_counts().to_dict(),
                 "counts_by_class": pd.crosstab(flag, cls_names).to_dict()}
    flagged = flag != "clean"
    if flagged.any():
        fl = pd.DataFrame({"ext_row": clean[flagged], "corr": best[flagged], "transform": best_t[flagged],
                           "fig_row": best_row[flagged], "fig_pid": fmeta.pid.to_numpy()[best_row[flagged]],
                           "fig_label": fmeta.class_name.to_numpy()[best_row[flagged]], "ext_label": cls_names[flagged]})
        fl.to_csv(out_dir / "mirrored_flags.csv", index=False)
        res["flagged_transforms"] = fl["transform"].value_counts().to_dict()
        res["flagged_patients"] = int(fl.fig_pid.nunique())
        res["flagged_label_agreement"] = float((fl.fig_label.astype(str).str.lower() == fl.ext_label.astype(str).str.lower()).mean())
    print(json.dumps({k: v for k, v in res.items()}, indent=1, default=str))

    # ---- re-report EXP-009 on the non-flagged clean images ----------------------------------
    if flagged.any():
        keep_rows = set(clean[~flagged].tolist())
        score = json.loads(Path(args.exp006).read_text(encoding="utf-8"))["score"]
        frames = {k: pe.load_fold_frames(k, Path("runs"), [score.split(":")[0]]) for k in range(5)}
        ext = {}
        for k in range(5):
            params = pe.fit_params(frames[k]["val"], score)
            d = pe.apply_params(params, pd.read_csv(Path("runs") / "exp009_external" / f"fold{k}.csv"))
            pol = pe.policies(d)
            y = d.y.to_numpy()
            m = d.ext_row.isin(keep_rows).to_numpy()
            ext[f"fold{k}"] = {}
            for name in ("full+MSP", "crop32+MSP", "router", "oracle-router"):
                pred = pol[name][0]
                ext[f"fold{k}"][name] = {
                    "all_clean": float(clsm.balanced_accuracy_c(clsm.confusion(y, pred))),
                    "not_flagged": float(clsm.balanced_accuracy_c(clsm.confusion(y[m], pred[m]))),
                    "n_all": int(len(y)), "n_kept": int(m.sum())}
        summary = {name: {s: float(np.mean([ext[f"fold{k}"][name][s] for k in range(5)])) for s in ("all_clean", "not_flagged")}
                   for name in ("full+MSP", "crop32+MSP", "router", "oracle-router")}
        res["external_refiltered"] = {"per_fold": ext, "fold_mean": summary}
        print(json.dumps(summary, indent=1))
    (out_dir / "results_b.json").write_text(json.dumps(res, indent=1, default=str), encoding="utf-8")


if __name__ == "__main__":
    main()
