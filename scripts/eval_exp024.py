"""EXP-024: image-level vs patient-level split (ResNet-18, full image, EXP-003 recipe).

Specified in ``project-log/experiments/EXP-024-image-vs-patient-split.md`` before training.

Usage:
    .venv/Scripts/python scripts/eval_exp024.py --out project-log/experiments/EXP-024-image-vs-patient-split/results.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from mediscan.calibration import fit_temperature
from mediscan.data.figshare import CLASS_NAMES
from mediscan.metrics import cls as clsm
from mediscan.stats import paired_stat_bootstrap

RUNS = Path("runs")
ARMS = {"A_patient": ("exp003_r18_full", "data/splits"),
        "B_image_s1": ("exp024_r18_full_imgsplit_s1", "data/splits_image_s1"),
        "B_image_s2": ("exp024_r18_full_imgsplit_s2", "data/splits_image_s2"),
        "B_image_s3": ("exp024_r18_full_imgsplit_s3", "data/splits_image_s3")}


def load_arm(run: str, splits: str, meta: pd.DataFrame) -> dict:
    """Pooled out-of-fold test logits in metadata row order, temperature-scaled per fold on validation."""
    n = len(meta)
    logits, ts, y = np.zeros((n, 3)), np.zeros((n, 3)), np.full(n, -1)
    exposed = np.zeros(n, bool)
    epochs = []
    for k in range(5):
        d = RUNS / run / f"fold{k}"
        val, te = np.load(d / "logits_val_gt.npz"), np.load(d / "logits_test_gt.npz")
        t = fit_temperature(val["logits"], val["labels"])
        r = te["rows"]
        logits[r], ts[r], y[r] = te["logits"], te["logits"] / t, te["labels"]
        sp = json.loads((Path(splits) / f"figshare_fold{k}.json").read_text(encoding="utf-8"))
        assert sorted(sp["test"]) == sorted(r.tolist())
        train_pids = set(meta.pid[sp["train"]])
        exposed[r] = meta.pid[r].isin(train_pids).to_numpy()
        epochs.append(json.loads((d / "summary.json").read_text(encoding="utf-8"))["best_epoch"])
    assert (y >= 0).all() and (y == meta.class_index.to_numpy()).all()
    return {"logits": logits, "ts": ts, "y": y, "exposed": exposed, "best_epochs": epochs}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n-boot", type=int, default=2000)
    a = ap.parse_args()
    meta = pd.read_csv("data/processed/figshare_256/metadata.csv", dtype={"pid": str})
    names = list(CLASS_NAMES)
    arms = {k: load_arm(run, sp, meta) for k, (run, sp) in ARMS.items()}
    preds = {k: v["logits"].argmax(1) for k, v in arms.items()}
    y = arms["A_patient"]["y"]
    bs = [k for k in arms if k.startswith("B_")]

    def stat(idx: np.ndarray) -> dict:
        o = {k: float(clsm.balanced_accuracy_c(clsm.confusion(y[idx], p[idx]))) for k, p in preds.items()}
        for b in bs:
            o[f"{b} - A_patient"] = o[b] - o["A_patient"]
        o["mean(B) - A_patient"] = float(np.mean([o[f"{b} - A_patient"] for b in bs]))
        return o

    out: dict = {"balanced_accuracy": paired_stat_bootstrap(meta.pid.to_numpy(), stat, n_boot=a.n_boot),
                 "arms": {}}
    for k, v in arms.items():
        m = clsm.all_metrics(v["logits"], y, names)
        mts = clsm.all_metrics(v["ts"], y, names)
        out["arms"][k] = {"run": ARMS[k][0], "accuracy": m["accuracy"], "balanced_accuracy": m["balanced_accuracy"],
                          "recall_per_class": m["recall"],
                          "ece_raw": m["ece"], "ece_ts": mts["ece"],
                          "exposed_test_share": float(v["exposed"].mean()), "best_epochs": v["best_epochs"]}
    Path(a.out).write_text(json.dumps(out, indent=1, default=float), encoding="utf-8")
    for k, x in out["balanced_accuracy"].items():
        print(f"{k:24s} {x['estimate']:.4f} [{x['ci_low']:.4f}, {x['ci_high']:.4f}]")
    for k, x in out["arms"].items():
        print(k, {kk: (round(vv, 4) if isinstance(vv, float) else vv) for kk, vv in x.items() if kk != "run"})


if __name__ == "__main__":
    main()
