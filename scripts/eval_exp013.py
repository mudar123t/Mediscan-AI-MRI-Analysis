"""EXP-013 (second thesis review): random-router control, per-class results, val-only margin choice.

Specified in ``project-log/experiments/EXP-013-review2-controls.md`` before running. CPU only,
from stored outputs (EXP-006 clean, EXP-008 shift, EXP-009 external with the EXP-012 B filter,
EXP-003 run summaries).

Usage:
    .venv/Scripts/python scripts/eval_exp013.py --out project-log/experiments/EXP-013-review2-controls
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from mediscan import policy_eval as pe
from mediscan.corrupt import KINDS
from mediscan.stats import paired_stat_bootstrap

CLASSES = ("meningioma", "glioma", "pituitary")


def bal_acc(y: np.ndarray, pred: np.ndarray, k: int = 3) -> float:
    return float(np.mean([np.mean(pred[y == c] == c) for c in range(k) if np.any(y == c)]))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", required=True)
    ap.add_argument("--draws", type=int, default=1000)
    ap.add_argument("--n-boot", type=int, default=2000)
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    runs = Path("runs")
    score = json.loads(Path("project-log/experiments/EXP-006-router/results.json").read_text(encoding="utf-8"))["score"]
    meta = pd.read_csv("data/processed/figshare_256/metadata.csv", dtype={"pid": str})
    frames = {k: pe.load_fold_frames(k, runs, [score.split(":")[0]]) for k in range(5)}
    params = {k: pe.fit_params(frames[k]["val"], score) for k in range(5)}
    res: dict = {"score": score}

    # ---------------- (a) random-router control --------------------------------------------
    conds = ["clean_s0"] + [f"{kd}_s{s}" for kd in KINDS for s in (1, 2, 3)]
    data = {}  # cond -> list over folds of (y, pred_crop, pred_full, used_crop, pred_router)
    for c in conds:
        per = []
        for k in range(5):
            d = pe.apply_params(params[k], pd.read_csv(runs / "exp008_shift" / f"{c}_fold{k}.csv"))
            per.append((d.y.to_numpy(), d.pred_crop32.to_numpy(), d.pred_full.to_numpy(),
                        d.used_crop.to_numpy(), d.pred_router.to_numpy()))
        data[c] = per

    def pooled(c: str, which: str) -> float:
        ys = np.concatenate([p[0] for p in data[c]])
        idx = {"crop": 1, "full": 2, "router": 4}[which]
        return bal_acc(ys, np.concatenate([p[idx] for p in data[c]]))

    router = {c: pooled(c, "router") for c in conds}
    r_worst, r_mean = min(router.values()), float(np.mean(list(router.values())))
    rand_worst, rand_mean, rand_clean = [], [], []
    for dr in range(args.draws):
        rng = np.random.default_rng([13, dr])
        vals = []
        for c in conds:
            ys, ps = [], []
            for (y, pc, pf, used, _) in data[c]:
                n = int(used.sum())
                sel = np.zeros(len(y), bool)
                sel[rng.choice(len(y), size=n, replace=False)] = True
                ys.append(y)
                ps.append(np.where(sel, pc, pf))
            vals.append(bal_acc(np.concatenate(ys), np.concatenate(ps)))
        rand_worst.append(min(vals))
        rand_mean.append(float(np.mean(vals)))
        rand_clean.append(vals[0])
    rw, rm, rc = map(np.array, (rand_worst, rand_mean, rand_clean))

    def summ(arr: np.ndarray, val: float) -> dict:
        return {"router": val, "random_mean": float(arr.mean()), "random_p2.5": float(np.quantile(arr, 0.025)),
                "random_p97.5": float(np.quantile(arr, 0.975)), "p_random_ge_router": float(np.mean(arr >= val))}

    res["a_shift"] = {"worst": summ(rw, r_worst), "mean": summ(rm, r_mean), "clean": summ(rc, router["clean_s0"]),
                      "fixed_views": {"crop_worst": min(pooled(c, "crop") for c in conds),
                                      "full_worst": min(pooled(c, "full") for c in conds),
                                      "crop_mean": float(np.mean([pooled(c, "crop") for c in conds])),
                                      "full_mean": float(np.mean([pooled(c, "full") for c in conds]))}}

    # external, 733 images (EXP-012 B filter), crop share matched per fold
    drop = set(pd.read_csv("project-log/experiments/EXP-012-review-checks/mirrored_flags.csv").ext_row)
    ext = []
    for k in range(5):
        d = pe.apply_params(params[k], pd.read_csv(runs / "exp009_external" / f"fold{k}.csv"))
        d = d[~d.ext_row.isin(drop)].reset_index(drop=True)
        ext.append((d.y.to_numpy(), d.pred_crop32.to_numpy(), d.pred_full.to_numpy(), d.used_crop.to_numpy(), d.pred_router.to_numpy()))
    ext_router = float(np.mean([bal_acc(e[0], e[4]) for e in ext]))
    ext_rand = []
    for dr in range(args.draws):
        rng = np.random.default_rng([13, 1, dr])
        accs = []
        for (y, pc, pf, used, _) in ext:
            sel = np.zeros(len(y), bool)
            sel[rng.choice(len(y), size=int(used.sum()), replace=False)] = True
            accs.append(bal_acc(y, np.where(sel, pc, pf)))
        ext_rand.append(float(np.mean(accs)))
    res["a_external"] = summ(np.array(ext_rand), ext_router)

    # per-fold table (clean test)
    pf_rows = []
    for k in range(5):
        y, pc, pf, used, pr = data["clean_s0"][k]
        pf_rows.append({"fold": k, "tau": params[k]["tau1"], "val_crop_share": params[k]["frac_crop_val"],
                        "test_crop_share": float(used.mean()), "router": bal_acc(y, pr), "crop32": bal_acc(y, pc),
                        "full": bal_acc(y, pf)})
    res["a_per_fold"] = pf_rows

    # ---------------- (b) per-class results, clean test ---------------------------------------
    te = pd.concat([pe.apply_params(params[k], frames[k]["test"]) for k in range(5)], ignore_index=True)
    y = te.y.to_numpy()
    preds = {"crop32": te.pred_crop32.to_numpy(), "full": te.pred_full.to_numpy(), "router": te.pred_router.to_numpy()}
    res["b_confusion"] = {p: pd.crosstab(pd.Series(y, name="true"), pd.Series(v, name="pred")).values.tolist() for p, v in preds.items()}
    res["b_class_order"] = list(CLASSES)

    def stat(idx: np.ndarray) -> dict:
        o = {}
        for p, v in preds.items():
            for c, name in enumerate(CLASSES):
                m = y[idx] == c
                o[f"{p}|recall_{name}"] = float(np.mean(v[idx][m] == c)) if m.any() else float("nan")
        for c, name in enumerate(CLASSES):
            for b in ("crop32", "full"):
                o[f"router - {b}|recall_{name}"] = o[f"router|recall_{name}"] - o[f"{b}|recall_{name}"]
        return o

    res["b_recall"] = paired_stat_bootstrap(meta.loc[te.row, "pid"].to_numpy(), stat, n_boot=args.n_boot)

    # ---------------- (c) validation-only margin choice -----------------------------------------
    views = ["masked", "crop0", "crop8", "crop16", "crop32", "full"]
    val = {v: [json.loads((runs / f"exp003_r18_{v}" / f"fold{k}" / "summary.json").read_text())["best_val_balanced_accuracy"]
               for k in range(5)] for v in views}
    res["c_val_bal_acc"] = {v: {"mean": float(np.mean(a)), "per_fold": a} for v, a in val.items()}
    crops = ["crop0", "crop8", "crop16", "crop32"]
    res["c_best_crop_by_val"] = max(crops, key=lambda v: np.mean(val[v]))

    (out / "results.json").write_text(json.dumps(res, indent=1, default=float), encoding="utf-8")
    print(json.dumps({k: res[k] for k in ("a_shift", "a_external", "a_per_fold", "c_val_bal_acc", "c_best_crop_by_val")}, indent=1, default=float))
    print("confusion (rows true men/gli/pit):", json.dumps(res["b_confusion"]))
    for k, v in res["b_recall"].items():
        print(f"  {k:34s} {v['estimate']:+.3f} [{v['ci_low']:+.3f}, {v['ci_high']:+.3f}]")


if __name__ == "__main__":
    main()
