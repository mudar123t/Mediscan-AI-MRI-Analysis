"""EXP-012 B follow-up: CIs on the BDNeuro images left after the mirrored-duplicate filter.

Reads ``mirrored_flags.csv`` written by eval_exp012b.py. Image-level bootstrap (no patient IDs),
paired across policies, per fold model set; plus the flagged-correlation summary and the
flipped-Figshare between-patient control (the threshold check).

Usage:
    .venv/Scripts/python scripts/eval_exp012b_ci.py --out project-log/experiments/EXP-012-review-checks
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from mediscan import policy_eval as pe
from mediscan.metrics import cls as clsm
from mediscan.metrics import selective as sel
from mediscan.stats import paired_stat_bootstrap

POL = ("full+MSP", "crop32+MSP", "router", "oracle-router")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n-boot", type=int, default=2000)
    args = ap.parse_args()
    out = Path(args.out)
    flags = pd.read_csv(out / "mirrored_flags.csv")
    drop = set(flags.ext_row.tolist())
    score = json.loads(Path("project-log/experiments/EXP-006-router/results.json").read_text(encoding="utf-8"))["score"]
    frames = {k: pe.load_fold_frames(k, Path("runs"), [score.split(":")[0]]) for k in range(5)}
    res: dict = {"flagged_corr": {"n": int(len(flags)), "n_ge_0.99": int((flags["corr"] >= 0.99).sum()),
                                  "median": float(flags["corr"].median()), "min": float(flags["corr"].min())}}
    per = {}
    for k in range(5):
        d = pe.apply_params(pe.fit_params(frames[k]["val"], score), pd.read_csv(Path("runs") / "exp009_external" / f"fold{k}.csv"))
        d = d[~d.ext_row.isin(drop)].reset_index(drop=True)
        pol, y = pe.policies(d), d.y.to_numpy()

        def stat(idx, pol=pol, y=y):
            o = {}
            for p in POL:
                pred, conf = pol[p]
                o[f"{p}|bal_acc"] = float(clsm.balanced_accuracy_c(clsm.confusion(y[idx], pred[idx])))
                o[f"{p}|aurc"] = sel.aurc(conf[idx], pred[idx] == y[idx])
            for b in ("crop32+MSP", "full+MSP"):
                for m in ("bal_acc", "aurc"):
                    o[f"router - {b}|{m}"] = o[f"router|{m}"] - o[f"{b}|{m}"]
            o["crop32 - full|bal_acc"] = o["crop32+MSP|bal_acc"] - o["full+MSP|bal_acc"]
            return o

        per[f"fold{k}"] = paired_stat_bootstrap(d.ext_row.to_numpy(), stat, n_boot=args.n_boot)
        per[f"fold{k}"]["n"] = int(len(d))
        per[f"fold{k}"]["crop_share"] = float(d.used_crop.mean())
        per[f"fold{k}"]["class_counts"] = {int(c): int(n) for c, n in zip(*np.unique(y, return_counts=True))}
    res["per_fold"] = per
    keys = [k for k in per["fold0"] if "|" in k]
    res["fold_mean"] = {k: float(np.mean([per[f"fold{i}"][k]["estimate"] for i in range(5)])) for k in keys}
    for i in range(5):
        p = per[f"fold{i}"]
        print(f"fold{i} n={p['n']} crop={p['crop_share']:.2f}  " + "  ".join(
            f"{k} {p[k]['estimate']:+.3f} [{p[k]['ci_low']:+.3f},{p[k]['ci_high']:+.3f}]"
            for k in ("crop32+MSP|bal_acc", "router|bal_acc", "full+MSP|bal_acc", "router - crop32+MSP|bal_acc", "router - full+MSP|bal_acc")))
    print(json.dumps({k: round(v, 4) for k, v in res["fold_mean"].items()}, indent=1))
    print(res["flagged_corr"])
    (out / "results_b_ci.json").write_text(json.dumps(res, indent=1, default=float), encoding="utf-8")


if __name__ == "__main__":
    main()
