"""EXP-014 follow-up (ADR-0011): conformal referral of the delivered averaging policy.

Post-hoc reporting for the policy chosen in ADR-0011 (no new rule; the same LAC procedure as
EXP-007, fitted on each fold's validation set). Clean test (pooled, per class) and the 13 EXP-008
conditions. Descriptive, no CIs.

Usage:
    .venv/Scripts/python scripts/eval_exp014b.py --out project-log/experiments/EXP-014-averaging-baseline
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from mediscan import policy_eval as pe
from mediscan.corrupt import KINDS


def summary(d: pd.DataFrame, a: float, p: str = "average") -> dict:
    size, cov = d[f"cp{a}_{p}_size"].to_numpy(), d[f"cp{a}_{p}_covered"].to_numpy().astype(bool)
    y, pred = d.y.to_numpy(), d[f"pred_{p}"].to_numpy()
    ans = size == 1
    return {"coverage": float(cov.mean()), "coverage_per_class": [float(cov[y == c].mean()) for c in range(3)],
            "referral": float(1 - ans.mean()), "empty_sets": float((size == 0).mean()),
            "acc_answered": float((pred[ans] == y[ans]).mean()), "acc_all": float((pred == y).mean())}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    runs = Path("runs")
    score = json.loads(Path("project-log/experiments/EXP-006-router/results.json").read_text(encoding="utf-8"))["score"]
    frames = {k: pe.load_fold_frames(k, runs, [score.split(":")[0]]) for k in range(5)}
    params = {k: pe.fit_params(frames[k]["val"], score) for k in range(5)}
    te = pd.concat([pe.apply_params(params[k], frames[k]["test"]) for k in range(5)], ignore_index=True)
    res = {"clean": {f"{a}": summary(te, a) for a in (0.1, 0.05)}, "shift_alpha0.1": {}}
    for c in ["clean_s0"] + [f"{kd}_s{s}" for kd in KINDS for s in (1, 2, 3)]:
        d = pd.concat([pe.apply_params(params[k], pd.read_csv(runs / "exp008_shift" / f"{c}_fold{k}.csv")) for k in range(5)])
        res["shift_alpha0.1"][c] = summary(d, 0.1)
    out = Path(args.out) / "results_conformal_average.json"
    out.write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(json.dumps(res["clean"], indent=1))
    for c, r in res["shift_alpha0.1"].items():
        print(f"{c:9s} cov {r['coverage']:.3f} ref {r['referral']:.3f} acc_ans {r['acc_answered']:.3f} acc_all {r['acc_all']:.3f}")


if __name__ == "__main__":
    main()
