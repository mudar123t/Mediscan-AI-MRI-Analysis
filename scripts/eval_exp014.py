"""EXP-014: averaging baseline (mean of crop32 and full calibrated probabilities) and referral under shift.

Specified in ``project-log/experiments/EXP-014-averaging-baseline.md`` before running. CPU only,
from stored outputs (EXP-006 clean, EXP-008 shift, EXP-009 external with the EXP-012 B filter).

Usage:
    .venv/Scripts/python scripts/eval_exp014.py --out project-log/experiments/EXP-014-averaging-baseline
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from mediscan import policy_eval as pe
from mediscan.corrupt import KINDS
from mediscan.metrics import cls as clsm
from mediscan.metrics import selective as sel
from mediscan.stats import paired_stat_bootstrap

POL = ("full", "crop32", "router", "average")


def with_average(params: dict, df: pd.DataFrame) -> pd.DataFrame:
    d = pe.apply_params(params, df)
    P = {v: clsm.softmax(pe.logits(df, v) / params["temps"][v]) for v in ("crop32", "full")}
    pa = 0.5 * (P["crop32"] + P["full"])
    d["pred_average"], d["conf_average"] = pa.argmax(1), pa.max(1)
    return d


def arrays(d: pd.DataFrame) -> dict:
    return {p: (d[f"pred_{p}"].to_numpy(), d[f"conf_{p}"].to_numpy()) for p in POL}


def metrics(pol: dict, y: np.ndarray, idx: np.ndarray) -> dict:
    o = {}
    for p, (pred, conf) in pol.items():
        o[f"{p}|bal_acc"] = float(clsm.balanced_accuracy_c(clsm.confusion(y[idx], pred[idx])))
        o[f"{p}|aurc"] = sel.aurc(conf[idx], pred[idx] == y[idx])
    return o


def diffs(o: dict, sfx: str = "") -> None:
    for b in ("router", "crop32", "full"):
        for m in ("bal_acc", "aurc"):
            o[f"average - {b}|{m}{sfx}"] = o[f"average|{m}{sfx}"] - o[f"{b}|{m}{sfx}"]


def fmt(v: dict) -> str:
    return f"{v['estimate']:+.4f} [{v['ci_low']:+.4f}, {v['ci_high']:+.4f}]"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n-boot", type=int, default=2000)
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    runs = Path("runs")
    score = json.loads(Path("project-log/experiments/EXP-006-router/results.json").read_text(encoding="utf-8"))["score"]
    meta = pd.read_csv("data/processed/figshare_256/metadata.csv", dtype={"pid": str})
    frames = {k: pe.load_fold_frames(k, runs, [score.split(":")[0]]) for k in range(5)}
    params = {k: pe.fit_params(frames[k]["val"], score) for k in range(5)}
    res: dict = {}

    # ---- in distribution
    te = pd.concat([with_average(params[k], frames[k]["test"]) for k in range(5)], ignore_index=True)
    pol, y = arrays(te), te.y.to_numpy()

    def stat_id(idx):
        o = metrics(pol, y, idx)
        diffs(o)
        return o

    res["in_distribution"] = paired_stat_bootstrap(meta.loc[te.row, "pid"].to_numpy(), stat_id, n_boot=args.n_boot)
    print("In distribution:")
    for k, v in res["in_distribution"].items():
        print(f"  {k:30s} {fmt(v)}")

    # ---- shift
    conds = ["clean_s0"] + [f"{kd}_s{s}" for kd in KINDS for s in (1, 2, 3)]
    per = {}
    ref = {}
    for c in conds:
        d = pd.concat([with_average(params[k], pd.read_csv(runs / "exp008_shift" / f"{c}_fold{k}.csv")) for k in range(5)],
                      ignore_index=True).sort_values("row").reset_index(drop=True)
        per[c] = (arrays(d), d.y.to_numpy(), d.row.to_numpy())
        ref[c] = {}
        for a in (0.1, 0.05):
            for p in ("router", "crop32", "full"):
                size, cov = d[f"cp{a}_{p}_size"].to_numpy(), d[f"cp{a}_{p}_covered"].to_numpy().astype(bool)
                ans = size == 1
                pred = d[f"pred_{p}"].to_numpy()
                ref[c][f"{p}@{a}"] = {"coverage": float(cov.mean()), "referral": float(1 - ans.mean()),
                                      "acc_answered": float((pred[ans] == d.y.to_numpy()[ans]).mean()),
                                      "acc_all": float((pred == d.y.to_numpy()).mean())}
    rows0 = per[conds[0]][2]
    assert all((v[2] == rows0).all() for v in per.values())

    def stat_shift(idx):
        o = {}
        m = {c: metrics(per[c][0], per[c][1], idx) for c in conds}
        for p in POL:
            ba = np.array([m[c][f"{p}|bal_acc"] for c in conds])
            au = np.array([m[c][f"{p}|aurc"] for c in conds])
            o[f"{p}|bal_acc@worst"], o[f"{p}|bal_acc@mean"] = float(ba.min()), float(ba.mean())
            o[f"{p}|aurc@worst"], o[f"{p}|aurc@mean"] = float(au.max()), float(au.mean())
        for s in ("@worst", "@mean"):
            diffs(o, s)
        return o

    res["shift_summary"] = paired_stat_bootstrap(meta.loc[rows0, "pid"].to_numpy(), stat_shift, n_boot=args.n_boot)
    res["shift_per_condition_point"] = {c: metrics(per[c][0], per[c][1], np.arange(len(per[c][1]))) for c in conds}
    res["referral_under_shift"] = ref
    print("\nShift summary:")
    for k, v in res["shift_summary"].items():
        print(f"  {k:36s} {fmt(v)}")

    # ---- external (733)
    drop = set(pd.read_csv("project-log/experiments/EXP-012-review-checks/mirrored_flags.csv").ext_row)
    ext = {}
    for k in range(5):
        d = with_average(params[k], pd.read_csv(runs / "exp009_external" / f"fold{k}.csv"))
        d = d[~d.ext_row.isin(drop)].reset_index(drop=True)
        pe_, ye = arrays(d), d.y.to_numpy()

        def stat_e(idx, pe_=pe_, ye=ye):
            o = metrics(pe_, ye, idx)
            diffs(o)
            return o

        ext[f"fold{k}"] = paired_stat_bootstrap(d.ext_row.to_numpy(), stat_e, n_boot=args.n_boot)
        ext[f"fold{k}"]["crop_share"] = float(d.used_crop.mean())
    res["external"] = ext
    res["external_fold_mean"] = {f"{p}|{m}": float(np.mean([ext[f'fold{k}'][f'{p}|{m}']['estimate'] for k in range(5)]))
                                 for p in POL for m in ("bal_acc", "aurc")}
    print("\nExternal per fold (bal. acc): full / crop32 / router / average; average - router")
    for k in range(5):
        e = ext[f"fold{k}"]
        print(f"  fold{k} crop {e['crop_share']:.2f}  " + " / ".join(f"{e[f'{p}|bal_acc']['estimate']:.3f}" for p in POL)
              + f"   {fmt(e['average - router|bal_acc'])}")
    print(" fold mean:", {k: round(v, 4) for k, v in res["external_fold_mean"].items()})
    print("\nReferral under shift (alpha 0.1, router): condition coverage / referral / acc answered / acc all")
    for c in conds:
        r = ref[c]["router@0.1"]
        print(f"  {c:9s} {r['coverage']:.3f} / {r['referral']:.3f} / {r['acc_answered']:.3f} / {r['acc_all']:.3f}")
    (out / "results.json").write_text(json.dumps(res, indent=1, default=float), encoding="utf-8")


if __name__ == "__main__":
    main()
