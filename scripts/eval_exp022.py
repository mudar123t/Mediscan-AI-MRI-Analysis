"""EXP-022: external results on the 374 truly clean BDNeuro images (C1) and cvind fold-leakage sensitivity (C2).

Specified in ``project-log/experiments/EXP-022-ground-truth-corrections.md`` before running. CPU only,
from stored outputs.

Usage:
    .venv/Scripts/python scripts/eval_exp022.py --out project-log/experiments/EXP-022-ground-truth-corrections
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from eval_exp014 import POL, arrays, with_average
from mediscan import policy_eval as pe
from mediscan.metrics import cls as clsm
from mediscan.metrics import selective as sel
from mediscan.stats import paired_stat_bootstrap

RUNS = Path("runs")
E16 = Path("project-log/experiments/EXP-016-detector-validation")
GROUPS = [{"111710", "97793"}, {"97607", "97737"}, {"MR026175C", "MR026175E"},
          {"MR029209E", "MR029209G", "MR029209I"}, {"MR040240B", "MR040240D"}, {"MR050687", "MR050687C"},
          {"MR053110B", "MR053110E"}]
UNSURE = {"MR024780B", "MR024780D"}


def fmt(v: dict) -> str:
    return f"{v['estimate']:.4f} [{v['ci_low']:.4f}, {v['ci_high']:.4f}]"


def recall(y: np.ndarray, p: np.ndarray) -> list[float]:
    c = clsm.confusion(y, p)
    return [float(c[i, i] / c[i].sum()) if c[i].sum() else float("nan") for i in range(3)]


# ============================================================================ C1
def c1(params: dict, n_boot: int) -> dict:
    db = pd.read_csv("outputs/exp016/db.csv")
    removed = set(json.loads((E16 / "thresholds_repair.json").read_text())["removed_db_ids"])
    bd = db[db.source == "bdneuro"]
    all733 = set(bd.src_row)
    rem359 = set(bd.src_row[bd.db_id.isin(removed)])
    sets = {"R374": all733 - rem359, "R359": rem359, "R733": all733}
    assert len(sets["R374"]) == 374 and len(sets["R359"]) == 359 and len(all733) == 733
    out: dict = {}
    for name, keep in sets.items():
        per = {}
        for k in range(5):
            d = with_average(params[k], pd.read_csv(RUNS / "exp009_external" / f"fold{k}.csv"))
            d = d[d.ext_row.isin(keep)].reset_index(drop=True)
            assert len(d) == len(keep)
            pol, y = arrays(d), d.y.to_numpy()

            def stat(idx, pol=pol, y=y):
                o = {}
                for p, (pred, conf) in pol.items():
                    o[f"{p}|bal_acc"] = float(clsm.balanced_accuracy_c(clsm.confusion(y[idx], pred[idx])))
                    o[f"{p}|aurc"] = sel.aurc(conf[idx], pred[idx] == y[idx])
                for a, b in (("average", "crop32"), ("average", "full"), ("crop32", "full")):
                    o[f"{a} - {b}|bal_acc"] = o[f"{a}|bal_acc"] - o[f"{b}|bal_acc"]
                return o

            per[f"fold{k}"] = paired_stat_bootstrap(d.ext_row.to_numpy(), stat, n_boot=n_boot)
            per[f"fold{k}"]["recall_average"] = recall(y, pol["average"][0])
            per[f"fold{k}"]["class_counts"] = {int(c): int(n) for c, n in zip(*np.unique(y, return_counts=True))}
        keys = [x for x in per["fold0"] if "|" in x]
        out[name] = {"per_fold": per,
                     "fold_mean": {x: float(np.mean([per[f"fold{k}"][x]["estimate"] for k in range(5)])) for x in keys},
                     "recall_average_fold_mean": np.mean([per[f"fold{k}"]["recall_average"] for k in range(5)], 0).tolist(),
                     "n": len(keep)}
        print(name, {x: round(v, 4) for x, v in out[name]["fold_mean"].items() if "bal_acc" in x})
    ref = json.loads(Path("project-log/experiments/EXP-014-averaging-baseline/results.json").read_text())["external_fold_mean"]
    chk = {p: abs(out["R733"]["fold_mean"][f"{p}|bal_acc"] - ref[f"{p}|bal_acc"]) for p in POL}
    out["R733_matches_EXP014"] = bool(max(chk.values()) <= 1e-3)
    out["R733_abs_diff_vs_EXP014"] = chk
    att = pd.read_csv("project-log/experiments/EXP-017-pmcoa-scan/attribution.csv")
    new5 = att[(att.set == "bdneuro") & (att.status == "kept")]
    out["fully_new_bdneuro"] = {"n": len(new5), "classes": new5.class_name.value_counts().to_dict(),
                                "files": new5.key.tolist()}
    out["R374_provenance"] = att[att.set == "bdneuro"].status.value_counts().to_dict()
    return out


# ============================================================================ C2
def c2(params: dict, frames: dict, n_boot: int) -> dict:
    meta = pd.read_csv("data/processed/figshare_256/metadata.csv", dtype={"pid": str})

    def group_of(extra: set | None) -> dict[str, str]:
        gs = [set(g) for g in GROUPS] + ([set(extra)] if extra else [])
        g = {p: p for p in meta.pid.unique()}
        for s in gs:
            root = sorted(s)[0]
            for p in s:
                g[p] = root
        # merge overlapping groups (none expected), by repeated relabelling
        return g

    splits = {k: json.loads(Path(f"data/splits/figshare_fold{k}.json").read_text()) for k in range(5)}
    res: dict = {}
    for variant, extra in (("primary", None), ("unsure_as_same", UNSURE)):
        g = group_of(extra)
        grp = meta.pid.map(g).to_numpy()
        leaky = np.zeros(len(meta), bool)
        for k, sp in splits.items():
            seen = set(grp[np.array(sp["train"] + sp["val"])])
            for r in sp["test"]:
                leaky[r] = grp[r] in seen
        res[variant] = {"n_leaky": int(leaky.sum()), "leaky_by_class": meta.class_name[leaky].value_counts().to_dict(),
                        "leaky_pids": sorted(meta.pid[leaky].unique().tolist())}
        res[variant]["_leaky"] = leaky
        res[variant]["_grp"] = grp

    # ---- per-slice outputs in metadata row order
    seg = {}
    for arm, run in (("exp002c", "exp002c_unet_r34"), ("exp002a", "exp002a_unet_s1_old")):
        m = pd.concat([pd.read_csv(RUNS / run / f"fold{k}" / "metrics_test.csv") for k in range(5)])
        m = m.set_index("row").sort_index()
        assert len(m) == len(meta)
        seg[arm] = (m.dice.to_numpy(), m.hd95.to_numpy())
    cls = {}
    for arm, run, src in (("simplecnn", "exp003a_simplecnn_old", "gt"), ("r18_full", "exp003_r18_full", "gt"),
                          ("crop32_gt", "exp003_r18_crop32", "gt"), ("crop32_pred", "exp003_r18_crop32", "pred")):
        pred = np.full(len(meta), -1)
        y = np.full(len(meta), -1)
        for k in range(5):
            z = np.load(RUNS / run / f"fold{k}" / f"logits_test_{src}.npz")
            pred[z["rows"]] = z["logits"].argmax(1)
            y[z["rows"]] = z["labels"]
        assert (pred >= 0).all()
        cls[arm] = (y, pred)
    te = pd.concat([with_average(params[k], frames[k]["test"]) for k in range(5)]).set_index("row").sort_index()
    cls["average"] = (te.y.to_numpy(), te.pred_average.to_numpy())

    def stat_for(keep_mask: np.ndarray):
        def stat(idx: np.ndarray) -> dict:
            o = {}
            sub = idx[keep_mask[idx]]
            for nm, sel_ in (("all", idx), ("nonleaky", sub)):
                for arm, (d, h) in seg.items():
                    o[f"{arm}|dice|{nm}"] = float(np.mean(d[sel_]))
                    o[f"{arm}|hd95|{nm}"] = float(np.nanmean(h[sel_]))
                for arm, (y, p) in cls.items():
                    o[f"{arm}|bal_acc|{nm}"] = float(clsm.balanced_accuracy_c(clsm.confusion(y[sel_], p[sel_])))
            for x in [x for x in o if x.endswith("|all")]:
                base = x[:-4]
                o[f"{base}|all-nonleaky"] = o[x] - o[f"{base}|nonleaky"]
            return o
        return stat

    for variant in ("primary", "unsure_as_same"):
        r = res[variant]
        r["metrics"] = paired_stat_bootstrap(r["_grp"], stat_for(~r["_leaky"]), n_boot=n_boot)
        diffs = {x: v["estimate"] for x, v in r["metrics"].items()
                 if x.endswith("all-nonleaky") and ("dice" in x or "bal_acc" in x)}
        r["max_abs_diff_dice_balacc"] = float(max(abs(v) for v in diffs.values()))
        r["decision_numbers_stand"] = r["max_abs_diff_dice_balacc"] <= 0.01
        print(variant, "leaky", r["n_leaky"], "max |diff|", round(r["max_abs_diff_dice_balacc"], 4))
        for x, v in r["metrics"].items():
            if "hd95" not in x:
                print(f"  {x:40s} {fmt(v)}")
        del r["_leaky"], r["_grp"]
    return res


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n-boot", type=int, default=2000)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    score = json.loads(Path("project-log/experiments/EXP-006-router/results.json").read_text(encoding="utf-8"))["score"]
    frames = {k: pe.load_fold_frames(k, RUNS, [score.split(":")[0]]) for k in range(5)}
    params = {k: pe.fit_params(frames[k]["val"], score) for k in range(5)}
    r1 = c1(params, a.n_boot)
    (out / "results_c1.json").write_text(json.dumps(r1, indent=1, default=float), encoding="utf-8")
    r2 = c2(params, frames, a.n_boot)
    (out / "results_c2.json").write_text(json.dumps(r2, indent=1, default=float), encoding="utf-8")


if __name__ == "__main__":
    main()
