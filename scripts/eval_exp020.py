"""EXP-020: class-, mask-quality- and patient-conditional conformal referral (proposal B, session B2).

Specified (and approved) in ``project-log/experiments/EXP-020-conditional-conformal.md``. CPU only,
from stored EXP-003/005/008/009 outputs. Base classifiers: average and crop32; methods M0-M4; alpha
0.10 and 0.05; variants "main" (temperatures and thresholds on the whole validation split) and "split"
(temperatures on one patient half, thresholds on the other).

Usage:
    .venv/Scripts/python scripts/eval_exp020.py --out project-log/experiments/EXP-020-conditional-conformal
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from mediscan import conformal as C
from mediscan import policy_eval as pe
from mediscan.calibration import fit_temperature
from mediscan.corrupt import KINDS
from mediscan.metrics import cls as clsm
from mediscan.stats import paired_stat_bootstrap

RUNS = Path("runs")
SEED = 20
ALPHAS = (0.10, 0.05)
BASES = ("average", "crop32")
CONDS = ["clean_s0"] + [f"{k}_s{s}" for k in KINDS for s in (1, 2, 3)]


def probs(df: pd.DataFrame, temps: dict) -> dict[str, np.ndarray]:
    P = {v: clsm.softmax(pe.logits(df, v) / temps[v]) for v in ("crop32", "full")}
    return {"crop32": P["crop32"], "average": pe.average_probs(P)}


def metrics(sets: np.ndarray, y: np.ndarray, b: np.ndarray, pid: np.ndarray, idx: np.ndarray, alpha: float,
            n_pid: int, groups: bool = True) -> dict[str, float]:
    s, yy = sets[idx], y[idx]
    cov = s[np.arange(len(idx)), yy]
    size = s.sum(1)
    single = size == 1
    o = {"cov": float(cov.mean()), "size": float(size.mean()), "referral": float(1 - single.mean()),
         "empty": float((size == 0).mean()),
         "acc_answered": float(cov[single].mean()) if single.any() else float("nan")}
    cls = [float(cov[yy == k].mean()) if (yy == k).any() else float("nan") for k in range(3)]
    for k, c in enumerate(pe.CLASS_NAMES):
        o[f"cov_{c}"] = cls[k]
    o["worst_class"] = float(np.nanmin(cls))
    if groups:
        bb = b[idx]
        tert = [float(cov[bb == g].mean()) if (bb == g).any() else float("nan") for g in range(3)]
        for g in range(3):
            o[f"cov_tertile{g}"] = tert[g]
        o["worst_group"] = float(np.nanmin(cls + tert))
        pp = pid[idx]
        n = np.bincount(pp, minlength=n_pid)
        c = np.bincount(pp, weights=cov, minlength=n_pid)
        pc = c[n > 0] / n[n > 0]
        o["patient_cov_mean"] = float(pc.mean())
        o["patients_below"] = float((pc < 1 - alpha).mean())
    return o


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n-boot", type=int, default=2000)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    score = json.loads(Path("project-log/experiments/EXP-006-router/results.json").read_text(encoding="utf-8"))["score"]
    meta = pd.read_csv("data/processed/figshare_256/metadata.csv", dtype={"pid": str})
    pid_code = pd.factorize(meta.pid)[0]
    n_pid = int(pid_code.max()) + 1
    db = pd.read_csv("outputs/exp016/db.csv")
    removed = set(json.loads(Path("project-log/experiments/EXP-016-detector-validation/thresholds_repair.json")
                             .read_text())["removed_db_ids"])
    r374 = set(db.src_row[(db.source == "bdneuro") & ~db.db_id.isin(removed)])

    cfgs = [(v, b, al, m) for v in ("main", "split") for b in BASES for al in ALPHAS for m in C.METHODS]
    key = lambda c: f"{c[0]}|{c[1]}|a{c[2]}|{c[3]}"  # noqa: E731
    ID = {key(c): [] for c in cfgs}
    ID_bins = {"main": [], "split": []}
    SH = {cond: {key(c): [] for c in cfgs if c[0] == "main"} for cond in CONDS}
    SH_bins = {cond: [] for cond in CONDS}
    EXT: dict = {}
    y_id, row_id, sh_y, sh_row = [], [], {c: [] for c in CONDS}, {c: [] for c in CONDS}
    thresholds: dict = {}

    for k in range(5):
        fr = pe.load_fold_frames(k, RUNS, [score.split(":")[0]])
        va, te = fr["val"], fr["test"]
        par = pe.fit_params(va, score)
        fill = par["fill"]
        u = lambda df: df[score].fillna(fill).to_numpy()  # noqa: E731
        # patient halves of the validation split (variant "split")
        vp = meta.pid.to_numpy()[va.row.to_numpy()]
        up = np.array(sorted(set(vp)))
        perm = np.random.default_rng([SEED, k]).permutation(up)
        half_a = np.isin(vp, perm[: len(up) // 2])
        temps_a = {v: fit_temperature(pe.logits(va[half_a], v), va.y.to_numpy()[half_a]) for v in ("crop32", "full")}
        cal = {"main": (va, par["temps"], np.ones(len(va), bool)), "split": (va, temps_a, ~half_a)}
        models = {}
        for v, (df, temps, msk) in cal.items():
            P = probs(df, temps)
            yv, uv, pv = df.y.to_numpy()[msk], u(df)[msk], vp[msk]
            for b in BASES:
                for al in ALPHAS:
                    for m in C.METHODS:
                        models[(v, b, al, m)] = C.fit(m, P[b][msk], yv, uv, pv, al)
                        q = models[(v, b, al, m)]["q"]
                        thresholds[f"fold{k}|{key((v, b, al, m))}"] = {str(g): float(x) for g, x in q.items()} \
                            if isinstance(q, dict) else float(q)
        cuts = {v: C.tertile_cuts(u(cal[v][0])[cal[v][2]]) for v in cal}
        # in distribution
        y_id.append(te.y.to_numpy())
        row_id.append(te.row.to_numpy())
        for v in ("main", "split"):
            Pt = probs(te, par["temps"] if v == "main" else temps_a)
            ID_bins[v].append(C.bin_of(u(te), cuts[v]))
            for b in BASES:
                for al in ALPHAS:
                    for m in C.METHODS:
                        ID[key((v, b, al, m))].append(C.predict_sets(models[(v, b, al, m)], Pt[b], u(te)))
        # shift (main variant)
        for cond in CONDS:
            d = pd.read_csv(RUNS / "exp008_shift" / f"{cond}_fold{k}.csv")
            Pd = probs(d, par["temps"])
            sh_y[cond].append(d.y.to_numpy())
            sh_row[cond].append(d.row.to_numpy())
            SH_bins[cond].append(C.bin_of(u(d), cuts["main"]))
            for b in BASES:
                for al in ALPHAS:
                    for m in C.METHODS:
                        SH[cond][key(("main", b, al, m))].append(C.predict_sets(models[("main", b, al, m)], Pd[b], u(d)))
        # external R374 (main variant)
        e = pd.read_csv(RUNS / "exp009_external" / f"fold{k}.csv")
        e = e[e.ext_row.isin(r374)].reset_index(drop=True)
        Pe = probs(e, par["temps"])
        EXT[k] = {"y": e.y.to_numpy(), "ids": e.ext_row.to_numpy(), "bins": C.bin_of(u(e), cuts["main"]), "sets": {}}
        for b in BASES:
            for al in ALPHAS:
                for m in C.METHODS:
                    EXT[k]["sets"][key(("main", b, al, m))] = C.predict_sets(models[("main", b, al, m)], Pe[b], u(e))
        print(f"fold {k} done ({time.time() - t0:.0f} s)", flush=True)

    res: dict = {"n_configs": len(cfgs), "thresholds": thresholds}
    # ------------------------------------------------------------------ in distribution
    y = np.concatenate(y_id)
    rows = np.concatenate(row_id)
    pid = pid_code[rows]
    sets = {kk: np.concatenate(v) for kk, v in ID.items()}
    bins = {v: np.concatenate(x) for v, x in ID_bins.items()}

    def stat_id(idx: np.ndarray) -> dict[str, float]:
        o = {}
        for c in cfgs:
            kk = key(c)
            for name, val in metrics(sets[kk], y, bins[c[0]], pid, idx, c[2], n_pid).items():
                o[f"{kk}|{name}"] = val
        for c in cfgs:
            if c[3] != "M0":
                base = key((c[0], c[1], c[2], "M0"))
                for mname in ("worst_group", "worst_class", "size", "referral"):
                    o[f"{key(c)} - M0|{mname}"] = o[f"{key(c)}|{mname}"] - o[f"{base}|{mname}"]
        return o

    res["in_distribution"] = paired_stat_bootstrap(meta.pid.to_numpy()[rows], stat_id, n_boot=a.n_boot, seed=SEED)
    print(f"in-distribution bootstrap done ({time.time() - t0:.0f} s)", flush=True)

    # decision rule (main variant, alpha 0.10, both bases)
    dec = {}
    for b in BASES:
        ok = []
        for m in ("M1", "M2", "M4"):
            kk = key(("main", b, 0.10, m))
            lb = res["in_distribution"][f"{kk}|worst_group"]["ci_low"]
            dlo = res["in_distribution"][f"{kk} - M0|worst_group"]["ci_low"]
            succ = bool(lb >= 0.87 and dlo > 0)
            dec[f"{b}|{m}"] = {"worst_group_ci_low": lb, "diff_vs_M0_ci_low": dlo, "success": succ,
                               "size": res["in_distribution"][f"{kk}|size"]["estimate"]}
            if succ:
                ok.append((m, dec[f"{b}|{m}"]["size"]))
        rec = None
        if ok:
            smin = min(s for _, s in ok)
            rec = [m for m, s in sorted(ok, key=lambda x: "M1 M2 M4".split().index(x[0])) if s <= smin + 0.05][0]
        dec[f"{b}|recommended"] = rec
    res["decision"] = dec

    # ------------------------------------------------------------------ shift
    order = {c: np.argsort(np.concatenate(sh_row[c])) for c in CONDS}
    sh_rows = np.concatenate(sh_row["clean_s0"])[order["clean_s0"]]
    shy = {c: np.concatenate(sh_y[c])[order[c]] for c in CONDS}
    shs = {c: {kk: np.concatenate(v)[order[c]] for kk, v in SH[c].items()} for c in CONDS}
    shb = {c: np.concatenate(SH_bins[c])[order[c]] for c in CONDS}
    assert all((np.concatenate(sh_row[c])[order[c]] == sh_rows).all() for c in CONDS)
    sh_pid = pid_code[sh_rows]
    main_keys = [key(c) for c in cfgs if c[0] == "main"]
    res["shift_point"] = {c: {kk: metrics(shs[c][kk], shy[c], shb[c], sh_pid, np.arange(len(sh_rows)),
                                          float(kk.split("|")[2][1:]), n_pid) for kk in main_keys} for c in CONDS}

    def stat_sh(idx: np.ndarray) -> dict[str, float]:
        o = {}
        for kk in main_keys:
            al = float(kk.split("|")[2][1:])
            ms = [metrics(shs[c][kk], shy[c], shb[c], sh_pid, idx, al, n_pid, groups=False) for c in CONDS]
            o[f"{kk}|worst_cond_cov"] = min(m["cov"] for m in ms)
            o[f"{kk}|worst_cond_worst_class"] = min(m["worst_class"] for m in ms)
            o[f"{kk}|mean_cond_cov"] = float(np.mean([m["cov"] for m in ms]))
            o[f"{kk}|mean_cond_referral"] = float(np.mean([m["referral"] for m in ms]))
        return o

    res["shift_summary"] = paired_stat_bootstrap(meta.pid.to_numpy()[sh_rows], stat_sh, n_boot=a.n_boot, seed=SEED)
    print(f"shift bootstrap done ({time.time() - t0:.0f} s)", flush=True)

    # ------------------------------------------------------------------ external R374
    ext = {}
    for k in range(5):
        E = EXT[k]

        def stat_e(idx: np.ndarray, E=E) -> dict[str, float]:
            o = {}
            for kk in main_keys:
                al = float(kk.split("|")[2][1:])
                for name, val in metrics(E["sets"][kk], E["y"], E["bins"], np.zeros(len(E["y"]), int), idx, al, 1,
                                         groups=False).items():
                    o[f"{kk}|{name}"] = val
            return o

        ext[f"fold{k}"] = paired_stat_bootstrap(E["ids"], stat_e, n_boot=a.n_boot, seed=SEED)
    res["external_R374"] = ext
    res["external_R374_fold_mean"] = {x: float(np.nanmean([ext[f"fold{k}"][x]["estimate"] for k in range(5)]))
                                      for x in ext["fold0"]}
    res["runtime_s"] = time.time() - t0
    (out / "results.json").write_text(json.dumps(res, indent=1, default=float), encoding="utf-8")

    # ------------------------------------------------------------------ console summary
    R = res["in_distribution"]
    print("\nIn distribution (main): cov | worst class | worst group | size | referral | patients below")
    for b in BASES:
        for al in ALPHAS:
            for m in C.METHODS:
                kk = key(("main", b, al, m))
                g = lambda n: R[f"{kk}|{n}"]  # noqa: E731
                print(f"  {kk:24s} {g('cov')['estimate']:.3f} | {g('worst_class')['estimate']:.3f} "
                      f"[{g('worst_class')['ci_low']:.3f}] | {g('worst_group')['estimate']:.3f} [{g('worst_group')['ci_low']:.3f}]"
                      f" | {g('size')['estimate']:.2f} | {g('referral')['estimate']:.3f} | {g('patients_below')['estimate']:.3f}")
    print("decision:", json.dumps(res["decision"], indent=1, default=float))
    print(f"runtime {res['runtime_s']:.0f} s")


if __name__ == "__main__":
    main()
