"""EXP-016 amendment 2: corrected ground truth and the one repair round (dev tuning, one re-test).

Inputs: the cached EXP-016 work directory, the audit outputs (``audit_g1_bdneuro.csv``,
``audit_review_sheet.csv``) and Kareem's review labels (CSV ``item,label`` from the review page).

Usage:
    .venv/Scripts/python scripts/repair_exp016.py --config configs/exp016_detector.yaml \
        --labels project-log/experiments/EXP-016-detector-validation/audit_review_labels.csv
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

from mediscan.dedup import embed as E
from mediscan.dedup import metrics as M
from mediscan.dedup import panels
from mediscan.dedup import search as S
from mediscan.dedup import transforms as T
from mediscan.dedup import verify as V
from mediscan.utils.repro import environment_info, load_config
from run_exp016 import HALVES, Ctx, decide, family_table, load_grays, rule1_hit_scores


# ----------------------------------------------------------------------------- ground truth
def ground_truth(rdir: Path, labels: pd.DataFrame, db: pd.DataFrame) -> dict[str, Any]:
    """BDNeuro DB ids removed as Figshare copies, and the subject group of every Figshare PID."""
    sheet = pd.read_csv(rdir / "audit_review_sheet.csv").merge(labels, on="item", how="left", suffixes=("", "_k"))
    lab = sheet["label_k"].fillna("")
    g1 = pd.read_csv(rdir / "audit_g1_bdneuro.csv")
    s1 = sheet[sheet.audit == "G1"].assign(lab=lab[sheet.audit == "G1"])
    strong_errors = int(((s1.auto_class == "strong") & (s1.lab != "same image (copy)")).sum())
    copy_files = set(s1.bdn_file[s1.lab == "same image (copy)"])
    if strong_errors == 0:
        copy_files |= set(g1.file[g1["class"] == "strong"])
    unsure_files = set(s1.bdn_file[s1.lab == "unsure"])
    bdn_meta = pd.read_csv("data/processed/bdneuro_256/metadata.csv")
    file_of_row = dict(zip(bdn_meta.index, bdn_meta.file))
    bd = db[db.source == "bdneuro"]
    removed = sorted(int(r.db_id) for r in bd.itertuples() if file_of_row[int(r.src_row)] in copy_files)
    unsure_ids = sorted(int(r.db_id) for r in bd.itertuples() if file_of_row[int(r.src_row)] in unsure_files)
    # subject groups (union-find over "same subject"; "unsure" kept separate but reported)
    s2 = sheet[sheet.audit == "G2"].assign(lab=lab[sheet.audit == "G2"])
    parent: dict[str, str] = {}

    def find(x: str) -> str:
        parent.setdefault(x, x)
        while parent[x] != x:
            x = parent[x]
        return x

    for pp, lb in zip(s2.pid_pair, s2.lab):
        a, b = pp.split(" | ")
        if lb == "same subject":
            parent[find(a)] = find(b)
    return {"removed_db_ids": removed, "unsure_db_ids": unsure_ids, "strong_sample_errors": strong_errors,
            "group": find, "same_subject_pairs": sorted(s2.pid_pair[s2.lab == "same subject"]),
            "unsure_subject_pairs": sorted(s2.pid_pair[s2.lab == "unsure"]),
            "unlabelled_items": int((lab == "").sum())}


def gutter_units(ctx: Ctx) -> np.ndarray:
    """Mask of units kept by the gutter-only V-split: whole images plus their gutter regions."""
    keep = ctx.is_whole.copy()
    for r in np.unique(ctx.owner[~ctx.is_whole]):
        g = ctx.grays[r]
        if not panels.needs_split(*g.shape):
            continue
        gut = {tuple(x) for x in panels.gutter_regions(g)}
        u = np.flatnonzero((ctx.owner == r) & ~ctx.is_whole)
        keep[u] = [tuple(ctx.region[k]) in gut for k in u]
    return keep


# ----------------------------------------------------------------------------- evaluation under corrected GT
class Run:
    def __init__(self, cfg: dict, ctx: Ctx, keep_db: np.ndarray, gt: dict[str, Any], db: pd.DataFrame):
        self.cfg, self.ctx, self.keep_db, self.gt, self.db = cfg, ctx, keep_db, gt, db
        removed = set(gt["removed_db_ids"])
        self.core = np.array([r for r in ctx.core if ctx.src[r] not in removed])
        self.pos = np.array([r for r in ctx.pos if ctx.src[r] not in removed])
        self.dropped_pos = int(len(ctx.pos) - len(self.pos))

    def scores(self, emb: dict, wh: E.Whitener, unit_mask: np.ndarray) -> np.ndarray:
        units = wh(emb[f"units_{self.ctx.h}"].astype(np.float32))
        db8 = wh(emb["db8"].astype(np.float32)).reshape(len(self.db), 8, -1)[self.keep_db].reshape(-1, units.shape[1])
        return S.pooled_scores(units[unit_mask], self.ctx.owner[unit_mask], len(self.ctx.meta), db8, "cuda")

    def pairs(self, Sk: np.ndarray, tau1: float) -> tuple[dict, dict]:
        s1 = self.cfg["stage1"]
        ids = self.keep_db
        r1 = {r: [int(ids[j]) for j in js] for r, js in S.threshold_candidates(Sk, tau1, s1["top_db"]).items()}
        r2 = {r: [int(ids[j]) for j in js] for r, js in S.topk_per_db(Sk, s1["top_corpus_per_db"]).items()}
        return r1, S.merge_pairs(r1, r2)

    def hn_outcome(self, ver: dict[int, tuple[int, float]]) -> dict[str, Any]:
        c, grp = self.ctx, self.gt["group"]
        false, same, unsure_bd = [], [], []
        for r in c.hn:
            if r not in ver:
                continue
            j = ver[r][0]
            if self.db.source[j] == "figshare" and grp(self.db.pid[j]) == grp(c.meta.pid[r]):
                same.append(r)
            else:
                false.append(r)
                if j in self.gt["unsure_db_ids"]:
                    unsure_bd.append(r)
        return {"false": M.rate(len(false), len(c.hn)), "same_subject": len(same),
                "false_if_unsure_bdneuro_were_copies": M.rate(len(false) - len(unsure_bd), len(c.hn))}

    def rule1_hits(self, Sk: np.ndarray, rows: np.ndarray) -> np.ndarray:
        """Like run_exp016.rule1_hit_scores, in the reduced DB index space."""
        inv = {int(j): k for k, j in enumerate(self.keep_db)}
        out = np.full(len(rows), -np.inf)
        top = self.cfg["stage1"]["top_db"]
        for i, r in enumerate(rows):
            s = Sk[r]
            tk = np.argpartition(-s, top - 1)[:top]
            if inv.get(int(self.ctx.src[r]), -1) in tk:
                out[i] = s.max()
        return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", required=True)
    ap.add_argument("--labels", required=True, type=Path)
    a = ap.parse_args()
    cfg = load_config(a.config)
    work, rdir = Path(cfg["paths"]["work"]), Path(cfg["paths"]["results"])
    s1c, s2c, vs, gate = cfg["stage1"], cfg["stage2"], cfg["vsplit"], cfg["gate"]
    orig = json.loads((rdir / "thresholds.json").read_text())
    db = pd.read_csv(work / "db.csv", dtype={"pid": str})
    db["pid"] = db.pid.fillna("")
    labels = pd.read_csv(a.labels)
    gt = ground_truth(rdir, labels, db)
    keep_db = np.array(sorted(set(db.db_id) - set(gt["removed_db_ids"])))
    print(f"GT: removed {len(gt['removed_db_ids'])} BDNeuro copies; {len(gt['same_subject_pairs'])} same-subject PID "
          f"pairs; strong-sample errors {gt['strong_sample_errors']}; unlabelled {gt['unlabelled_items']}", flush=True)
    dbe = [V.make_db_entry(g) for g in load_grays(work / "db_gray.npz")]
    ctx = {h: Ctx(cfg, work, h, db) for h in HALVES}
    runs = {h: Run(cfg, ctx[h], keep_db, gt, db) for h in HALVES}
    emb = dict(np.load(work / f"emb_{orig['model']}.npz"))
    wh = E.Whitener.fit(emb["whiten"].astype(np.float32), cfg["embed"]["whitening_floor_frac"])
    flags = pd.read_csv(rdir / "background_flags.csv")
    confirmed_dev = set(flags.pmc_name[(flags.half == "dev") & (flags.label == "real copy")])
    res: dict[str, Any] = {"ground_truth": {k: v for k, v in gt.items() if k != "group"},
                           "n_removed_db": len(gt["removed_db_ids"]),
                           "dropped_positives": {h: runs[h].dropped_pos for h in HALVES}}

    def evaluate(h: str, unit_mask: np.ndarray, tau1: float, m: int, nu: float, split: bool) -> dict[str, Any]:
        run, c = runs[h], ctx[h]
        Sk = run.scores(emb, wh, unit_mask)
        r1, pairs = run.pairs(Sk, tau1)
        c.verify_pairs(pairs, dbe, cfg)
        c.save_cache()
        ver = decide(c, pairs, m, nu, split, cfg)
        det = set(ver)
        ft = family_table(c, det, keep=set(run.pos.tolist()))
        core = M.rate(sum(int(r in det) for r in run.core), len(run.core))
        bg = [r for r in c.bg if r in det]
        return {"core_recall": core, "recall_by_family": ft, "hn": run.hn_outcome(ver),
                "bg_verified": [str(c.meta["name"][r]) for r in bg], "n_pairs": int(sum(map(len, pairs.values()))),
                "_ver": ver, "_S": Sk}

    # ---- the original frozen detector under the corrected ground truth (test), for the record
    o = evaluate("test", ctx["test"].is_whole, orig["tau1"], orig["m"], orig["nu"], False)
    res["original_detector_corrected_gt_test"] = {k: v for k, v in o.items() if not k.startswith("_")}
    print("original detector, corrected GT, test:", o["core_recall"], o["hn"], flush=True)

    # ---- repair round on dev: tau1 rule unchanged, (m, nu) re-selected, gutter-only V-split checked
    dev, rdev = ctx["dev"], runs["dev"]

    def tune(unit_mask: np.ndarray, split: bool) -> dict[str, Any]:
        Sk = rdev.scores(emb, wh, unit_mask)
        hs = np.sort(rdev.rule1_hits(Sk, rdev.core))[::-1]
        tau_recall = float(hs[int(np.ceil(s1c["recall_target"] * len(hs))) - 1])
        tau_budget = S.tau_for_rate(Sk.max(1)[dev.bg], s1c["budget_rate"])
        tau1 = max(tau_recall, tau_budget)
        _, pairs = rdev.pairs(Sk, tau1)
        dev.verify_pairs(pairs, dbe, cfg)
        dev.save_cache()
        grid = []
        for mm in s2c["grid_m"]:
            for nu in s2c["grid_nu"]:
                ver = decide(dev, pairs, mm, nu, split, cfg)
                hn = rdev.hn_outcome(ver)
                bg_unconf = sum(int(r in ver and dev.meta["name"][r] not in confirmed_dev) for r in dev.bg)
                f8 = np.flatnonzero(dev.meta.family == "F8")
                grid.append({"m": mm, "nu": nu, "core_recall": float(np.mean([r in ver for r in rdev.core])),
                             "hn_false": hn["false"]["k"], "bg_unconfirmed": bg_unconf,
                             "f8_recall": float(np.mean([r in ver for r in f8]))})
        lim = s2c["max_bg_flags_per_10k_dev"] * len(dev.bg) / 10000
        ok = [g for g in grid if g["hn_false"] == 0 and g["bg_unconfirmed"] <= lim]
        chosen = max(ok or grid, key=lambda g: (round(g["core_recall"], 6), g["m"], g["nu"]))
        cost = float(np.isin(dev.owner[unit_mask], dev.bg).sum() / len(dev.bg))
        return {"tau1": tau1, "tau_recall": tau_recall, "tau_budget": tau_budget, "grid": grid,
                "constraints_met": bool(ok), "m": chosen["m"], "nu": chosen["nu"],
                "dev_core_recall": chosen["core_recall"], "dev_f8_recall": chosen["f8_recall"],
                "embeddings_per_bg_image": cost}

    whole = tune(dev.is_whole, False)
    gut = tune(gutter_units(dev), False)  # rule (a) on the whole image only: cached region corr includes grid tiles
    adopt = (whole["dev_f8_recall"] < vs["adopt_if_f8_recall_below"]
             and gut["dev_f8_recall"] - whole["dev_f8_recall"] >= vs["min_gain"]
             and gut["embeddings_per_bg_image"] <= vs["max_cost_ratio"])
    fin = gut if adopt else whole
    res["repair_tuning_dev"] = {"v_whole": whole, "v_split_gutter": gut, "v_split_adopted": adopt}
    thr = {**orig, "v_split": "gutter" if adopt else False, "tau1": fin["tau1"], "m": fin["m"], "nu": fin["nu"],
           "removed_db_ids": gt["removed_db_ids"], "frozen_at": time.strftime("%Y-%m-%d %H:%M:%S"),
           "repair_round": 1}
    (rdir / "thresholds_repair.json").write_text(json.dumps(thr, indent=2), encoding="utf-8")
    print("repair frozen:", {k: thr[k] for k in ("v_split", "tau1", "m", "nu")}, flush=True)

    # ---- the one re-test
    te = ctx["test"]
    mask = gutter_units(te) if adopt else te.is_whole
    t = evaluate("test", mask, thr["tau1"], thr["m"], thr["nu"], False)
    hn_ub = t["hn"]["false"]["wilson95"][1]
    cp = t["core_recall"]
    t["gate"] = {"1_core_recall": cp["rate"] >= gate["core_recall_min"] and cp["wilson95"][0] >= gate["core_recall_lower_min"],
                 "2_hn_upper": hn_ub <= gate["hn_upper_max"],
                 "3_bg_flags_per_10k_before_labels": len(t["bg_verified"]) * 10000 / len(te.bg),
                 "4_scan_hours": "unchanged from the original run unless V-split is adopted"}
    res["repair_test"] = {k: v for k, v in t.items() if not k.startswith("_")}
    res["environment"] = environment_info()
    (rdir / "results_repair.json").write_text(json.dumps(res, indent=2, default=float), encoding="utf-8")
    print(json.dumps({"core": cp, "hn": t["hn"], "bg": t["bg_verified"], "gate": t["gate"]}, indent=1))


if __name__ == "__main__":
    main()
