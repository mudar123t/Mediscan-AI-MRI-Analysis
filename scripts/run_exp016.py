"""EXP-016: validate the transformation- and panel-aware copy detector on injected copies in PMC-OA.

Pre-specification: ``project-log/experiments/EXP-016-detector-validation.md`` (approved 2026-12-06).
Steps (each cached in ``paths.work``; re-running a step skips finished parts):

    fetch     sample PMC-OA entries (background dev/test, whitening sample) via HTTP range requests
    build     DB, patient halves, hard negatives, synthetic copies (F1-F9) -> corpus per half
    embed     raw embeddings of the whitening sample, the DB (8 orientations) and the corpus units
    evaluate  bake-off and tuning on dev, frozen thresholds, then all outcomes on test (+ baselines)

Usage:
    .venv/Scripts/python scripts/run_exp016.py --config configs/exp016_detector.yaml --step all
"""

from __future__ import annotations

import argparse
import io
import json
import pickle
import shutil
import time
import zipfile
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score

from mediscan.data.figshare import read_case
from mediscan.dedup import baselines as B
from mediscan.dedup import embed as E
from mediscan.dedup import metrics as M
from mediscan.dedup import panels, pmcoa
from mediscan.dedup import search as S
from mediscan.dedup import transforms as T
from mediscan.dedup import verify as V
from mediscan.utils.repro import environment_info, load_config

HALVES = ("dev", "test")


def rng_for(seed: int, *tag: int) -> np.random.Generator:
    """Independent, reproducible random stream per purpose."""
    return np.random.default_rng([seed, *tag])


def png(gray: np.ndarray) -> bytes:
    ok, buf = cv2.imencode(".png", gray)
    assert ok
    return buf.tobytes()


# ============================================================================ fetch
def step_fetch(cfg: dict, work: Path) -> None:
    pc = cfg["pmcoa"]
    ipath = work / "pmcoa_index.npz"
    idx = pmcoa.load_index(ipath) if ipath.is_file() else pmcoa.build_index(pc["revision"], ipath)
    n = len(idx["names"])
    nb, nw = pc["n_background_per_half"], pc["n_whitening"]
    rows = rng_for(cfg["seed"], 1).choice(n, 2 * nb + nw, replace=False)
    sets = {"bg_dev": rows[:nb], "bg_test": rows[nb:2 * nb], "whiten": rows[2 * nb:]}
    read = pmcoa.make_http_reader(pmcoa.zip_url(pc["revision"]))
    for name, r in sets.items():
        out = work / f"pmc_{name}.npz"
        if out.is_file():
            continue
        t0 = time.time()
        blobs = pmcoa.fetch_entries(idx, r, read, workers=pc["fetch_workers"])
        pmcoa.save_blobs(out, blobs)
        pd.DataFrame({"zip_row": r, "name": idx["names"][r]}).to_csv(work / f"pmc_{name}.csv", index=False)
        mb = sum(map(len, blobs)) / 2**20
        print(f"fetched {name}: {len(blobs)} entries, {mb:.1f} MiB in {time.time() - t0:.0f} s", flush=True)


# ============================================================================ build
def bdneuro_clean(cfg: dict) -> pd.DataFrame:
    """The 733 clean BDNeuro rows (EXP-012 groups, same logic as scripts/eval_exp015.py)."""
    meta = pd.read_csv(cfg["paths"]["bdneuro_meta"])
    mir = pd.read_csv(cfg["paths"]["mirrored_flags"])
    excluded = set(mir["ext_row"])  # mirrored (corr >= 0.96) and flip-ambiguous rows
    keep = (meta["audit"] != "duplicate") & (meta["audit"] != "ambiguous") & ~meta.index.isin(excluded)
    clean = meta[keep].copy()
    clean["bdn_row"] = clean.index
    if len(clean) != 733:
        raise SystemExit(f"expected 733 clean BDNeuro images, got {len(clean)}")
    return clean.reset_index(drop=True)


def step_build(cfg: dict, work: Path) -> None:
    if (work / "corpus_test.csv").is_file():
        return
    seed, d = cfg["seed"], cfg["design"]
    # --- Figshare renderings (native resolution)
    fmeta = pd.read_csv(cfg["paths"]["figshare_meta"], dtype={"pid": str})
    mat = Path(cfg["paths"]["figshare_mat"])
    fig_mm, fig_pct = [], []
    for f in fmeta["file"]:
        img = read_case(mat / f"{f}.mat").image
        fig_mm.append(T.minmax_u8(img))
        fig_pct.append(T.percentile_u8(img, *d["render_fig_percentiles"]))
    # --- BDNeuro clean (native JPEG, grey)
    clean = bdneuro_clean(cfg)
    with zipfile.ZipFile(cfg["paths"]["bdneuro_zip"]) as z:
        bdn = [T.decode_gray(z.read(n)) for n in clean["file"]]
    bdn_gamma = [T.gamma_u8(g, d["render_bdn_gamma"]) for g in bdn]

    # --- patient halves stratified by majority class, then hard-negative patients
    maj = fmeta.groupby("pid")["class_name"].agg(lambda s: s.value_counts().index[0])
    rng = rng_for(seed, 2)
    half_of: dict[str, str] = {}
    for cls in sorted(maj.unique()):
        pids = np.array(sorted(maj[maj == cls].index))
        perm = rng.permutation(pids)
        for i, p in enumerate(perm):
            half_of[p] = HALVES[i % 2]
    hn: dict[str, list[str]] = {}
    for h in HALVES:
        pids = sorted(p for p, hh in half_of.items() if hh == h)
        hn[h] = sorted(rng.choice(pids, d["n_hn_patients_per_half"], replace=False).tolist())
    hn_all = set(hn["dev"]) | set(hn["test"])

    # --- DB: Figshare minus all HN patients + 733 clean BDNeuro
    db_rows, db_gray = [], []
    for i, r in fmeta.iterrows():
        if r.pid in hn_all:
            continue
        db_rows.append({"db_id": len(db_rows), "source": "figshare", "src_row": i, "pid": r.pid,
                        "class_name": r.class_name, "half": half_of[r.pid]})
        db_gray.append(fig_mm[i])
    for j, r in clean.iterrows():
        db_rows.append({"db_id": len(db_rows), "source": "bdneuro", "src_row": int(r.bdn_row), "pid": "",
                        "class_name": r.class_name, "half": ""})
        db_gray.append(bdn[j])
    db = pd.DataFrame(db_rows)
    db.to_csv(work / "db.csv", index=False)
    pmcoa.save_blobs(work / "db_gray.npz", [png(g) for g in db_gray])
    fig_db = {int(r.src_row): int(r.db_id) for r in db.itertuples() if r.source == "figshare"}
    bdn_db = {j: int(db.index[(db.source == "bdneuro") & (db.src_row == int(r.bdn_row))][0])
              for j, r in clean.iterrows()}

    # --- fillers for F8 panels: decodable images of the whitening sample
    whiten = pmcoa.load_blobs(work / "pmc_whiten.npz")
    fillers = []
    for b in whiten:
        try:
            fillers.append(T.decode_image(b))
        except ValueError:
            pass
        if len(fillers) >= 2000:
            break

    bdn_perm = rng_for(seed, 3).permutation(len(clean))
    split_info = {"half_of_patient": half_of, "hn_patients": hn}
    for hi, h in enumerate(HALVES):
        rng = rng_for(seed, 10 + hi)
        recs: list[dict[str, Any]] = []
        blobs: list[bytes] = []
        # background
        bg = pmcoa.load_blobs(work / f"pmc_bg_{h}.npz")
        names = pd.read_csv(work / f"pmc_bg_{h}.csv")["name"]
        n_bad = 0
        for b, nm in zip(bg, names):
            try:
                T.decode_image(b)
            except ValueError:
                n_bad += 1
                continue
            recs.append({"kind": "bg", "name": nm})
            blobs.append(b)
        split_info[f"bg_undecodable_{h}"] = n_bad
        # positive sources: 100 slices per class from non-HN patients of this half + 100 BDNeuro
        src: list[dict[str, Any]] = []
        for cls in sorted(fmeta["class_name"].unique()):
            rows = fmeta.index[(fmeta.class_name == cls) & fmeta.pid.map(lambda p: half_of[p] == h)
                               & ~fmeta.pid.isin(hn_all)].to_numpy()
            for i in sorted(rng.choice(rows, d["n_fig_sources_per_class"], replace=False)):
                src.append({"dataset": "figshare", "row": int(i), "db_id": fig_db[int(i)],
                            "pid": fmeta.pid[i], "class_name": cls})
        nbd = d["n_bdn_sources_per_half"]
        for j in sorted(bdn_perm[hi * nbd:(hi + 1) * nbd]):
            src.append({"dataset": "bdneuro", "row": int(j), "db_id": bdn_db[int(j)], "pid": "",
                        "class_name": clean.class_name[j]})
        n_src = len(src)
        levels = {
            "F2": rng.permutation(np.resize(np.arange(1, 8), n_src)),
            "F3": rng.permutation(np.resize(np.array(d["f3_keep"], float), n_src)),
            "F4": rng.permutation(np.resize(np.array(d["f4_short"]), n_src)),
            "F6": rng.permutation(np.resize(np.array(d["f6_levels"]), n_src)),
        }
        for si, s in enumerate(src):
            base = fig_pct[s["row"]] if s["dataset"] == "figshare" else bdn_gamma[s["row"]]
            for fam in T.FAMILIES:
                lvl = levels[fam][si] if fam in levels else None
                fl = [fillers[k] for k in rng.choice(len(fillers), 3, replace=False)] if fam == "F8" else None
                data, p = T.make_copy(fam, base, rng, level=lvl, fillers=fl)
                recs.append({"kind": "pos", "family": fam, "src_db": s["db_id"], "dataset": s["dataset"],
                             "pid": s["pid"], "class_name": s["class_name"],
                             "level": "" if lvl is None else str(lvl), "params": json.dumps(p)})
                blobs.append(data)
        # hard negatives: all slices of this half's HN patients, as stored and after F9
        for i in fmeta.index[fmeta.pid.isin(hn[h])]:
            recs.append({"kind": "hn", "family": "raw", "pid": fmeta.pid[i], "fig_row": int(i),
                         "class_name": fmeta.class_name[i]})
            blobs.append(T.encode_jpeg(T.resize_short(fig_mm[i], 256), 95))
            data, p = T.realistic_chain(fig_pct[i], rng)
            recs.append({"kind": "hn", "family": "F9", "pid": fmeta.pid[i], "fig_row": int(i),
                         "class_name": fmeta.class_name[i], "params": json.dumps(p)})
            blobs.append(data)
        pd.DataFrame(recs).to_csv(work / f"corpus_{h}.csv", index=False)
        pmcoa.save_blobs(work / f"corpus_{h}.npz", blobs)
        print(f"corpus {h}: {pd.DataFrame(recs).kind.value_counts().to_dict()}", flush=True)
    (work / "split.json").write_text(json.dumps(split_info, indent=1), encoding="utf-8")


# ============================================================================ embed
def corpus_units(grays: list[np.ndarray]) -> tuple[np.ndarray, list[tuple[int, int, int, int] | None]]:
    """Owner and region of each unit: unit 0 of every image is the whole image (region None)."""
    owner, regs = [], []
    for i, g in enumerate(grays):
        owner.append(i)
        regs.append(None)
        for r in panels.split_regions(g):
            owner.append(i)
            regs.append(r)
    return np.array(owner), regs


def load_grays(path: Path) -> list[np.ndarray]:
    return [T.decode_gray(b) for b in pmcoa.load_blobs(path)]


def step_embed(cfg: dict, work: Path, device: str) -> None:
    ec = cfg["embed"]
    db_g = load_grays(work / "db_gray.npz")
    wh = []
    for b in pmcoa.load_blobs(work / "pmc_whiten.npz"):
        try:
            wh.append(T.decode_gray(b))
        except ValueError:
            pass
    corp = {h: load_grays(work / f"corpus_{h}.npz") for h in HALVES}
    units = {h: corpus_units(corp[h]) for h in HALVES}
    for h in HALVES:
        own, regs = units[h]
        np.save(work / f"units_owner_{h}.npy", own)
        np.save(work / f"units_region_{h}.npy",
                np.array([r if r is not None else (-1, -1, -1, -1) for r in regs], np.int32))
    for name in ec["models"]:
        out = work / f"emb_{name}.npz"
        if out.is_file():
            continue
        spec = E.SPECS[name]
        model, info = E.load_model(name, Path(cfg["paths"]["weights"]), device)
        res: dict[str, np.ndarray] = {}
        timing: dict[str, Any] = {}
        t0 = time.time()
        res["whiten"] = E.embed(model, spec, len(wh), lambda i: wh[i], device, ec["batch"], ec["half"])
        timing["whiten_s"] = time.time() - t0
        t0 = time.time()
        res["db8"] = E.embed(model, spec, 8 * len(db_g), E.db_orientations(db_g), device, ec["batch"], ec["half"])
        timing["db8_s"] = time.time() - t0
        for h in HALVES:
            own, regs = units[h]
            g = corp[h]

            def get(u: int, g=g, own=own, regs=regs) -> np.ndarray:
                r = regs[u]
                x = g[own[u]]
                return x if r is None else np.ascontiguousarray(x[r[0]:r[1], r[2]:r[3]])

            t0 = time.time()
            res[f"units_{h}"] = E.embed(model, spec, len(own), get, device, ec["batch"], ec["half"])
            timing[f"units_{h}_s"] = time.time() - t0
            timing[f"units_{h}_n"] = int(len(own))
        # throughput on raw PMC-OA bytes (decode + resize + model), measured on the whitening sample
        blobs = pmcoa.load_blobs(work / "pmc_whiten.npz")[:3000]
        torch.cuda.synchronize()
        t0 = time.time()
        E.embed(model, spec, len(blobs), lambda i: _safe_gray(blobs[i]), device, ec["batch"], ec["half"])
        torch.cuda.synchronize()
        timing["throughput_img_s"] = len(blobs) / (time.time() - t0)
        np.savez(out, **{k: v.astype(np.float16) for k, v in res.items()})
        (work / f"emb_{name}.json").write_text(json.dumps({"info": info, "timing": timing}, indent=1))
        print(f"embedded {name}: {json.dumps(timing)}", flush=True)
        del model
        torch.cuda.empty_cache()


def _safe_gray(b: bytes) -> np.ndarray:
    try:
        return T.decode_gray(b)
    except ValueError:
        return np.zeros((32, 32), np.uint8)


# ============================================================================ evaluate
class Ctx:
    """Everything the evaluation needs for one half."""

    def __init__(self, cfg: dict, work: Path, h: str, db: pd.DataFrame):
        self.h = h
        self.meta = pd.read_csv(work / f"corpus_{h}.csv", dtype={"pid": str, "level": str})
        self.meta["pid"] = self.meta["pid"].fillna("")
        self.grays = load_grays(work / f"corpus_{h}.npz")
        self.owner = np.load(work / f"units_owner_{h}.npy")
        self.region = np.load(work / f"units_region_{h}.npy")
        self.is_whole = self.region[:, 0] < 0
        k = self.meta.kind
        self.bg = np.flatnonzero(k == "bg")
        self.pos = np.flatnonzero(k == "pos")
        self.hn = np.flatnonzero(k == "hn")
        fam = self.meta.family.fillna("")
        self.core = np.flatnonzero((k == "pos") & fam.isin(T.CORE_FAMILIES)
                                   & ~((fam == "F3") & (self.meta.level == "0.7")))
        self.src = self.meta.src_db.fillna(-1).astype(int).to_numpy()
        self.db_pid = db.pid.fillna("").to_numpy()
        cache = work / f"verify_{h}.pkl"
        self.cache_path = cache
        self.vcache: dict[tuple[int, int], dict[str, Any]] = pickle.loads(cache.read_bytes()) if cache.is_file() else {}
        self._feats: dict[int, V.SiftFeatures] = {}
        self._prep: dict[int, np.ndarray] = {}

    def save_cache(self) -> None:
        self.cache_path.write_bytes(pickle.dumps(self.vcache))

    def region_thumbs(self, r: int) -> list[np.ndarray]:
        """64 x 64 thumbnails of the V-split regions of corpus image ``r``."""
        units = np.flatnonzero((self.owner == r) & ~self.is_whole)
        g = self.grays[r]
        out = []
        for u in units:
            y0, y1, x0, x1 = self.region[u]
            out.append(V.thumb64(np.ascontiguousarray(g[y0:y1, x0:x1])))
        return out

    def verify_pairs(self, pairs: dict[int, list[int]], dbe: list[V.DbEntry], cfg: dict) -> float:
        """Fill the verification cache for all pairs; returns seconds spent on new pairs."""
        s2 = cfg["stage2"]
        t0, n_new = time.time(), 0
        for r, js in pairs.items():
            todo = [j for j in js if (r, j) not in self.vcache]
            if not todo:
                continue
            if r not in self._feats:
                self._prep[r] = V.prepare_corpus(self.grays[r])
                self._feats[r] = V.sift_features(self._prep[r])
            th = V.thumb64(self.grays[r])
            rth = self.region_thumbs(r)
            for j in todo:
                lr = V.local_verify(self._prep[r], self._feats[r], dbe[j], s2["lowe_ratio"], s2["ransac_reproj_px"])
                self.vcache[(r, j)] = {
                    "corr_whole": V.global_corr(th, dbe[j].thumbs8),
                    "corr_regions": max([V.global_corr(t, dbe[j].thumbs8) for t in rth], default=-1.0),
                    "inliers": lr.inliers, "ncc": lr.ncc, "overlap": lr.overlap, "flipped": lr.flipped,
                }
                n_new += 1
        dt = time.time() - t0
        self.n_new_pairs = n_new
        return dt


def pair_verified(v: dict[str, Any], m: int, nu: float, split: bool, cfg: dict) -> tuple[bool, float]:
    """Stage-2 decision and a ranking score for one cached pair."""
    s2 = cfg["stage2"]
    corr = max(v["corr_whole"], v["corr_regions"]) if split else v["corr_whole"]
    a = corr >= s2["corr64_min"]
    b = v["inliers"] >= m and v["ncc"] >= nu and v["overlap"] >= s2["min_overlap"]
    return a or b, max(corr if a else -1.0, v["ncc"] if b else -1.0)


def decide(ctx: Ctx, pairs: dict[int, list[int]], m: int, nu: float, split: bool, cfg: dict) -> dict[int, tuple[int, float]]:
    """Verified corpus images -> (best DB match, score)."""
    out: dict[int, tuple[int, float]] = {}
    for r, js in pairs.items():
        best = None
        for j in js:
            ok, sc = pair_verified(ctx.vcache[(r, j)], m, nu, split, cfg)
            if ok and (best is None or sc > best[1]):
                best = (j, sc)
        if best is not None:
            out[r] = best
    return out


def stage1(Smat: np.ndarray, ctx: Ctx, tau1: float, cfg: dict) -> tuple[dict, dict, dict]:
    s1 = cfg["stage1"]
    r1 = S.threshold_candidates(Smat, tau1, s1["top_db"])
    r2 = S.topk_per_db(Smat, s1["top_corpus_per_db"])
    return r1, r2, S.merge_pairs(r1, r2)


def rule1_hit_scores(Smat: np.ndarray, ctx: Ctx, rows: np.ndarray, top: int) -> np.ndarray:
    """Per positive: its max cosine if the source DB image is in its top-``top`` DB images, else -inf."""
    out = np.full(len(rows), -np.inf)
    for i, r in enumerate(rows):
        s = Smat[r]
        k = min(top, len(s))
        topk = np.argpartition(-s, k - 1)[:k]
        if ctx.src[r] in topk:
            out[i] = s.max()
    return out


def scores_for(emb: dict[str, np.ndarray], wh: E.Whitener, ctx: Ctx, split: bool, device: str) -> np.ndarray:
    units = wh(emb[f"units_{ctx.h}"].astype(np.float32))
    keep = np.ones(len(units), bool) if split else ctx.is_whole
    db8 = wh(emb["db8"].astype(np.float32))
    return S.pooled_scores(units[keep], ctx.owner[keep], len(ctx.meta), db8, device)


def family_table(ctx: Ctx, detected: set[int], keep: set[int] | None = None) -> dict[str, Any]:
    """Recall per family, sub-level and dataset; ``keep`` restricts the positives (e.g. after dropping some)."""
    t: dict[str, Any] = {}
    meta = ctx.meta
    for fam in T.FAMILIES:
        rows = np.flatnonzero((meta.kind == "pos") & (meta.family == fam))
        if keep is not None:
            rows = np.array([r for r in rows if r in keep], int)
        t[fam] = M.rate(sum(int(r in detected) for r in rows), len(rows))
        if fam in ("F2", "F3", "F4", "F6"):
            for lvl in sorted(meta.level[rows].unique()):
                rr = rows[meta.level[rows].to_numpy() == lvl]
                t[f"{fam}:{lvl}"] = M.rate(sum(int(r in detected) for r in rr), len(rr))
        for ds in ("figshare", "bdneuro"):
            rr = rows[meta.dataset[rows].to_numpy() == ds]
            t[f"{fam}:{ds}"] = M.rate(sum(int(r in detected) for r in rr), len(rr))
    core = ctx.core if keep is None else [r for r in ctx.core if r in keep]
    t["core_pooled"] = M.rate(sum(int(r in detected) for r in core), len(core))
    return t


def step_evaluate(cfg: dict, work: Path, device: str) -> None:
    rdir = Path(cfg["paths"]["results"])
    rdir.mkdir(parents=True, exist_ok=True)
    s1c, s2c, vs, gate = cfg["stage1"], cfg["stage2"], cfg["vsplit"], cfg["gate"]
    db = pd.read_csv(work / "db.csv", dtype={"pid": str})
    db_g = load_grays(work / "db_gray.npz")
    t0 = time.time()
    dbe = [V.make_db_entry(g) for g in db_g]
    print(f"DB verification entries: {time.time() - t0:.0f} s", flush=True)
    ctx = {h: Ctx(cfg, work, h, db) for h in HALVES}
    embs = {m: dict(np.load(work / f"emb_{m}.npz")) for m in cfg["embed"]["models"]}
    tinfo = {m: json.loads((work / f"emb_{m}.json").read_text()) for m in embs}
    wh = {m: E.Whitener.fit(embs[m]["whiten"].astype(np.float32), cfg["embed"]["whitening_floor_frac"]) for m in embs}
    res: dict[str, Any] = {"n": {h: {"bg": len(c.bg), "pos": len(c.pos), "core": len(c.core), "hn": len(c.hn)}
                                 for h, c in ctx.items()}, "db_size": len(db)}

    # ---------------------------------------------------------------- bake-off (dev, V-whole)
    dev = ctx["dev"]
    bake: dict[str, Any] = {}
    Sdev = {m: scores_for(embs[m], wh[m], dev, False, device) for m in embs}
    for m in embs:
        mx = Sdev[m].max(1)
        tau_b = S.tau_for_rate(mx[dev.bg], s1c["budget_rate"])
        hit = rule1_hit_scores(Sdev[m], dev, dev.core, s1c["top_db"]) >= tau_b
        y = np.r_[np.ones(len(dev.core)), np.zeros(len(dev.hn))]
        bake[m] = {"tau_1pct": tau_b, "stage1_recall_core": M.rate(int(hit.sum()), len(hit)),
                   "auroc_core_vs_hn": float(roc_auc_score(y, np.r_[mx[dev.core], mx[dev.hn]])),
                   "throughput_img_s": tinfo[m]["timing"]["throughput_img_s"]}
    best_recall = max(b["stage1_recall_core"]["rate"] for b in bake.values())
    close = [m for m in bake if bake[m]["stage1_recall_core"]["rate"] >= best_recall - 0.01]
    winner = max(close, key=lambda m: bake[m]["throughput_img_s"]) if len(close) > 1 else close[0]
    res["bakeoff_dev"] = bake
    res["winner"] = winner
    print("bake-off:", json.dumps(bake, indent=1), "winner", winner, flush=True)

    # ---------------------------------------------------------------- tuning on dev
    def tune(split: bool) -> dict[str, Any]:
        Sm = scores_for(embs[winner], wh[winner], dev, split, device)
        mx = Sm.max(1)
        hs = np.sort(rule1_hit_scores(Sm, dev, dev.core, s1c["top_db"]))[::-1]
        k = int(np.ceil(s1c["recall_target"] * len(hs)))
        tau_recall = float(hs[k - 1])
        tau_budget = S.tau_for_rate(mx[dev.bg], s1c["budget_rate"])
        tau1 = max(tau_recall, tau_budget)
        r1, r2, pairs = stage1(Sm, dev, tau1, cfg)
        dt = dev.verify_pairs(pairs, dbe, cfg)
        dev.save_cache()
        grid = []
        for mm in s2c["grid_m"]:
            for nu in s2c["grid_nu"]:
                ver = decide(dev, pairs, mm, nu, split, cfg)
                rec = sum(int(r in ver) for r in dev.core)
                grid.append({"m": mm, "nu": nu, "core_recall": rec / len(dev.core),
                             "hn_verified": sum(int(r in ver) for r in dev.hn),
                             "bg_verified": sum(int(r in ver) for r in dev.bg),
                             "f8_recall": float(np.mean([r in ver for r in np.flatnonzero(dev.meta.family == "F8")]))})
        lim = s2c["max_bg_flags_per_10k_dev"] * len(dev.bg) / 10000
        ok = [g for g in grid if g["hn_verified"] == 0 and g["bg_verified"] <= lim]
        pool = ok if ok else grid
        chosen = max(pool, key=lambda g: (round(g["core_recall"], 6), g["m"], g["nu"]))
        bg_units = np.isin(dev.owner, dev.bg)
        cost = (bg_units.sum() / len(dev.bg)) if split else 1.0
        return {"split": split, "tau1": tau1, "tau_recall": tau_recall, "tau_budget": tau_budget,
                "tau_binding": "recall" if tau_recall >= tau_budget else "budget",
                "stage1_rule1_recall_core": float(np.mean(rule1_hit_scores(Sm, dev, dev.core, s1c["top_db"]) >= tau1)),
                "bg_candidate_rate_rule1": float(np.mean(mx[dev.bg] >= tau1)),
                "n_pairs": int(sum(map(len, pairs.values()))), "n_candidate_images": len(pairs),
                "stage2_s_new_pairs": dt, "grid": grid, "constraints_met": bool(ok),
                "m": chosen["m"], "nu": chosen["nu"], "dev_core_recall": chosen["core_recall"],
                "dev_f8_recall": chosen["f8_recall"], "embeddings_per_bg_image": float(cost)}

    whole = tune(False)
    split = tune(True)
    adopt = (whole["dev_f8_recall"] < vs["adopt_if_f8_recall_below"]
             and split["dev_f8_recall"] - whole["dev_f8_recall"] >= vs["min_gain"]
             and split["embeddings_per_bg_image"] <= vs["max_cost_ratio"])
    final = split if adopt else whole
    res["tuning_dev"] = {"v_whole": whole, "v_split": split, "v_split_adopted": adopt}
    thresholds = {"model": winner, "v_split": adopt, "tau1": final["tau1"], "m": final["m"], "nu": final["nu"],
                  "corr64_min": s2c["corr64_min"], "lowe_ratio": s2c["lowe_ratio"],
                  "ransac_reproj_px": s2c["ransac_reproj_px"], "min_overlap": s2c["min_overlap"],
                  "top_db": s1c["top_db"], "top_corpus_per_db": s1c["top_corpus_per_db"],
                  "whitening_floor_frac": cfg["embed"]["whitening_floor_frac"],
                  "frozen_at": time.strftime("%Y-%m-%d %H:%M:%S")}
    (rdir / "thresholds.json").write_text(json.dumps(thresholds, indent=2), encoding="utf-8")
    print("frozen:", thresholds, flush=True)

    # ---------------------------------------------------------------- test (frozen)
    te = ctx["test"]
    Stest = scores_for(embs[winner], wh[winner], te, adopt, device)
    r1, r2, pairs = stage1(Stest, te, thresholds["tau1"], cfg)
    t0 = time.time()
    te.verify_pairs(pairs, dbe, cfg)
    t_stage2 = time.time() - t0
    te.save_cache()
    ver = decide(te, pairs, thresholds["m"], thresholds["nu"], adopt, cfg)
    det = set(ver)
    out: dict[str, Any] = {"recall": family_table(te, det)}
    mx = Stest.max(1)
    hit1 = rule1_hit_scores(Stest, te, te.core, s1c["top_db"]) >= thresholds["tau1"]
    in_pairs = np.array([te.src[r] in pairs.get(r, []) for r in te.core])
    out["stage1"] = {"rule1_recall_core": M.rate(int(hit1.sum()), len(hit1)),
                     "union_recall_core": M.rate(int(in_pairs.sum()), len(in_pairs)),
                     "bg_candidate_rate_rule1": float(np.mean(mx[te.bg] >= thresholds["tau1"])),
                     "n_pairs": int(sum(map(len, pairs.values()))), "n_candidate_images": len(pairs)}
    # recall if rule (ii) were dropped (scale check: rule ii is more generous in a 14k corpus than in 1.85M)
    ver1 = decide(te, r1, thresholds["m"], thresholds["nu"], adopt, cfg)
    out["recall_rule1_only"] = {"core_pooled": M.rate(sum(int(r in ver1) for r in te.core), len(te.core)),
                                "F8": M.rate(sum(int(r in ver1) for r in np.flatnonzero(te.meta.family == "F8")),
                                             int((te.meta.family == "F8").sum()))}
    hn_ver = [r for r in te.hn if r in det]
    out["hn_false_match"] = M.rate(len(hn_ver), len(te.hn))
    out["hn_false_match_by_variant"] = {v: M.rate(sum(int(r in det) for r in te.hn if te.meta.family[r] == v),
                                                  int(sum(te.meta.family[r] == v for r in te.hn))) for v in ("raw", "F9")}
    bg_ver = [r for r in te.bg if r in det]
    out["bg_verified"] = {"k": len(bg_ver), "n": len(te.bg), "per_10k": len(bg_ver) * 10000 / len(te.bg)}
    # identity
    ident = {"source": 0, "same_patient": 0, "other": 0}
    for r in te.pos:
        if r not in det:
            continue
        j = ver[r][0]
        if j == te.src[r]:
            ident["source"] += 1
        elif te.meta.dataset[r] == "figshare" and te.db_pid[j] == te.meta.pid[r]:
            ident["same_patient"] += 1
        else:
            ident["other"] += 1
    nver = sum(ident.values())
    out["identity"] = {k: M.rate(v, nver) for k, v in ident.items()}
    # runtime
    tt = tinfo[winner]["timing"]
    thr = tt["throughput_img_s"] / (final["embeddings_per_bg_image"] if adopt else 1.0)
    n_pairs = max(1, te.n_new_pairs)
    out["runtime"] = {"stage1_s_per_1000_images": 1000 / thr, "stage2_s_per_1000_pairs": 1000 * t_stage2 / n_pairs,
                      "projected_full_scan_stage1_h": gate["n_pmcoa_images"] / thr / 3600}
    # all three models on test, stage 1 only (reported once, at their dev 1 % thresholds)
    out["bakeoff_test"] = {}
    for m in embs:
        Sm = Stest if (m == winner and not adopt) else scores_for(embs[m], wh[m], te, False, device)
        mxm = Sm.max(1)
        hit = rule1_hit_scores(Sm, te, te.core, s1c["top_db"]) >= bake[m]["tau_1pct"]
        y = np.r_[np.ones(len(te.core)), np.zeros(len(te.hn))]
        out["bakeoff_test"][m] = {"stage1_recall_core": M.rate(int(hit.sum()), len(hit)),
                                  "bg_candidate_rate": float(np.mean(mxm[te.bg] >= bake[m]["tau_1pct"])),
                                  "auroc_core_vs_hn": float(roc_auc_score(y, np.r_[mxm[te.core], mxm[te.hn]]))}
    # baselines
    out["baselines"] = baselines(te, db_g, dbe, embs["resnet50"], det)
    # gate (condition 3 needs Kareem's labels; provisional = every background flag counted as false)
    cp = out["recall"]["core_pooled"]
    out["gate"] = {
        "1_core_recall": cp["rate"] >= gate["core_recall_min"] and cp["wilson95"][0] >= gate["core_recall_lower_min"],
        "2_hn_upper": out["hn_false_match"]["wilson95"][1] <= gate["hn_upper_max"],
        "3_bg_false_per_10k_provisional_all_false": out["bg_verified"]["per_10k"] <= gate["bg_false_per_10k_max"],
        "4_scan_hours": out["runtime"]["projected_full_scan_stage1_h"] <= gate["scan_hours_max"],
    }
    res["test"] = out
    res["environment"] = environment_info()
    res["models"] = {m: tinfo[m]["info"] for m in embs}
    (rdir / "results.json").write_text(json.dumps(res, indent=2, default=float), encoding="utf-8")
    write_flag_sheet(ctx, db, db_g, {"dev": decide(dev, stage1(scores_for(embs[winner], wh[winner], dev, adopt, device),
                                                               dev, thresholds["tau1"], cfg)[2],
                                                   thresholds["m"], thresholds["nu"], adopt, cfg), "test": ver},
                     work, rdir)
    print(json.dumps({k: res["test"][k] for k in ("gate", "hn_false_match", "bg_verified", "runtime")}, indent=1))
    print("core recall", res["test"]["recall"]["core_pooled"])


def baselines(te: Ctx, db_g: list[np.ndarray], dbe: list[V.DbEntry], emb_r50: dict[str, np.ndarray],
              det: set[int]) -> dict[str, Any]:
    rows = np.arange(len(te.meta))
    hs = B.hash_screens([te.grays[r] for r in rows], [d.img for d in dbe])
    th = np.stack([V.thumb64(g) for g in te.grays])
    _, b4 = B.corr64_screen(th, np.stack([d.thumbs8 for d in dbe]))
    units = E.l2n(emb_r50[f"units_{te.h}"].astype(np.float32))
    whole = te.is_whole
    Sraw = S.pooled_scores(units[whole], te.owner[whole], len(te.meta), E.l2n(emb_r50["db8"].astype(np.float32)))
    b5 = Sraw.max(1) >= B.COS_RAW_MIN
    flags = {**hs, "B4": b4, "B5": b5}
    out: dict[str, Any] = {}
    detv = np.array([r in det for r in rows])
    for name, f in flags.items():
        fset = set(np.flatnonzero(f))
        a_only = int((detv[te.core] & ~f[te.core]).sum())
        b_only = int((~detv[te.core] & f[te.core]).sum())
        out[name] = {"recall": family_table(te, fset), "hn_false_match": M.rate(int(f[te.hn].sum()), len(te.hn)),
                     "bg_flags": int(f[te.bg].sum()),
                     "mcnemar_vs_detector": {"detector_only": a_only, "baseline_only": b_only,
                                             "p": M.mcnemar_exact(a_only, b_only)}}
    return out


def fit_box(gray: np.ndarray, side: int) -> np.ndarray:
    """Resize to fit a ``side`` x ``side`` white box, keeping the aspect ratio."""
    h, w = gray.shape
    s = side / max(h, w)
    x = cv2.resize(gray, (max(1, round(w * s)), max(1, round(h * s))), interpolation=cv2.INTER_AREA)
    box = np.full((side, side), 255, np.uint8)
    box[:x.shape[0], :x.shape[1]] = x
    return box


def write_flag_sheet(ctx: dict[str, Ctx], db: pd.DataFrame, db_g: list[np.ndarray],
                     ver: dict[str, dict[int, tuple[int, float]]], work: Path, rdir: Path) -> None:
    """Side-by-side renders of every verified background image (for Kareem's labels) and a CSV sheet."""
    fdir = work / "flags"
    if fdir.is_dir():
        shutil.rmtree(fdir)
    fdir.mkdir(parents=True)
    rows = []
    for h, c in ctx.items():
        for r in c.bg:
            if r not in ver[h]:
                continue
            j, sc = ver[h][r]
            v = c.vcache[(r, j)]
            fid = f"{h}_{len([x for x in rows if x['half'] == h]):03d}"
            a = fit_box(c.grays[r], 256)
            b = cv2.resize(db_g[j], (256, 256), interpolation=cv2.INTER_AREA)
            bf = np.ascontiguousarray(np.fliplr(b))
            canvas = np.hstack([a, np.full((256, 8), 255, np.uint8), b, np.full((256, 8), 255, np.uint8), bf])
            cv2.imwrite(str(fdir / f"{fid}.png"), canvas)
            rows.append({"flag_id": fid, "half": h, "pmc_name": c.meta["name"][r], "db_id": j,
                         "db_source": db.source[j], "db_pid": db.pid[j] if isinstance(db.pid[j], str) else "",
                         "score": round(sc, 4), "corr_whole": round(v["corr_whole"], 4), "inliers": v["inliers"],
                         "ncc": round(v["ncc"], 4), "overlap": round(v["overlap"], 3), "label": ""})
    pd.DataFrame(rows, columns=["flag_id", "half", "pmc_name", "db_id", "db_source", "db_pid", "score", "corr_whole",
                                "inliers", "ncc", "overlap", "label"]).to_csv(rdir / "background_flags.csv", index=False)
    print(f"background flags: {len(rows)} (renders in {fdir})", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", required=True)
    ap.add_argument("--step", choices=["fetch", "build", "embed", "evaluate", "all"], default="all")
    a = ap.parse_args()
    cfg = load_config(a.config)
    work = Path(cfg["paths"]["work"])
    work.mkdir(parents=True, exist_ok=True)
    shutil.copy(a.config, work / "config.yaml")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if a.step in ("fetch", "all"):
        step_fetch(cfg, work)
    if a.step in ("build", "all"):
        step_build(cfg, work)
    if a.step in ("embed", "all"):
        step_embed(cfg, work, device)
    if a.step in ("evaluate", "all"):
        step_evaluate(cfg, work, device)


if __name__ == "__main__":
    main()
