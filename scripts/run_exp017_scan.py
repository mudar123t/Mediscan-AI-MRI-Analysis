"""EXP-017 stage 1 (session A2): scan all 1,848,719 PMC-OA images with the frozen EXP-016 detector.

Pre-specification: ``project-log/experiments/EXP-017-pmcoa-scan.md`` (approved) + amendment 4.
Frozen from EXP-016 (``thresholds_repair.json``): DINOv2 ViT-S/14, whitening fitted on the EXP-016
PMC-OA whitening sample, tau1, gutter-only V-split (whole image + gutter regions of images with a
longer side >= 400 px or an aspect ratio >= 1.5), rule (i) top-5 DB images, rule (ii) top-10 corpus
images per DB image. Stage 2 (pixel verification) is A3 and is not run here.

Steps (each resumable; finished parts are skipped):
    db      DINOv2 raw embeddings of the query DB (``query_db.csv``) in 8 orientations
    index   central directory of the local ``images.zip`` (+ SHA-256 check)
    scan    chunks of 10,000 zip entries: decode, units, embed (raw fp16 kept), score, chunk candidates
    merge   rule (i) at tau1, records at tau_rec = tau1 - 0.05, rule (ii) heaps -> candidates.csv.gz + summary

Usage:
    .venv/Scripts/python scripts/run_exp017_scan.py --config configs/exp017_scan.yaml --step db
    bash scripts/run_exp017_scan.sh      # index + scan with auto-retry, then merge
"""

from __future__ import annotations

import argparse
import ctypes
import json
import re
import sys
import threading
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

from mediscan.dedup import embed as E
from mediscan.dedup import panels, pmcoa
from mediscan.dedup import querysets as Q
from mediscan.dedup import transforms as T
from mediscan.utils.repro import environment_info, load_config

MODEL = "dinov2_s14"


def keep_awake() -> None:
    """Ask Windows not to sleep while this process runs (ES_CONTINUOUS | ES_SYSTEM_REQUIRED)."""
    if sys.platform == "win32":
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001)


def frozen(cfg: dict) -> dict:
    thr = json.loads(Path(cfg["paths"]["exp016_thresholds"]).read_text())
    assert thr["model"] == MODEL and thr["v_split"] == "gutter", thr
    return thr


def whitener(cfg: dict) -> E.Whitener:
    emb = np.load(Path(cfg["paths"]["exp016_work"]) / f"emb_{MODEL}.npz")
    return E.Whitener.fit(emb["whiten"].astype(np.float32), frozen(cfg)["whitening_floor_frac"])


# ============================================================================ db
def step_db(cfg: dict, work: Path, device: str) -> None:
    out = work / f"db8_{MODEL}.npy"
    if out.is_file():
        return
    p = cfg["paths"]
    db = pd.read_csv(Path(p["results"]) / "query_db.csv")
    loaded = {
        "figshare": Q.load_figshare(Path(p["figshare_mat"]), Path(p["figshare_meta"])),
        "nickparvar": Q.load_nickparvar(Path(p["nickparvar_dir"])),
        "brisc": Q.load_brisc(Path(p["brisc_zip"]), p["brisc_prefix"]),
        "bdneuro": Q.load_bdneuro_truly_clean(Path(p["bdneuro_zip"]), Path(p["bdneuro_meta"]),
                                              Path(p["exp016_work"]) / "db.csv", Path(p["exp016_thresholds"])),
    }
    by_key = {q.key: q for s in loaded.values() for q in s}
    grays = [by_key[k].gray() for k in db.key]
    model, info = E.load_model(MODEL, Path(p["weights"]), device)
    t0 = time.time()
    raw = E.embed(model, E.SPECS[MODEL], 8 * len(grays), E.db_orientations(grays), device,
                  cfg["scan"]["batch"])
    np.save(out, raw.astype(np.float16))
    (work / "db8_info.json").write_text(json.dumps({"info": info, "n_db": len(grays), "seconds": time.time() - t0}))
    print(f"DB embedded: {len(grays)} images x 8 in {time.time() - t0:.0f} s", flush=True)


# ============================================================================ index
def step_index(cfg: dict, work: Path) -> dict[str, np.ndarray]:
    path = work / "zip_index.npz"
    if path.is_file():
        return pmcoa.load_index(path)
    zp = Path(cfg["paths"]["pmcoa_zip"])
    sha = E.sha256_file(zp)
    if sha != cfg["pmcoa"]["zip_sha256"]:
        raise SystemExit(f"images.zip SHA-256 mismatch: {sha}")
    with zipfile.ZipFile(zp) as z:
        infos = [i for i in z.infolist() if not i.is_dir()]
    idx = {"names": np.array([i.filename for i in infos]),
           "offsets": np.array([i.header_offset for i in infos], np.int64),
           "csize": np.array([i.compress_size for i in infos], np.int64),
           "ctype": np.array([i.compress_type for i in infos], np.int16)}
    if len(idx["names"]) != cfg["pmcoa"]["n_entries"]:
        raise SystemExit(f"expected {cfg['pmcoa']['n_entries']} entries, got {len(idx['names'])}")
    np.savez_compressed(path, **idx)
    print(f"index: {len(idx['names'])} entries, SHA-256 OK", flush=True)
    return idx


# ============================================================================ scan
def read_chunk(zp: Path, idx: dict[str, np.ndarray], rows: np.ndarray) -> list[bytes]:
    """Read the raw entries ``rows`` of the local zip (one file handle, offset order)."""
    out: list[bytes] = [b""] * len(rows)
    with open(zp, "rb") as fh:
        for i in np.argsort(idx["offsets"][rows]):
            r = int(rows[i])
            name_len = len(str(idx["names"][r]).encode("utf-8"))

            def read(off: int, n: int) -> bytes:
                fh.seek(off)
                return fh.read(n)

            out[i] = pmcoa.fetch_entry(read, int(idx["offsets"][r]), name_len, int(idx["csize"][r]),
                                       int(idx["ctype"][r]))
    return out


def units_of(data: bytes) -> tuple[np.ndarray | None, list[tuple[int, int, int, int]]]:
    """Decoded grey image (None if undecodable) and its gutter regions (frozen gutter-only V-split)."""
    try:
        g = T.decode_gray(data)
    except Exception:  # noqa: BLE001 - corrupt entries are counted, not fatal
        return None, []
    regs = panels.gutter_regions(g) if panels.needs_split(*g.shape) else []
    return g, regs


def prepare(cfg: dict, zp: Path, idx: dict[str, np.ndarray], c: int, pool: ThreadPoolExecutor) -> dict[str, Any]:
    n = len(idx["names"])
    rows = np.arange(c * cfg["scan"]["chunk"], min(n, (c + 1) * cfg["scan"]["chunk"]))
    blobs = read_chunk(zp, idx, rows)
    dec = list(pool.map(units_of, blobs))
    owner, region, crops, bad = [], [], [], []
    for i, (g, regs) in enumerate(dec):
        if g is None:
            bad.append(i)
            continue
        owner.append(i)
        region.append((-1, -1, -1, -1))
        crops.append(g)
        for (y0, y1, x0, x1) in regs:
            owner.append(i)
            region.append((y0, y1, x0, x1))
            crops.append(np.ascontiguousarray(g[y0:y1, x0:x1]))
    return {"rows": rows, "owner": np.array(owner, np.int32), "region": np.array(region, np.int32).reshape(-1, 4),
            "crops": crops, "bad": np.array(bad, np.int32)}


@torch.no_grad()
def score_chunk(units_w: np.ndarray, owner: np.ndarray, n_img: int, db8: torch.Tensor, top_db: int,
                top_corpus: int, block: int) -> dict[str, np.ndarray]:
    """Max cosine per (image, DB image) over units and 8 orientations; rule-(i) top lists and per-DB top lists."""
    n_db = db8.shape[0] // 8
    dev = db8.device
    S = torch.full((n_img, n_db), -2.0, device=dev)
    own = torch.from_numpy(owner.astype(np.int64)).to(dev)
    for b in range(0, len(units_w), block):
        q = torch.from_numpy(units_w[b:b + block]).to(dev)
        s = (q @ db8.T).view(len(q), n_db, 8).amax(2)
        S.scatter_reduce_(0, own[b:b + block, None].expand(-1, n_db), s, reduce="amax")
    v, j = torch.topk(S, min(top_db, n_db), dim=1)
    cv, cr = torch.topk(S, min(top_corpus, n_img), dim=0)
    return {"top_val": v.cpu().numpy(), "top_db": j.cpu().numpy().astype(np.int32),
            "col_val": cv.cpu().numpy(), "col_row": cr.cpu().numpy().astype(np.int32)}


def step_scan(cfg: dict, work: Path, device: str, max_chunks: int | None) -> None:
    keep_awake()
    sc = cfg["scan"]
    idx = step_index(cfg, work)
    zp = Path(cfg["paths"]["pmcoa_zip"])
    cdir = work / "chunks"
    cdir.mkdir(exist_ok=True)
    n_chunks = -(-len(idx["names"]) // sc["chunk"])
    todo = [c for c in range(n_chunks) if not (cdir / f"c{c:04d}.done").is_file()]
    if max_chunks is not None:
        todo = todo[:max_chunks]
    print(f"scan: {n_chunks} chunks, {len(todo)} to do", flush=True)
    if not todo:
        return
    wh = whitener(cfg)
    db8 = torch.from_numpy(wh(np.load(work / f"db8_{MODEL}.npy").astype(np.float32))).to(device)
    model, _ = E.load_model(MODEL, Path(cfg["paths"]["weights"]), device)
    spec = E.SPECS[MODEL]
    pool = ThreadPoolExecutor(sc["decode_threads"])
    loader = ThreadPoolExecutor(1)
    nxt = loader.submit(prepare, cfg, zp, idx, todo[0], pool)
    t_start = time.time()
    for k, c in enumerate(todo):
        t0 = time.time()
        ch = nxt.result()
        if k + 1 < len(todo):
            nxt = loader.submit(prepare, cfg, zp, idx, todo[k + 1], pool)
        t1 = time.time()
        crops = ch["crops"]
        raw = E.embed(model, spec, len(crops), lambda i: crops[i], device, sc["batch"])
        t2 = time.time()
        sco = score_chunk(wh(raw), ch["owner"], len(ch["rows"]), db8, cfg["scan"]["top_db"],
                          cfg["scan"]["top_corpus_per_db"], sc["score_chunk"])
        np.savez(cdir / f"c{c:04d}_emb.npz", raw=raw.astype(np.float16), owner=ch["owner"], region=ch["region"],
                 rows=ch["rows"], bad=ch["bad"])
        np.savez(cdir / f"c{c:04d}_cand.npz", rows=ch["rows"], bad=ch["bad"], **sco)
        (cdir / f"c{c:04d}.done").write_text(json.dumps({
            "units": len(crops), "images": len(ch["rows"]), "bad": len(ch["bad"]),
            "wait_s": round(t1 - t0, 1), "embed_s": round(t2 - t1, 1), "total_s": round(time.time() - t0, 1)}))
        done = k + 1
        rate = done / (time.time() - t_start)
        print(f"chunk {c:04d}: {len(crops)} units, {len(ch['bad'])} bad, wait {t1 - t0:.1f} s, embed {t2 - t1:.1f} s, "
              f"{time.time() - t0:.1f} s | {done}/{len(todo)}, ETA {(len(todo) - done) / rate / 3600:.2f} h "
              f"({time.strftime('%H:%M:%S')})", flush=True)
    loader.shutdown()
    pool.shutdown()


# ============================================================================ merge
def step_merge(cfg: dict, work: Path, device: str) -> None:
    sc, thr = cfg["scan"], frozen(cfg)
    tau1 = thr["tau1"]
    tau_rec = tau1 - sc["tau_rec_offset"]
    idx = pmcoa.load_index(work / "zip_index.npz")
    cdir = work / "chunks"
    n_chunks = -(-len(idx["names"]) // sc["chunk"])
    missing = [c for c in range(n_chunks) if not (cdir / f"c{c:04d}.done").is_file()]
    if missing:
        raise SystemExit(f"{len(missing)} chunks not done, e.g. {missing[:5]}")
    db = pd.read_csv(Path(cfg["paths"]["results"]) / "query_db.csv")
    n_db = len(db)
    rec_rows, rec_db, rec_val, rec_rank = [], [], [], []
    col_val = np.full((0, n_db), -2.0, np.float32)
    col_row = np.zeros((0, n_db), np.int64)
    n_bad, maxcos, stats = 0, [], []
    for c in range(n_chunks):
        z = np.load(cdir / f"c{c:04d}_cand.npz")
        rows, tv, tj = z["rows"], z["top_val"], z["top_db"]
        n_bad += len(z["bad"])
        good = np.ones(len(rows), bool)
        good[z["bad"]] = False
        maxcos.append(np.where(good, tv[:, 0], np.nan))
        sel = np.flatnonzero(good & (tv[:, 0] >= tau_rec))
        for r in sel:
            for k in range(tv.shape[1]):
                rec_rows.append(rows[r]); rec_db.append(tj[r, k]); rec_val.append(tv[r, k]); rec_rank.append(k)
        # merge per-DB top lists (exact: the global top-10 is inside the union of chunk top-10s)
        cv, cr = z["col_val"], rows[z["col_row"]]
        cv = np.where(good[z["col_row"]], cv, -2.0)
        allv = np.concatenate([col_val, cv])
        allr = np.concatenate([col_row, cr])
        o = np.argsort(-allv, axis=0, kind="stable")[:sc["top_corpus_per_db"]]
        col_val = np.take_along_axis(allv, o, 0)
        col_row = np.take_along_axis(allr, o, 0)
        stats.append(json.loads((cdir / f"c{c:04d}.done").read_text()))
    maxcos = np.concatenate(maxcos)
    r1 = pd.DataFrame({"zip_row": rec_rows, "db_id": rec_db, "cos": rec_val, "rank_i": rec_rank})
    r1["rule_i"] = r1.groupby("zip_row").cos.transform("max") >= tau1
    r2 = pd.DataFrame({"zip_row": col_row.T.ravel(), "db_id": np.repeat(np.arange(n_db), col_row.shape[0]),
                       "cos_ii": col_val.T.ravel(), "rank_ii": np.tile(np.arange(col_row.shape[0]), n_db)})
    cand = r1.merge(r2, on=["zip_row", "db_id"], how="outer")
    cand["cos"] = cand.cos.fillna(cand.cos_ii)
    cand["rule_ii"] = cand.rank_ii.notna()
    cand["rule_i"] = cand.rule_i.fillna(False).astype(bool)
    # images entering stage 2 (pre-spec): rule (i) at tau1 (top-5 DB) or rule (ii); tau_rec rows are sensitivity
    cand["stage2"] = cand.rule_i | cand.rule_ii
    cand = cand.drop(columns=["cos_ii"])
    cand["name"] = idx["names"][cand.zip_row.to_numpy()]
    cand["db_key"] = db.key.to_numpy()[cand.db_id.to_numpy()]
    cand["db_set"] = db.set.to_numpy()[cand.db_id.to_numpy()]
    cand = add_orientation(cand, cdir, cfg, work, device)
    cand.sort_values(["zip_row", "cos"], ascending=[True, False]).to_csv(work / "candidates.csv.gz", index=False)

    pmc = pd.Series(idx["names"]).str.extract(r"PMC(\d+)_")[0].astype(float)
    good_cos = maxcos[~np.isnan(maxcos)]
    summ = {
        "n_entries": int(len(idx["names"])), "undecodable": int(n_bad),
        "n_units": int(sum(s["units"] for s in stats)),
        "units_per_image": sum(s["units"] for s in stats) / (len(idx["names"]) - n_bad),
        "scan_hours_sum_of_chunks": sum(s["total_s"] for s in stats) / 3600,
        "tau1": tau1, "tau_rec": tau_rec, "db_size": int(n_db),
        "images_maxcos_ge_tau1": int((good_cos >= tau1).sum()),
        "images_maxcos_ge_tau_rec": int((good_cos >= tau_rec).sum()),
        "candidate_images_stage2": int(cand[cand.stage2].zip_row.nunique()),
        "candidate_pairs_stage2": int(cand.stage2.sum()),
        "rule_ii_only_images": int(cand[cand.rule_ii & ~cand.rule_i].zip_row.nunique()),
        "candidate_images_by_db_set": cand[cand.stage2].groupby("db_set").zip_row.nunique().to_dict(),
        "pmcid_range": [int(pmc.min()), int(pmc.max())], "pmcid_unparsed": int(pmc.isna().sum()),
        "n_articles": int(pmc.nunique()),
        "maxcos_quantiles": {q: float(np.quantile(good_cos, q)) for q in (0.5, 0.9, 0.99, 0.999)},
        "environment": environment_info(),
    }
    res = Path(cfg["paths"]["results"])
    (res / "scan_summary.json").write_text(json.dumps(summ, indent=2, default=str), encoding="utf-8")
    print(json.dumps({k: v for k, v in summ.items() if k != "environment"}, indent=1, default=str), flush=True)


def add_orientation(cand: pd.DataFrame, cdir: Path, cfg: dict, work: Path, device: str) -> pd.DataFrame:
    """For every pair: the corpus unit (region) and DB orientation that give its cosine."""
    wh = whitener(cfg)
    db8 = wh(np.load(work / f"db8_{MODEL}.npy").astype(np.float32))
    n_db = len(db8) // 8
    chunk = cfg["scan"]["chunk"]
    cand = cand.reset_index(drop=True)
    orient = np.full(len(cand), -1, np.int8)
    region = np.full((len(cand), 4), -1, np.int32)
    for c, g in cand.groupby(cand.zip_row // chunk):
        z = np.load(cdir / f"c{int(c):04d}_emb.npz")
        units = wh(z["raw"].astype(np.float32))
        loc = z["rows"][z["owner"]]  # ascending: units are stored in image order
        lo = np.searchsorted(loc, g.zip_row.to_numpy(), "left")
        hi = np.searchsorted(loc, g.zip_row.to_numpy(), "right")
        for i, r, a0, a1 in zip(g.index, g.itertuples(), lo, hi):
            u = np.arange(a0, a1)
            s = units[u] @ db8.reshape(n_db, 8, -1)[int(r.db_id)].T  # (units, 8)
            a, b = np.unravel_index(np.argmax(s), s.shape)
            orient[i] = b
            region[i] = z["region"][u[a]]
    cand["orientation"] = [T.DIHEDRAL_NAMES[k] for k in orient]
    cand["region"] = [",".join(map(str, x)) if x[0] >= 0 else "whole" for x in region]
    return cand


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", required=True)
    ap.add_argument("--step", required=True, choices=["db", "index", "scan", "merge"])
    ap.add_argument("--max-chunks", type=int, default=None, help="scan at most this many chunks (smoke test)")
    a = ap.parse_args()
    cfg = load_config(a.config)
    work = Path(cfg["paths"]["work"])
    work.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if a.step == "db":
        step_db(cfg, work, device)
    elif a.step == "index":
        step_index(cfg, work)
    elif a.step == "scan":
        step_scan(cfg, work, device, a.max_chunks)
    else:
        step_merge(cfg, work, device)


if __name__ == "__main__":
    main()
