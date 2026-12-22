"""EXP-023 amendment 1: second search for duplicate patient IDs with the frozen EXP-016 detector.

Figshare against Figshare, only across different patient IDs. Stage 1 reuses the EXP-017 DB embeddings
(DINOv2-S/14, 8 orientations, whitened as in EXP-017); candidates follow the EXP-017 rules (i) and (ii);
stage 2 is the frozen pixel rule (``mediscan.dedup.stage2.decide_pair``). Nothing is tuned here.

Not independent of the EXP-016 G2 review: the detector's thresholds were repaired against a ground truth
that used those labels.

Usage (from the repository root):
    .venv/Scripts/python scripts/exp023_second_search.py [--workers 8]
"""

from __future__ import annotations

import argparse
import json
import re
import time
from multiprocessing import Pool
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from mediscan.data.figshare import read_case
from mediscan.dedup import embed as E
from mediscan.dedup import stage2 as S2
from mediscan.dedup import transforms as T
from mediscan.dedup import verify as V

META = Path("data/processed/figshare_256/metadata.csv")
MAT = Path("dataset/dataset/data")
E16 = Path("project-log/experiments/EXP-016-detector-validation")
QUERY_DB = Path("project-log/experiments/EXP-017-pmcoa-scan/query_db.csv")
DB8 = Path("outputs/exp017/db8_dinov2_s14.npy")
WHITEN = Path("outputs/exp016/emb_dinov2_s14.npz")
WORK = Path("outputs/exp023")
RES = Path("project-log/experiments/EXP-023-duplicate-id-review")


def stem(pid: str) -> str:
    return re.sub(r"[A-Za-z]+$", "", pid) if pid.startswith("MR") else pid


def pair_key(a: str, b: str) -> str:
    return " | ".join(sorted((a, b)))


def stage1(thr: dict, pid: np.ndarray, top_db: int, top_q: int) -> pd.DataFrame:
    """Candidate (query row, DB row) pairs by the EXP-017 rules, other-ID DB slices only."""
    n = len(pid)
    db = pd.read_csv(QUERY_DB)
    assert (db.key.to_numpy()[:n] == np.array([f"figshare:{i}" for i in range(n)])).all()
    wh = E.Whitener.fit(np.load(WHITEN)["whiten"].astype(np.float32), thr["whitening_floor_frac"])
    d8 = wh(np.load(DB8)[:8 * n].astype(np.float32))  # row 8j+k = slice j, orientation k
    q = d8[0::8]  # each slice as stored
    S = np.empty((n, n), np.float32)
    for b in range(0, n, 256):
        S[b:b + 256] = (q[b:b + 256] @ d8.T).reshape(-1, n, 8).max(2)
    S[pid[:, None] == pid[None, :]] = -2.0  # same ID (and the slice itself) excluded
    top_i = np.argsort(-S, axis=1)[:, :top_db]
    rule_i = S.max(1) >= thr["tau1"]
    r1 = [(i, int(j)) for i in np.flatnonzero(rule_i) for j in top_i[i]]
    top_ii = np.argsort(-S, axis=0)[:top_q]  # per DB slice: its top queries
    r2 = [(int(i), j) for j in range(n) for i in top_ii[:, j]]
    c = pd.DataFrame(sorted(set(r1) | set(r2)), columns=["q", "d"])
    c["cos"] = S[c.q, c.d]
    s1, s2 = set(r1), set(r2)
    c["rule_i"] = [p in s1 for p in zip(c.q, c.d)]
    c["rule_ii"] = [p in s2 for p in zip(c.q, c.d)]
    print(f"stage 1: {len(c)} candidate slice pairs ({c.rule_i.sum()} rule i, {c.rule_ii.sum()} rule ii); "
          f"{int(rule_i.sum())} queries with max cos >= tau1", flush=True)
    return c


# ---------------------------------------------------------------- stage 2 workers (spawn-safe)
_W: dict[str, Any] = {}


def _init(imgs_path: str, thr: dict) -> None:
    import cv2
    cv2.setNumThreads(1)
    z = np.load(imgs_path, allow_pickle=True)
    _W.update(imgs=list(z["imgs"]), thr=thr, ents={})


def _ent(j: int) -> V.DbEntry:
    if j not in _W["ents"]:
        if len(_W["ents"]) > 300:  # bounded cache (memory)
            _W["ents"].clear()
        _W["ents"][j] = V.make_db_entry(_W["imgs"][j])
    return _W["ents"][j]


def _task(t: tuple[int, list[int]]) -> list[dict[str, Any]]:
    i, js = t
    g = _W["imgs"][i]
    prep = V.prepare_corpus(g)
    feats = V.sift_features(prep)
    th = V.thumb64(g)
    return [{"q": i, "d": j, **S2.pair_record(prep, feats, th, _ent(j), _W["thr"]["lowe_ratio"],
                                               _W["thr"]["ransac_reproj_px"])} for j in js]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    t0 = time.time()
    thr = json.loads((E16 / "thresholds_repair.json").read_text())
    meta = pd.read_csv(META, dtype={"pid": str})
    pid = meta.pid.to_numpy()
    cand = stage1(thr, pid, thr["top_db"], thr["top_corpus_per_db"])

    WORK.mkdir(parents=True, exist_ok=True)
    imgs_path = WORK / "figshare_minmax.npz"
    if not imgs_path.is_file():
        imgs = np.empty(len(meta), object)
        for i, f in enumerate(meta.file):
            imgs[i] = T.minmax_u8(read_case(MAT / f"{f}.mat").image)
        np.savez(imgs_path, imgs=imgs)
    tasks = [(int(i), [int(j) for j in g.d]) for i, g in cand.groupby("q")]
    with Pool(a.workers, initializer=_init, initargs=(str(imgs_path), thr)) as pool:
        recs = [r for res in pool.imap_unordered(_task, tasks, chunksize=8) for r in res]
    ver = cand.merge(pd.DataFrame(recs), on=["q", "d"])
    assert len(ver) == len(cand)
    dec = [S2.decide_pair(r, thr) for r in ver.to_dict("records")]
    ver["verified"] = [d[0] for d in dec]
    ver["score"] = [d[1] for d in dec]
    ver["pid_q"], ver["pid_d"] = pid[ver.q], pid[ver.d]
    ver["pid_pair"] = [pair_key(x, y) for x, y in zip(ver.pid_q, ver.pid_d)]
    ver.to_csv(WORK / "second_search_slicepairs.csv.gz", index=False)

    v = ver[ver.verified]
    sheet = pd.read_csv(E16 / "audit_review_sheet.csv")
    g2 = set(sheet.loc[sheet.audit == "G2", "pid_pair"])
    ids = pd.Series(meta.pid.unique())
    stems = {pair_key(x, y) for _, s in ids.groupby(ids.map(stem)) for x in s for y in s if x < y}
    fold = meta.groupby("pid").fold.first()
    agg = (v.groupby("pid_pair")
           .agg(n_verified_slice_pairs=("score", "size"), best_score=("score", "max"),
                max_inliers=("inliers", "max"), max_ncc=("ncc", "max"), max_corr=("corr", "max"))
           .reset_index())
    agg["in_exp016_g2"] = agg.pid_pair.isin(g2)
    agg["in_li_stem_groups"] = agg.pid_pair.isin(stems)
    agg["folds"] = [" | ".join(str(int(fold[p])) for p in pp.split(" | ")) for pp in agg.pid_pair]
    agg = agg.sort_values("best_score", ascending=False)
    RES.mkdir(parents=True, exist_ok=True)
    agg.to_csv(RES / "second_search_id_pairs.csv", index=False)
    summ = {"n_candidates": int(len(ver)), "n_verified_slice_pairs": int(len(v)),
            "n_id_pairs": int(len(agg)), "n_id_pairs_in_g2": int(agg.in_exp016_g2.sum()),
            "n_id_pairs_in_stem_groups": int(agg.in_li_stem_groups.sum()),
            "g2_pairs_not_found": sorted(g2 - set(agg.pid_pair)),
            "new_id_pairs": sorted(set(agg.pid_pair) - g2 - stems),
            "seconds": round(time.time() - t0, 1), "thresholds": {k: thr[k] for k in thr if k != "removed_db_ids"}}
    (RES / "second_search_summary.json").write_text(json.dumps(summ, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in summ.items() if k != "thresholds"}, indent=1))


if __name__ == "__main__":
    main()
