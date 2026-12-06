"""EXP-017 amendment 4: copy-audit of the query sets before the PMC-OA scan (attribution step).

Each Nickparvar, BRISC and truly-clean BDNeuro image is compared with every earlier set (order
Figshare, Nickparvar, BRISC, BDNeuro) using the EXP-016 amendment-2 G1 method: its 10 nearest images
of the reference set by SSCD (whitened with the EXP-016 PMC-OA sample, 8 reference orientations),
each pair SIFT-verified with a similarity and an affine model, classes strong / borderline / none.

Rule (amendment 4): strong -> a copy, attributed to the canonical image of its match, not a separate
query; borderline -> excluded from the query DB and listed for review in A3; none -> kept.

Outputs: ``<results>/attribution.csv``, ``attribution_summary.json`` and ``query_db.csv`` (the scan DB).

Usage:
    .venv/Scripts/python scripts/audit_exp017_querysets.py --config configs/exp017_scan.yaml
"""

from __future__ import annotations

import argparse
import json
import time
from multiprocessing import Pool
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pandas as pd
import torch

from mediscan.dedup import embed as E
from mediscan.dedup import querysets as Q
from mediscan.dedup import search as S
from mediscan.dedup import transforms as T
from mediscan.dedup import verify as V
from mediscan.utils.repro import environment_info, load_config

ORDER = ("figshare", "nickparvar", "brisc", "bdneuro")
REFS = {"nickparvar": ("figshare",), "brisc": ("figshare", "nickparvar"), "bdneuro": ("nickparvar", "brisc")}
# BDNeuro vs Figshare is not repeated: the 374 images are the ones the EXP-016 G1 audit kept.


def klass(inl: int, ncc: float, ov: float, ac: dict) -> str:
    if ov >= ac["min_overlap"] and inl >= ac["strong"][0] and ncc >= ac["strong"][1]:
        return "strong"
    if ov < ac["min_overlap"] or inl < ac["none"][0] or ncc < ac["none"][1]:
        return "none"
    return "borderline"


# ----------------------------------------------------------------------------- worker side
_W: dict[str, Any] = {}


def _init(ref_paths: dict[str, str], ac: dict) -> None:
    cv2.setNumThreads(1)
    _W["refs"] = {k: np.load(p, mmap_mode="r") for k, p in ref_paths.items()}
    _W["ac"] = ac
    _W["ents"] = {}


def _ent(rset: str, j: int) -> V.DbEntry:
    key = (rset, j)
    if key not in _W["ents"]:
        if len(_W["ents"]) > 4000:
            _W["ents"].clear()
        _W["ents"][key] = V.make_db_entry(np.ascontiguousarray(_W["refs"][rset][j]))
    return _W["ents"][key]


def _task(t: tuple[str, bytes, str, list[int]]) -> dict[str, Any]:
    """Best reference match of one query image within one reference set (G1 rule, early stop on strong)."""
    qkey, data, rset, cands = t
    ac = _W["ac"]
    q = V.prepare_corpus(T.decode_gray(data))
    qf = V.sift_features(q)
    best, n_ver = None, 0
    for j in cands:
        for affine in (False, True):
            r = V.local_verify(q, qf, _ent(rset, j), affine=affine)
            n_ver += 1
            k = klass(r.inliers, r.ncc, r.overlap, ac)
            key = (k == "strong", r.overlap >= ac["min_overlap"], r.inliers, r.ncc)
            if best is None or key > best[0]:
                best = (key, j, r, "affine" if affine else "similarity", k)
            if k == "strong":
                break
        if best is not None and best[4] == "strong":
            break
    _, j, r, model, k = best
    return {"key": qkey, "ref_set": rset, "ref_idx": int(j), "inliers": r.inliers, "ncc": round(r.ncc, 4),
            "overlap": round(r.overlap, 3), "model": model, "class": k, "n_verified": n_ver}


# ----------------------------------------------------------------------------- main side
def to256(img: Q.QueryImage) -> np.ndarray:
    return cv2.resize(img.gray(), (V.DB_SIZE, V.DB_SIZE), interpolation=cv2.INTER_AREA)


def embed_set(model, spec, imgs: list[Q.QueryImage], eight: bool, device: str, cache: Path,
              wh: E.Whitener) -> np.ndarray:
    if cache.is_file():
        return wh(np.load(cache).astype(np.float32))
    if eight:
        get = lambda i: T.dihedral(imgs[i // 8].gray(), i % 8)  # noqa: E731
        n = 8 * len(imgs)
    else:
        get = lambda i: imgs[i].gray()  # noqa: E731
        n = len(imgs)
    raw = E.embed(model, spec, n, get, device)
    np.save(cache, raw.astype(np.float16))
    return wh(raw)


def resolve(att: pd.DataFrame, sets: dict[str, list[Q.QueryImage]]) -> pd.DataFrame:
    """Canonical source of every query image, walking the sets in ORDER."""
    canon: dict[str, str] = {q.key: q.key for q in sets["figshare"]}
    by_key = {k: g.set_index("ref_set") for k, g in att.groupby("key")}
    rows = []
    for s in ORDER[1:]:
        for q in sets[s]:
            sub = by_key[q.key]
            status, canonical, via = "kept", q.key, ""
            for rset in REFS[s]:
                if rset in sub.index and sub.loc[rset, "class"] == "strong":
                    ref_key = sets[rset][int(sub.loc[rset, "ref_idx"])].key
                    c = canon.get(ref_key, "")
                    status, canonical, via = ("copy", c, rset) if c else ("excluded_chain", "", rset)
                    break
            else:
                if any(sub.loc[r, "class"] == "borderline" for r in REFS[s] if r in sub.index):
                    status, canonical = "excluded_borderline", ""
            if status in ("kept", "copy"):
                canon[q.key] = canonical
            rec = {"key": q.key, "set": s, "class_name": q.class_name, "status": status, "canonical": canonical,
                   "via": via}
            for rset in REFS[s]:
                if rset in sub.index:
                    x = sub.loc[rset]
                    rec.update({f"{rset}_class": x["class"], f"{rset}_ref": sets[rset][int(x.ref_idx)].key,
                                f"{rset}_inliers": int(x.inliers), f"{rset}_ncc": float(x.ncc),
                                f"{rset}_overlap": float(x.overlap), f"{rset}_model": x.model})
            rows.append(rec)
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", required=True)
    a = ap.parse_args()
    cfg = load_config(a.config)
    p, ac = cfg["paths"], cfg["attribution"]
    work = Path(p["work"]) / "attrib"
    work.mkdir(parents=True, exist_ok=True)
    rdir = Path(p["results"])
    rdir.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    t0 = time.time()

    sets = {
        "figshare": Q.load_figshare(Path(p["figshare_mat"]), Path(p["figshare_meta"])),
        "nickparvar": Q.load_nickparvar(Path(p["nickparvar_dir"])),
        "brisc": Q.load_brisc(Path(p["brisc_zip"]), p["brisc_prefix"]),
        "bdneuro": Q.load_bdneuro_truly_clean(Path(p["bdneuro_zip"]), Path(p["bdneuro_meta"]),
                                              Path(p["exp016_work"]) / "db.csv", Path(p["exp016_thresholds"])),
    }
    n = {k: len(v) for k, v in sets.items()}
    print("query sets:", n, flush=True)
    if n["bdneuro"] != 374:
        raise SystemExit(f"expected 374 truly clean BDNeuro images, got {n['bdneuro']}")

    # SSCD embeddings, whitened with the EXP-016 PMC-OA whitening sample (as in the G1 audit)
    emb = dict(np.load(Path(p["exp016_work"]) / "emb_sscd.npz"))
    wh = E.Whitener.fit(emb["whiten"].astype(np.float32), 0.01)
    model, info = E.load_model("sscd", Path(p["weights"]), device)
    spec = E.SPECS["sscd"]
    e8 = {s: embed_set(model, spec, sets[s], True, device, work / f"sscd8_{s}.npy", wh)
          for s in ("figshare", "nickparvar", "brisc")}
    e1 = {s: embed_set(model, spec, sets[s], False, device, work / f"sscd1_{s}.npy", wh)
          for s in ("nickparvar", "brisc", "bdneuro")}
    del model
    torch.cuda.empty_cache()
    print(f"embedded in {time.time() - t0:.0f} s", flush=True)

    ref_paths = {}
    for s in ("figshare", "nickparvar", "brisc"):
        f = work / f"ref256_{s}.npy"
        if not f.is_file():
            np.save(f, np.stack([to256(q) for q in sets[s]]))
        ref_paths[s] = str(f)

    tasks = []
    for s, refs in REFS.items():
        for rset in refs:
            Sm = S.pooled_scores(e1[s], np.arange(n[s]), n[s], e8[rset], device)
            top = np.argsort(-Sm, 1)[:, :ac["top_k"]]
            tasks += [(q.key, q.data, rset, [int(j) for j in top[i]]) for i, q in enumerate(sets[s])]
    print(f"{len(tasks)} verification tasks", flush=True)
    t1 = time.time()
    out = []
    with Pool(ac["workers"], initializer=_init, initargs=(ref_paths, ac)) as pool:
        for k, r in enumerate(pool.imap_unordered(_task, tasks, chunksize=8)):
            out.append(r)
            if (k + 1) % 2000 == 0:
                print(f"  {k + 1}/{len(tasks)} in {time.time() - t1:.0f} s", flush=True)
    att = pd.DataFrame(out)
    print(f"verified in {time.time() - t1:.0f} s ({int(att.n_verified.sum())} pair fits)", flush=True)

    res = resolve(att, sets)
    res.to_csv(rdir / "attribution.csv", index=False)
    status = dict(zip(res.key, res.status))
    kept = list(sets["figshare"]) + [q for s in ORDER[1:] for q in sets[s] if status[q.key] == "kept"]
    db = pd.DataFrame({"db_id": range(len(kept)), "key": [q.key for q in kept], "set": [q.set for q in kept],
                       "class_name": [q.class_name for q in kept]})
    db.to_csv(rdir / "query_db.csv", index=False)

    summ: dict[str, Any] = {"n_images": n, "status": {}, "class_vs_ref": {}}
    for s in ORDER[1:]:
        r = res[res.set == s]
        summ["status"][s] = r.status.value_counts().to_dict()
        for rset in REFS[s]:
            summ["class_vs_ref"][f"{s}_vs_{rset}"] = r[f"{rset}_class"].value_counts().to_dict()
    fig_hit = {s: int(res[(res.set == s) & res.canonical.str.startswith("figshare:")].canonical.nunique())
               for s in ("nickparvar", "brisc")}
    summ["distinct_figshare_slices_covered"] = {s: {"k": v, "share": v / n["figshare"]} for s, v in fig_hit.items()}
    summ["db_size"] = db.set.value_counts().to_dict() | {"total": len(db)}
    summ["review_in_A3"] = int(res.status.str.startswith("excluded").sum())
    summ["sscd"] = info
    summ["runtime_s"] = time.time() - t0
    summ["environment"] = environment_info()
    (rdir / "attribution_summary.json").write_text(json.dumps(summ, indent=2, default=str), encoding="utf-8")
    print(json.dumps({k: v for k, v in summ.items() if k != "environment"}, indent=1, default=str), flush=True)


if __name__ == "__main__":
    main()
