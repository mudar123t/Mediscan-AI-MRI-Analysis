"""EXP-017 session A3: stage-2 verification, blinded review sheet, tracing and counting.

Pre-specification: ``project-log/experiments/EXP-017-pmcoa-scan.md`` (approved) + amendments 4 and 5.
The stage-2 rule is frozen (``thresholds_repair.json``); nothing is tuned here.

Steps (each resumable; finished parts are skipped):
    dbprep  DB images rendered as in the scan -> 256-px images + 64^2 dihedral thumbnails (memmaps)
    verify  all recorded pairs of ``candidates.csv.gz`` (main = ``stage2``; the rest = tau_rec sensitivity)
    sheet   the blinded review page (verified + sampled failed + decoys + attribution items)
    trace   Europe PMC metadata and caption keywords for articles with a verified image
    count   automatic (provisional) or reviewed counts, prevalence, MDE

Usage:
    .venv/Scripts/python scripts/run_exp017_verify.py --config configs/exp017_scan.yaml --step verify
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

from mediscan.dedup import querysets as Q
from mediscan.dedup import stage2 as S2
from mediscan.dedup import transforms as T
from mediscan.dedup import verify as V
from mediscan.utils.repro import environment_info, load_config

N_PARTS = 24


def paths(cfg: dict) -> dict[str, Path]:
    p = cfg["paths"]
    work = Path(p["work"])
    return {"work": work, "s2": work / "stage2", "res": Path(p["results"]),
            "thr": Path(p["exp016_thresholds"])}


def frozen(cfg: dict) -> dict:
    return json.loads(paths(cfg)["thr"].read_text())


def load_query_sets(cfg: dict) -> dict[str, Q.QueryImage]:
    p = cfg["paths"]
    sets = (Q.load_figshare(Path(p["figshare_mat"]), Path(p["figshare_meta"]))
            + Q.load_nickparvar(Path(p["nickparvar_dir"]))
            + Q.load_brisc(Path(p["brisc_zip"]), p["brisc_prefix"])
            + Q.load_bdneuro_truly_clean(Path(p["bdneuro_zip"]), Path(p["bdneuro_meta"]),
                                         Path(p["exp016_work"]) / "db.csv", Path(p["exp016_thresholds"])))
    return {q.key: q for q in sets}


def load_corpus(work: Path) -> tuple[dict[int, int], np.ndarray, np.ndarray]:
    """zip_row -> index, plus the concatenated JPEG bytes and offsets of the stored candidate images."""
    meta = pd.read_csv(work / "candidate_images.csv")
    z = np.load(work / "candidate_images.npz")
    return {int(r): i for i, r in enumerate(meta.zip_row)}, z["data"], z["offs"]


def corpus_bytes(data: np.ndarray, offs: np.ndarray, i: int) -> bytes:
    return data[offs[i]:offs[i + 1]].tobytes()


# ============================================================================ dbprep
def step_dbprep(cfg: dict) -> None:
    P = paths(cfg)
    P["s2"].mkdir(parents=True, exist_ok=True)
    f256, fth = P["s2"] / "db_img256.npy", P["s2"] / "db_thumbs8.npy"
    if f256.is_file() and fth.is_file():
        return
    db = pd.read_csv(P["res"] / "query_db.csv")
    qs = load_query_sets(cfg)
    img = np.lib.format.open_memmap(f256, "w+", np.uint8, (len(db), V.DB_SIZE, V.DB_SIZE))
    th = np.lib.format.open_memmap(fth, "w+", np.float32, (len(db), 8, 4096))
    for j, k in enumerate(db.key):
        e = V.make_db_entry(qs[k].gray())  # exactly the EXP-016 DB entry (thumbnails from the native image)
        img[j], th[j] = e.img, e.thumbs8
    img.flush()
    th.flush()
    print(f"dbprep: {len(db)} DB images", flush=True)


# ============================================================================ verify (worker side)
_W: dict[str, Any] = {}


def _init(f256: str, fth: str, thr: dict) -> None:
    cv2.setNumThreads(1)
    _W.update(img=np.load(f256, mmap_mode="r"), th=np.load(fth, mmap_mode="r"), thr=thr, ents={})


def _ent(j: int) -> V.DbEntry:
    if j not in _W["ents"]:
        if len(_W["ents"]) > 1500:
            _W["ents"].clear()
        im = np.ascontiguousarray(_W["img"][j])
        _W["ents"][j] = V.DbEntry(im, np.asarray(_W["th"][j]),
                                  (V.sift_features(im), V.sift_features(np.ascontiguousarray(np.fliplr(im)))))
    return _W["ents"][j]


def _task(t: tuple[int, bytes, list[int]]) -> list[dict[str, Any]]:
    zip_row, data, js = t
    thr = _W["thr"]
    g = T.decode_gray(data)
    prep = V.prepare_corpus(g)
    feats = V.sift_features(prep)
    th = V.thumb64(g)
    out = []
    for j in js:
        r = S2.pair_record(prep, feats, th, _ent(j), thr["lowe_ratio"], thr["ransac_reproj_px"])
        out.append({"zip_row": zip_row, "db_id": j, **r})
    return out


def step_verify(cfg: dict, workers: int) -> None:
    P = paths(cfg)
    out_f = P["s2"] / "verify.csv.gz"
    if out_f.is_file():
        return
    thr = frozen(cfg)
    cand = pd.read_csv(P["work"] / "candidates.csv.gz")
    pairs = cand.groupby(["zip_row", "db_id"], as_index=False).agg(stage2=("stage2", "max"))
    print(f"{len(pairs)} distinct pairs ({int(pairs.stage2.sum())} stage 2), "
          f"{pairs.zip_row.nunique()} corpus images", flush=True)
    idx, data, offs = load_corpus(P["work"])
    missing = set(pairs.zip_row) - set(idx)
    if missing:
        raise SystemExit(f"{len(missing)} candidate images are not in candidate_images.npz")
    rows = sorted(pairs.zip_row.unique())
    by_row = pairs.groupby("zip_row").db_id.apply(list).to_dict()
    parts_dir = P["s2"] / "parts"
    parts_dir.mkdir(exist_ok=True)
    t0 = time.time()
    with Pool(workers, initializer=_init,
              initargs=(str(P["s2"] / "db_img256.npy"), str(P["s2"] / "db_thumbs8.npy"), thr)) as pool:
        for part in range(N_PARTS):
            pf = parts_dir / f"part{part:02d}.csv.gz"
            if pf.is_file():
                continue
            mine = rows[part::N_PARTS]
            tasks = [(int(r), corpus_bytes(data, offs, idx[r]), [int(j) for j in by_row[r]]) for r in mine]
            recs = [x for res in pool.imap_unordered(_task, tasks, chunksize=4) for x in res]
            pd.DataFrame(recs).to_csv(pf, index=False)
            print(f"  part {part + 1}/{N_PARTS}: {len(recs)} pairs, {time.time() - t0:.0f} s", flush=True)
    ver = pd.concat([pd.read_csv(f) for f in sorted(parts_dir.glob("part*.csv.gz"))], ignore_index=True)
    ver = ver.merge(pairs, on=["zip_row", "db_id"], how="left")
    if len(ver) != len(pairs):
        raise SystemExit(f"verified {len(ver)} pairs, expected {len(pairs)}")
    dec = [S2.decide_pair(r, thr) for r in ver.to_dict("records")]
    ver["rule_a"] = ver["corr"] >= thr["corr64_min"]
    ver["rule_b"] = [S2.rule_b(i, n, o, thr) for i, n, o in zip(ver.inliers, ver.ncc, ver.overlap)]
    ver["verified"] = [d[0] for d in dec]
    ver["score"] = [d[1] for d in dec]
    ver.to_csv(out_f, index=False)
    print(f"verify: {len(ver)} pairs in {time.time() - t0:.0f} s; verified pairs "
          f"{int(ver.verified.sum())} (main {int((ver.verified & ver.stage2).sum())})", flush=True)


# ============================================================================ best pair per corpus image
def best_pairs(cfg: dict, main_only: bool = True) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(verified corpus images with their best pair, failed candidate images with their top-cosine pair)."""
    P = paths(cfg)
    ver = pd.read_csv(P["s2"] / "verify.csv.gz")
    cand = pd.read_csv(P["work"] / "candidates.csv.gz")
    cos = cand.groupby(["zip_row", "db_id"], as_index=False).agg(
        cos=("cos", "max"), region_gutter=("region", lambda s: bool((s != "whole").any())),
        orientation=("orientation", "first"), name=("name", "first"))
    ver = ver.merge(cos, on=["zip_row", "db_id"], how="left")
    if main_only:
        ver = ver[ver.stage2]
    okv = ver[ver.verified].sort_values(["zip_row", "score"], ascending=[True, False])
    vimg = okv.drop_duplicates("zip_row").copy()
    vimg["n_verified_db"] = okv.groupby("zip_row").db_id.nunique().reindex(vimg.zip_row).to_numpy()
    rest = ver[~ver.zip_row.isin(vimg.zip_row)].sort_values(["zip_row", "cos"], ascending=[True, False])
    return vimg.reset_index(drop=True), rest.drop_duplicates("zip_row").reset_index(drop=True)


# ============================================================================ sheet
OPTIONS = ("same image (possibly edited)", "same patient, different slice", "different", "unsure")


def fit(gray: np.ndarray, side: int = 300) -> np.ndarray:
    h, w = gray.shape
    s = side / max(h, w)
    g = cv2.resize(gray, (max(1, round(w * s)), max(1, round(h * s))), interpolation=cv2.INTER_AREA)
    out = np.full((side, side), 255, np.uint8)
    y, x = (side - g.shape[0]) // 2, (side - g.shape[1]) // 2
    out[y:y + g.shape[0], x:x + g.shape[1]] = g
    return out


def aligned(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """A moved onto B's frame (256 px): affine SIFT fit if it finds >= 8 inliers, else the best orientation."""
    e = V.make_db_entry(b)
    prep = V.prepare_corpus(a)
    r = V.local_verify(prep, V.sift_features(prep), e, affine=True)
    if r.M is not None and r.inliers >= 8:
        w = cv2.warpAffine(prep, r.M, (V.DB_SIZE, V.DB_SIZE), flags=cv2.INTER_LINEAR, borderValue=255)
        return np.ascontiguousarray(np.fliplr(w)) if r.flipped else w
    k = int(np.argmax(e.thumbs8 @ V.thumb64(a)))
    return cv2.resize(T.dihedral(a, T.dihedral_inverse(k)), (V.DB_SIZE, V.DB_SIZE), interpolation=cv2.INTER_AREA)


def panel(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    gap = np.full((300, 12), 255, np.uint8)
    return np.hstack([fit(a), gap, fit(b), gap, fit(aligned(a, b))])


def decoys(cfg: dict, n: int, rng: np.random.Generator) -> list[tuple[str, str]]:
    """Pairs of Figshare slices of different subjects, same class; B = nearest DINOv2 neighbour of A."""
    P = paths(cfg)
    meta = pd.read_csv(cfg["paths"]["figshare_meta"], dtype={"pid": str})
    rr = json.loads((Path(cfg["paths"]["exp016_thresholds"]).parent / "results_repair.json").read_text())
    gt = rr["ground_truth"]
    import re
    # conservative: PIDs with the same MR base (e.g. MR049453 / MR049453B) count as one subject
    group = {p: re.sub(r"^(MR\d+)[A-Z]?$", r"\1", p) for p in meta.pid}
    for pp in gt["same_subject_pairs"]:
        a, b = pp.split(" | ")
        ga, gb = group.get(a, a), group.get(b, b)
        for k, v in group.items():
            if v == gb:
                group[k] = ga
    unsure = {x for pp in gt["unsure_subject_pairs"] for x in pp.split(" | ")}
    e8 = np.load(P["work"] / "db8_dinov2_s14.npy")[: 8 * len(meta)].astype(np.float32)
    e8 /= np.linalg.norm(e8, axis=1, keepdims=True)
    e8 = e8.reshape(len(meta), 8, -1)
    grp = np.array([group[p] for p in meta.pid])
    ok = ~meta.pid.isin(unsure).to_numpy()
    out = []
    for i in rng.choice(np.flatnonzero(ok), n, replace=False):
        sim = (e8[:, :, :] @ e8[i, 0]).max(1)
        sim[(grp == grp[i]) | (meta.class_name.to_numpy() != meta.class_name[i]) | ~ok] = -9
        out.append((f"figshare:{i}", f"figshare:{int(np.argmax(sim))}"))
    return out


def jpeg95(gray: np.ndarray) -> np.ndarray:
    ok, buf = cv2.imencode(".jpg", gray, [cv2.IMWRITE_JPEG_QUALITY, 95])
    return cv2.imdecode(buf, cv2.IMREAD_GRAYSCALE)


def step_sheet(cfg: dict) -> None:
    P = paths(cfg)
    rev = P["work"] / "review"
    if (rev / "review.html").is_file():
        print("sheet exists; delete outputs/exp017/review to rebuild", flush=True)
        return
    (rev / "img").mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(cfg["seed"])
    thr = frozen(cfg)
    db = pd.read_csv(P["res"] / "query_db.csv")
    vimg, failed = best_pairs(cfg)
    items: list[dict[str, Any]] = []
    # (1) verified corpus images
    if len(vimg) > 1000:
        rnd = set(rng.choice(len(vimg), 300, replace=False).tolist())
        near = {i for i, r in enumerate(vimg.to_dict("records")) if S2.near_threshold(r, thr)}
        pick = sorted(rnd | near)
        part = {i: ("verified_random" if i in rnd else "verified_near") for i in pick}
    else:
        pick, part = list(range(len(vimg))), {i: "verified_all" for i in range(len(vimg))}
    for i in pick:
        r = vimg.iloc[i]
        items.append({"part": part[i], "a": f"pmc:{int(r.zip_row)}", "b": db.key[int(r.db_id)]})
    # (2) failed candidates
    nf = min(300, int(round(0.10 * len(failed))))
    for i in sorted(rng.choice(len(failed), nf, replace=False).tolist()):
        r = failed.iloc[i]
        items.append({"part": "failed_sample", "a": f"pmc:{int(r.zip_row)}", "b": db.key[int(r.db_id)]})
    # (3) decoys
    nd = max(20, int(round(0.10 * len(items))))
    items += [{"part": "decoy", "a": a, "b": b} for a, b in decoys(cfg, nd, rng)]
    # (4) excluded query images and (5) strong attribution pairs
    att = pd.read_csv(P["res"] / "attribution.csv")
    for r in att[att.status.str.startswith("excluded")].to_dict("records"):
        items.append({"part": "attr_excluded", "a": r["key"], "b": best_ref(r)})
    for s in ("nickparvar", "brisc", "bdneuro"):
        cp = att[(att.set == s) & (att.status == "copy")]
        for r in cp.iloc[sorted(rng.choice(len(cp), 20, replace=False).tolist())].to_dict("records"):
            items.append({"part": "attr_strong", "a": r["key"], "b": strong_ref(r)})
    sheet = pd.DataFrame(items).iloc[rng.permutation(len(items))].reset_index(drop=True)
    sheet.insert(0, "item", [f"R{i + 1:04d}" for i in range(len(sheet))])
    # render
    qs = load_query_sets(cfg)
    idx, data, offs = load_corpus(P["work"])

    def gray(key: str, as_corpus: bool) -> np.ndarray:
        if key.startswith("pmc:"):
            return T.decode_gray(corpus_bytes(data, offs, idx[int(key[4:])]))
        g = qs[key].gray()
        return jpeg95(g) if as_corpus and key.startswith("figshare:") else g

    for x in sheet.itertuples():
        cv2.imwrite(str(rev / "img" / f"{x.item}.png"), panel(gray(x.a, True), gray(x.b, False)))
    sheet.to_csv(rev / "review_key.csv", index=False)
    write_page(rev, list(sheet.item))
    print(f"sheet: {len(sheet)} items {sheet.part.value_counts().to_dict()}", flush=True)


def best_ref(r: dict[str, Any]) -> str:
    """Reference shown for an excluded query image: its borderline (or chain-strong) reference with most inliers."""
    best, key = (-1, ""), ""
    for s in ("figshare", "nickparvar", "brisc"):
        c = r.get(f"{s}_class")
        if isinstance(c, str) and c in ("borderline", "strong") and r[f"{s}_inliers"] > best[0]:
            best, key = (r[f"{s}_inliers"], s), r[f"{s}_ref"]
    if not key:
        raise ValueError(f"no reference for {r['key']}")
    return key


def strong_ref(r: dict[str, Any]) -> str:
    return r[f"{r['via']}_ref"]


def write_page(out: Path, items: list[str], tag: str = "exp017") -> None:
    """Self-contained page: autosaves to localStorage, downloads labels as CSV (rater name in the file)."""
    import html
    parts = ["<!DOCTYPE html><html><head><meta charset='utf-8'><title>EXP-017 review</title><style>"
             "body{font-family:sans-serif;max-width:980px;margin:auto}div.it{border-bottom:1px solid #ccc;"
             "padding:10px 0}img{max-width:100%}label{margin-right:14px}#bar{position:sticky;top:0;"
             "background:#fff;padding:8px 0;border-bottom:2px solid #888}</style></head><body>",
             "<h1>EXP-017 copy review</h1>",
             "<p>Each picture: <b>left = image A</b>, <b>middle = image B</b>, <b>right = A moved onto B</b> "
             "(computed automatically, may be wrong). Scores and the origin of each pair are hidden on purpose. "
             "Label each pair on your own, without discussing it with the other rater.</p>",
             "<ul><li><b>same image (possibly edited)</b>: A is the same scan image as B, maybe rotated, flipped, "
             "cropped, resized, brighter/darker, re-saved, with arrows or text, or part of a larger figure. "
             "Every anatomical detail matches (tumour shape, skull outline, ventricles, vessels, folds).</li>"
             "<li><b>same patient, different slice</b>: same person and tumour, but a neighbouring slice or "
             "another sequence (the details differ slightly).</li>"
             "<li><b>different</b>: different images of different people, or not the same anatomy.</li>"
             "<li><b>unsure</b>: you cannot decide.</li></ul>",
             "<p>Your answers are saved in this browser as you go. When finished, type your name and press "
             "<i>Download labels</i>; send the CSV to Claude.</p>",
             "<div id='bar'>Rater: <input id='rater' size='12'> <button onclick='dl()'>Download labels (CSV)"
             "</button> <span id='prog'></span></div>"]
    for it in items:
        parts.append(f"<div class='it'><h3>{it}</h3><img loading='lazy' src='img/{it}.png'><br>")
        for o in OPTIONS:
            parts.append(f"<label><input type='radio' name='{it}' value='{html.escape(o)}'> {o}</label>")
        parts.append("</div>")
    parts.append(
        "<script>const K='" + tag + "_review_labels';let S=JSON.parse(localStorage.getItem(K)||'{}');"
        "const N=document.querySelectorAll('div.it').length;"
        "function prog(){document.getElementById('prog').textContent=Object.keys(S).length+' / '+N+' labelled'}"
        "document.querySelectorAll('input[type=radio]').forEach(e=>{if(S[e.name]===e.value)e.checked=true;"
        "e.addEventListener('change',()=>{S[e.name]=e.value;localStorage.setItem(K,JSON.stringify(S));prog()})});"
        "const R=document.getElementById('rater');R.value=localStorage.getItem(K+'_rater')||'';"
        "R.addEventListener('input',()=>localStorage.setItem(K+'_rater',R.value));prog();"
        "function dl(){let r=['item,label'];document.querySelectorAll('div.it').forEach(d=>{let n=d.querySelector"
        "('h3').textContent;r.push(n+',\"'+(S[n]||'')+'\"')});let a=document.createElement('a');"
        "a.href=URL.createObjectURL(new Blob([r.join('\\n')],{type:'text/csv'}));"
        "a.download='" + tag + "_labels_'+(R.value||'rater').replace(/\\W+/g,'_')+'.csv';a.click()}</script>"
        "</body></html>")
    (out / "review.html").write_text("".join(parts), encoding="utf-8")


def step_relabel(cfg: dict) -> None:
    """Single-rater fallback (amendment 2): a blinded, re-shuffled 20 % (>= 50) sample with new item IDs."""
    import shutil
    P = paths(cfg)
    rev, out = P["work"] / "review", P["work"] / "relabel"
    if (out / "review.html").is_file():
        print("relabel sheet exists", flush=True)
        return
    (out / "img").mkdir(parents=True, exist_ok=True)
    key = pd.read_csv(rev / "review_key.csv")
    rng = np.random.default_rng(cfg["seed"] + 1)
    n = max(50, int(np.ceil(0.20 * len(key))))
    pick = key.iloc[rng.choice(len(key), n, replace=False)].reset_index(drop=True)
    pick.insert(0, "relabel_item", [f"Q{i + 1:04d}" for i in range(n)])
    for x in pick.itertuples():
        shutil.copyfile(rev / "img" / f"{x.item}.png", out / "img" / f"{x.relabel_item}.png")
    pick.to_csv(out / "relabel_key.csv", index=False)
    write_page(out, list(pick.relabel_item), tag="exp017_relabel")
    print(f"relabel sheet: {n} items", flush=True)


# ============================================================================ trace
KEYWORDS = {"figshare": r"figshare", "cheng": r"\bcheng\b", "kaggle": r"kaggle", "nickparvar": r"nickparvar",
            "brats": r"\bbrats\b", "br35h": r"br35h", "sartaj": r"sartaj", "brisc": r"\bbrisc\b"}


def pmcid(name: str) -> str:
    return name.split("/")[-1].split("_")[0]


def europepmc(ids: list[str], cache: Path) -> dict[str, dict[str, Any]]:
    """Year, journal and title for PMC IDs from the Europe PMC REST API (cached; metadata only)."""
    import urllib.parse
    import urllib.request
    got = json.loads(cache.read_text()) if cache.is_file() else {}
    todo = [i for i in ids if i not in got]
    for s in range(0, len(todo), 50):
        batch = todo[s:s + 50]
        q = " OR ".join(f"PMCID:{i}" for i in batch)
        url = ("https://www.ebi.ac.uk/europepmc/webservices/rest/search?" + urllib.parse.urlencode(
            {"query": q, "resultType": "lite", "format": "json", "pageSize": 1000}))
        req = urllib.request.Request(url, headers={"User-Agent": "research-script/1.0"})
        with urllib.request.urlopen(req, timeout=60) as f:
            res = json.load(f)["resultList"]["result"]
        for r in res:
            if r.get("pmcid") in batch:
                got[r["pmcid"]] = {"year": r.get("pubYear"), "journal": r.get("journalTitle"),
                                   "title": r.get("title"), "pmid": r.get("pmid"), "doi": r.get("doi")}
        for i in batch:
            got.setdefault(i, {"year": None, "journal": None, "title": None, "pmid": None, "doi": None})
        cache.write_text(json.dumps(got, indent=0), encoding="utf-8")
        time.sleep(0.3)
    return got


def captions(names: set[str], jsonl: Path) -> dict[str, str]:
    base = {n.split("/")[-1]: n for n in names}
    out = {}
    with open(jsonl, encoding="utf-8") as f:
        for line in f:
            d = json.loads(line)
            if d["image"] in base:
                out[base[d["image"]]] = d["caption"]
    return out


def step_trace(cfg: dict) -> None:
    P = paths(cfg)
    vimg, _ = best_pairs(cfg, main_only=False)
    ids = sorted({pmcid(n) for n in vimg.name})
    meta = europepmc(ids, P["s2"] / "europepmc.json")
    caps = captions(set(vimg.name), Path(cfg["paths"]["pmcoa_zip"]).parent / "pmc_oa.jsonl")
    (P["s2"] / "captions.json").write_text(json.dumps(caps, indent=0), encoding="utf-8")
    found = sum(1 for i in ids if meta[i]["year"])
    print(f"trace: {len(ids)} articles ({found} found in Europe PMC), {len(caps)}/{len(vimg)} captions", flush=True)


# ============================================================================ count
def db_components(cfg: dict, db: pd.DataFrame, mode: str) -> np.ndarray:
    """Canonical-image label per DB id after merging within-set duplicates.

    ``rule_a``: amendment 5 as written (64^2 dihedral corr >= 0.96; found to link neighbouring slices);
    ``strong``: rule-(a) edges kept only if the pair is also a G1 *strong* SIFT copy (amendment-4 audit rule);
    ``none``: no merge.
    """
    lab = np.arange(len(db))
    if mode == "none":
        return lab
    s2 = paths(cfg)["s2"]
    th = np.load(s2 / "db_thumbs8.npy", mmap_mode="r")
    img = np.load(s2 / "db_img256.npy", mmap_mode="r")
    cache = s2 / "dup_edges.csv"
    if cache.is_file():
        E = pd.read_csv(cache)
    else:
        recs = []
        for s in db.set.unique():
            ids = np.flatnonzero(db.set.to_numpy() == s)
            t8 = np.asarray(th[ids])
            for a, b in S2.dup_edges(t8[:, 0], t8, frozen(cfg)["corr64_min"]):
                recs.append({"set": s, "a": int(ids[a]), "b": int(ids[b])})
        E = pd.DataFrame(recs)
        ents: dict[int, V.DbEntry] = {}

        def ent(j: int) -> V.DbEntry:
            if j not in ents:
                im = np.ascontiguousarray(img[j])
                ents[j] = V.DbEntry(im, np.asarray(th[j]), (V.sift_features(im),
                                                            V.sift_features(np.ascontiguousarray(np.fliplr(im)))))
            return ents[j]

        strong = []
        for a, b in zip(E.a, E.b):
            ga = np.ascontiguousarray(img[a])
            fa = V.sift_features(ga)
            ok = False
            for affine in (False, True):
                r = V.local_verify(ga, fa, ent(int(b)), affine=affine)
                if r.inliers >= 50 and r.ncc >= 0.97 and r.overlap >= 0.40:
                    ok = True
                    break
            strong.append(ok)
        E["strong"] = strong
        E.to_csv(cache, index=False)
    if mode == "strong":
        E = E[E.strong]
    for s in db.set.unique():
        ids = np.flatnonzero(db.set.to_numpy() == s)
        pos = {int(j): i for i, j in enumerate(ids)}
        e = E[E.set == s]
        edges = np.array([[pos[a], pos[b]] for a, b in zip(e.a, e.b)]).reshape(-1, 2)
        lab[ids] = ids[S2.components(len(ids), edges)]
    return lab


def mde(meta: pd.DataFrame, exposed_pids: set[str], arm: str, n_boot: int, rng: np.random.Generator) -> dict:
    """Minimum detectable balanced-accuracy gap E vs U (80 % power, alpha 0.05), patient-cluster bootstrap."""
    rows, correct = [], []
    for f in range(5):
        z = np.load(Path("runs") / arm / f"fold{f}" / "logits_test_gt.npz")
        rows.append(z["rows"])
        correct.append(z["logits"].argmax(1) == z["labels"])
    rows, correct = np.concatenate(rows), np.concatenate(correct)
    df = pd.DataFrame({"pid": meta.pid.to_numpy()[rows], "y": meta.class_index.to_numpy()[rows], "c": correct})
    pat = df.groupby("pid").agg(y=("y", "first"), k=("c", "sum"), n=("c", "size")).reset_index()
    pat["E"] = pat.pid.isin(exposed_pids)

    def bal(p: pd.DataFrame) -> float:
        return float(np.mean([p.k[p.y == c].sum() / p.n[p.y == c].sum() for c in sorted(p.y.unique())]))

    groups = {g: {c: pat[(pat.E == g) & (pat.y == c)] for c in sorted(pat.y.unique())} for g in (True, False)}
    if any(len(v) == 0 for v in groups[True].values()):
        return {"arm": arm, "n_E": int(pat.E.sum()), "mde": None, "note": "a class has no exposed patient"}
    diffs = []
    for _ in range(n_boot):
        b = {g: pd.concat([d.iloc[rng.integers(0, len(d), len(d))] for d in groups[g].values()]) for g in groups}
        diffs.append(bal(b[True]) - bal(b[False]))
    se = float(np.std(diffs, ddof=1))
    return {"arm": arm, "n_E_patients": int(pat.E.sum()), "n_U_patients": int((~pat.E).sum()),
            "E_by_class": {int(c): len(v) for c, v in groups[True].items()},
            "obs_diff_cnn": bal(pat[pat.E]) - bal(pat[~pat.E]), "se": se, "mde": 2.8 * se}


SAME = "same image (possibly edited)"


def reviewed(cfg: dict, vimg: pd.DataFrame, failed: pd.DataFrame, db: pd.DataFrame,
             labels_csv: str) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Confirmed copies and review statistics from the adjudicated labels (EXP-017 pre-spec + amendment 5)."""
    from mediscan.dedup import metrics as M
    P = paths(cfg)
    key = pd.read_csv(P["work"] / "review" / "review_key.csv")
    lab = pd.read_csv(labels_csv)
    m = key.merge(lab, on="item", how="left")
    if m.label.isna().any() or (m.label == "").any():
        raise SystemExit(f"{int(m.label.isna().sum())} items unlabelled")
    m["same"] = m.label == SAME
    rv: dict[str, Any] = {"labels_by_part": pd.crosstab(m.part, m.label).to_dict("index")}
    ver = m[m.part.str.startswith("verified")]
    if (ver.part != "verified_all").any():
        raise SystemExit("sampled verified review (> 1,000) not implemented: not needed here")
    rv["ppv_verified"] = M.rate(int(ver.same.sum()), len(ver))
    fs = m[m.part == "failed_sample"]
    miss = M.rate(int(fs.same.sum()), len(fs))
    nf = len(failed)
    rv["stage2_miss"] = {**miss, "n_failed_candidate_images": nf,
                         "estimated_missed_copies": [round(miss["rate"] * nf), round(miss["wilson95"][0] * nf),
                                                     round(miss["wilson95"][1] * nf)],
                         "missed_items": fs[fs.same][["item", "a", "b"]].to_dict("records")}
    dc = m[m.part == "decoy"]
    rv["decoys_called_same_image"] = M.rate(int(dc.same.sum()), len(dc))
    rv["decoys_called_same_patient"] = int((dc.label == "same patient, different slice").sum())
    for part in ("attr_strong", "attr_excluded"):
        x = m[m.part == part].assign(set=lambda d: d.a.str.split(":").str[0])
        rv[part] = {s: M.rate(int(g.same.sum()), len(g)) for s, g in x.groupby("set")}
        rv[part + "_not_same"] = x[~x.same][["item", "a", "b", "label"]].to_dict("records")
    ok = {int(a[4:]) for a in ver[ver.same].a}
    conf = vimg[vimg.zip_row.isin(ok)]
    shown = {(int(a[4:]), b) for a, b in zip(ver.a, ver.b)}
    if any((int(r.zip_row), db.key[int(r.db_id)]) not in shown for r in conf.itertuples()):
        raise SystemExit("review key does not match the verified best pairs")
    return conf, rv


def step_count(cfg: dict, final_labels: str | None) -> None:
    from mediscan.dedup import metrics as M
    P = paths(cfg)
    rng = np.random.default_rng(cfg["seed"])
    db = pd.read_csv(P["res"] / "query_db.csv")
    fmeta = pd.read_csv(cfg["paths"]["figshare_meta"], dtype={"pid": str})
    vimg, failed = best_pairs(cfg)
    vall, _ = best_pairs(cfg, main_only=False)
    provisional = final_labels is None
    res: dict[str, Any] = {"provisional_automatic": provisional,
                           "n_candidate_images_main": int(len(vimg) + len(failed)),
                           "n_verified_images_main": int(len(vimg)),
                           "n_verified_images_incl_tau_rec": int(len(vall)),
                           "verified_pairs_per_image": vimg.n_verified_db.value_counts().sort_index().to_dict()}
    if provisional:
        conf = vimg
    else:
        conf, rv = reviewed(cfg, vimg, failed, db, final_labels)
        res["review"] = rv
    conf = conf.assign(set=db.set.to_numpy()[conf.db_id], cls=db.class_name.to_numpy()[conf.db_id],
                       pmcid=conf.name.map(pmcid))
    res["prevalence_by_merge"] = {}
    for mode in ("strong", "none", "rule_a"):
        comp = db_components(cfg, db, mode)
        canon = {s: int(len(set(comp[db.set == s]))) for s in db.set.unique()}
        c = conf.assign(comp=comp[conf.db_id])
        prev = {}
        for s, g in c.groupby("set"):
            prev[s] = {**M.rate(g.comp.nunique(), canon[s]), "pmc_images": int(len(g)),
                       "articles": int(g.pmcid.nunique()),
                       "by_class": g.drop_duplicates("comp").cls.value_counts().to_dict()}
        res["prevalence_by_merge"][mode] = {"db_canonical_images": canon, "prevalence": prev}
    prev = res["prevalence_by_merge"]["strong"]["prevalence"]  # proposed main (deviation, needs Kareem's OK)
    fs = conf[conf.set == "figshare"]
    pids = set(fmeta.pid.to_numpy()[fs.db_id])
    res["figshare_patients_exposed"] = M.rate(len(pids), fmeta.pid.nunique())
    if "figshare" in prev:
        rec = (0.961, 0.953)
        res["figshare_recall_corrected"] = {"point": prev["figshare"]["k"] / rec[0], "upper": prev["figshare"]["k"] / rec[1]}
    res["transforms"] = {
        "rule_a": int(conf.rule_a.sum()), "rule_b_only": int((~conf.rule_a & conf.rule_b).sum()),
        "flipped_sift": int(conf.flipped.sum()),
        "orientation_rule_a": conf[conf.rule_a].corr_k.map(lambda k: T.DIHEDRAL_NAMES[k]).value_counts().to_dict(),
        "crop_overlap_lt_0.9": int((conf.overlap < 0.9).sum()), "gutter_region_stage1": int(conf.region_gutter.sum()),
        "scale_quantiles": conf.scale.quantile([0.1, 0.5, 0.9]).round(3).to_dict()}
    em = P["s2"] / "europepmc.json"
    if em.is_file():
        meta = json.loads(em.read_text())
        yrs = pd.Series([meta.get(p, {}).get("year") for p in conf.pmcid.unique()]).dropna().astype(int)
        res["articles_by_year"] = yrs.value_counts().sort_index().to_dict()
        res["articles_total"] = int(conf.pmcid.nunique())
    cp = P["s2"] / "captions.json"
    if cp.is_file():
        import re
        caps = json.loads(cp.read_text())
        kw = {k: 0 for k in KEYWORDS}
        any_kw = 0
        for n in conf.name:
            c = caps.get(n, "").lower()
            hits = [k for k, rx in KEYWORDS.items() if re.search(rx, c)]
            any_kw += bool(hits)
            for h in hits:
                kw[h] += 1
        res["captions"] = {"with_caption": int(sum(n in caps for n in conf.name)), "keyword_images": kw,
                           "any_keyword": int(any_kw)}
    res["mde"] = [mde(fmeta, pids, a, 2000, rng) for a in ("exp003_r18_full", "exp003_r18_crop32")]
    res["sensitivity_tau_rec_extra_images"] = int(len(set(vall.zip_row) - set(vimg.zip_row)))
    res["environment"] = environment_info()
    out = P["res"] / ("counts_provisional.json" if provisional else "counts_reviewed.json")
    out.write_text(json.dumps(res, indent=2, default=str), encoding="utf-8")
    conf.drop(columns=["name"]).assign(pmc_name=conf.name).to_csv(
        P["res"] / ("matches_provisional.csv" if provisional else "matches_reviewed.csv"), index=False)
    print(json.dumps({k: v for k, v in res.items() if k != "environment"}, indent=1, default=str), flush=True)


# ============================================================================ main
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", required=True)
    ap.add_argument("--step", required=True, choices=["dbprep", "verify", "sheet", "relabel", "trace", "count"])
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--final", default=None, help="adjudicated review labels (count step); none = provisional")
    a = ap.parse_args()
    cfg = load_config(a.config)
    if a.step == "dbprep":
        step_dbprep(cfg)
    elif a.step == "verify":
        step_dbprep(cfg)
        step_verify(cfg, a.workers)
    elif a.step == "sheet":
        step_sheet(cfg)
    elif a.step == "relabel":
        step_relabel(cfg)
    elif a.step == "trace":
        step_trace(cfg)
    else:
        step_count(cfg, a.final)


if __name__ == "__main__":
    main()
