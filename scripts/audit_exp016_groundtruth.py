"""EXP-016 amendment 2: ground-truth audits G1 (clean BDNeuro vs Figshare) and G2 (Figshare patient IDs).

Writes the automatic results and an HTML review page for Kareem (no scores shown on the page).

Usage:
    .venv/Scripts/python scripts/audit_exp016_groundtruth.py --config configs/exp016_detector.yaml
"""

from __future__ import annotations

import argparse
import html
import json
import zipfile
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch

from mediscan.data.figshare import read_case
from mediscan.dedup import embed as E
from mediscan.dedup import search as S
from mediscan.dedup import transforms as T
from mediscan.dedup import verify as V
from mediscan.utils.repro import load_config

STRONG = (50, 0.97)
NONE = (8, 0.80)
G2_REVIEW = (12, 0.85)
MIN_OVERLAP = 0.40
SEED = 16


def best_local(q: np.ndarray, qf: V.SiftFeatures, ent: V.DbEntry) -> tuple[V.LocalResult, str]:
    """Better of the similarity and the affine fit (by inliers, then NCC), with the model name."""
    rs = V.local_verify(q, qf, ent)
    ra = V.local_verify(q, qf, ent, affine=True)
    key = lambda r: (r.overlap >= MIN_OVERLAP, r.inliers, r.ncc)  # noqa: E731
    return (rs, "similarity") if key(rs) >= key(ra) else (ra, "affine")


def klass(inl: int, ncc: float, ov: float) -> str:
    if ov >= MIN_OVERLAP and inl >= STRONG[0] and ncc >= STRONG[1]:
        return "strong"
    if ov < MIN_OVERLAP or inl < NONE[0] or ncc < NONE[1]:
        return "none"
    return "borderline"


def aligned_panel(q: np.ndarray, ref: np.ndarray, r: V.LocalResult, side: int = 220) -> np.ndarray:
    """[query | reference | query warped onto the reference frame], each in a ``side`` box."""
    def box(g: np.ndarray) -> np.ndarray:
        h, w = g.shape
        s = side / max(h, w)
        x = cv2.resize(g, (max(1, round(w * s)), max(1, round(h * s))), interpolation=cv2.INTER_AREA)
        b = np.full((side, side), 255, np.uint8)
        b[:x.shape[0], :x.shape[1]] = x
        return b

    refo = np.ascontiguousarray(np.fliplr(ref)) if r.flipped else ref
    if r.M is not None:
        warped = cv2.warpAffine(q, r.M, (V.DB_SIZE, V.DB_SIZE))
    else:
        warped = np.zeros((V.DB_SIZE, V.DB_SIZE), np.uint8)
    gap = np.full((side, 6), 255, np.uint8)
    return np.hstack([box(q), gap, box(refo), gap, box(warped)])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", required=True)
    a = ap.parse_args()
    cfg = load_config(a.config)
    work = Path(cfg["paths"]["work"])
    out = work / "audit"
    (out / "img").mkdir(parents=True, exist_ok=True)
    rdir = Path(cfg["paths"]["results"])
    device = "cuda" if torch.cuda.is_available() else "cpu"

    fmeta = pd.read_csv(cfg["paths"]["figshare_meta"], dtype={"pid": str})
    mat = Path(cfg["paths"]["figshare_mat"])
    fig = [T.minmax_u8(read_case(mat / f"{f}.mat").image) for f in fmeta["file"]]
    from run_exp016 import bdneuro_clean  # same 733 rows as the experiment

    clean = bdneuro_clean(cfg)
    with zipfile.ZipFile(cfg["paths"]["bdneuro_zip"]) as z:
        bdn = [T.decode_gray(z.read(n)) for n in clean["file"]]

    # SSCD embeddings (whitening from the experiment's separate PMC-OA sample)
    emb = dict(np.load(work / "emb_sscd.npz"))
    wh = E.Whitener.fit(emb["whiten"].astype(np.float32), cfg["embed"]["whitening_floor_frac"])
    model, _ = E.load_model("sscd", Path(cfg["paths"]["weights"]), device)
    spec = E.SPECS["sscd"]
    fig8 = wh(E.embed(model, spec, 8 * len(fig), E.db_orientations(fig), device))
    fig1 = fig8.reshape(len(fig), 8, -1)[:, 0]
    bdn1 = wh(E.embed(model, spec, len(bdn), lambda i: bdn[i], device))
    del model

    ents: dict[int, V.DbEntry] = {}

    def ent(i: int) -> V.DbEntry:
        if i not in ents:
            ents[i] = V.make_db_entry(fig[i])
        return ents[i]

    # ------------------------------------------------------------------ G1
    Sg1 = S.pooled_scores(bdn1, np.arange(len(bdn)), len(bdn), fig8, device)
    top1 = np.argsort(-Sg1, 1)[:, :10]
    g1 = []
    for i in range(len(bdn)):
        q = V.prepare_corpus(bdn[i])
        qf = V.sift_features(q)
        best = None
        for j in top1[i]:
            r, model_name = best_local(q, qf, ent(int(j)))
            k = (klass(r.inliers, r.ncc, r.overlap) == "strong", r.overlap >= MIN_OVERLAP, r.inliers, r.ncc)
            if best is None or k > best[0]:
                best = (k, int(j), r, model_name)
        _, j, r, model_name = best
        g1.append({"bdn_row": int(clean.bdn_row[i]), "file": clean.file[i], "class_name": clean.class_name[i],
                   "fig_row": j, "fig_pid": fmeta.pid[j], "fig_class": fmeta.class_name[j],
                   "inliers": r.inliers, "ncc": round(r.ncc, 4), "overlap": round(r.overlap, 3), "model": model_name,
                   "class": klass(r.inliers, r.ncc, r.overlap), "_r": r, "_i": i})
    g1d = pd.DataFrame(g1)
    print("G1 classes:", g1d["class"].value_counts().to_dict(), flush=True)

    # ------------------------------------------------------------------ G2
    Sg2 = S.pooled_scores(fig1, np.arange(len(fig)), len(fig), fig8, device)
    pid = fmeta.pid.to_numpy()
    Sg2[pid[:, None] == pid[None, :]] = -2
    top2 = np.argsort(-Sg2, 1)[:, :10]
    pairs = []
    for i in range(len(fig)):
        q = V.prepare_corpus(cv2.resize(fig[i], (256, 256), interpolation=cv2.INTER_AREA))
        qf = V.sift_features(q)
        for j in top2[i]:
            r, model_name = best_local(q, qf, ent(int(j)))
            pairs.append({"row_a": i, "row_b": int(j), "pid_a": pid[i], "pid_b": pid[j], "inliers": r.inliers,
                          "ncc": round(r.ncc, 4), "overlap": round(r.overlap, 3), "model": model_name, "_r": r})
    pd2 = pd.DataFrame(pairs)
    pd2["pid_pair"] = [" | ".join(sorted(x)) for x in zip(pd2.pid_a, pd2.pid_b)]
    hit = (pd2.inliers >= G2_REVIEW[0]) & (pd2.ncc >= G2_REVIEW[1]) & (pd2.overlap >= MIN_OVERLAP)
    mr = fmeta.pid[fmeta.pid.str.startswith("MR")].unique()
    base = pd.Series(mr).str[:-1]
    mr_pairs = {" | ".join(sorted((x, y))) for b in base[base.duplicated(keep=False)].unique()
                for x in mr[base == b] for y in mr[base == b] if x < y}
    review_pp = sorted(set(pd2.pid_pair[hit]) | mr_pairs)
    print(f"G2: {int(hit.sum())} slice pairs pass review rule; {len(review_pp)} PID pairs to review "
          f"({len(mr_pairs)} from MR base groups)", flush=True)

    # ------------------------------------------------------------------ review set and page
    rng = np.random.default_rng(SEED)
    items = []
    for cls_, n in (("borderline", None), ("strong", 20), ("none", 20)):
        rows = g1d.index[g1d["class"] == cls_].to_numpy()
        if n is not None and len(rows) > n:
            rows = np.sort(rng.choice(rows, n, replace=False))
        for k in rows:
            items.append(("G1", k))
    for pp in review_pp:
        items.append(("G2", pp))
    order = rng.permutation(len(items))  # G1 items shuffled together so the class is not revealed by position
    g1_items = [items[o] for o in order if items[o][0] == "G1"]
    g2_items = [it for it in items if it[0] == "G2"]

    sheet = []
    for n, (_, k) in enumerate(g1_items):
        x = g1d.loc[k]
        q = V.prepare_corpus(bdn[x._i])
        img = aligned_panel(q, ent(x.fig_row).img, x._r)
        iid = f"G1_{n:03d}"
        cv2.imwrite(str(out / "img" / f"{iid}.png"), img)
        sheet.append({"item": iid, "audit": "G1", "bdn_file": x.file, "fig_row": x.fig_row, "fig_pid": x.fig_pid,
                      "auto_class": x["class"], "inliers": x.inliers, "ncc": x.ncc, "label": ""})
    for n, (_, pp) in enumerate(g2_items):
        a_, b_ = pp.split(" | ")
        sub = pd2[pd2.pid_pair == pp].sort_values(["inliers", "ncc"], ascending=False)
        rows_img = []
        for _, x in sub.head(3).iterrows():
            q = V.prepare_corpus(cv2.resize(fig[x.row_a], (256, 256), interpolation=cv2.INTER_AREA))
            rows_img.append(aligned_panel(q, ent(x.row_b).img, x._r))
        if not rows_img:  # MR-base pair without any candidate pair: show the most similar slices by SSCD
            ia = np.flatnonzero(pid == a_)
            ib = np.flatnonzero(pid == b_)
            s = fig1[ia] @ fig1[ib].T
            i, j = np.unravel_index(np.argmax(s), s.shape)
            q = V.prepare_corpus(cv2.resize(fig[ia[i]], (256, 256)))
            r, _ = best_local(q, V.sift_features(q), ent(int(ib[j])))
            rows_img.append(aligned_panel(q, ent(int(ib[j])).img, r))
        iid = f"G2_{n:03d}"
        cv2.imwrite(str(out / "img" / f"{iid}.png"), np.vstack(rows_img))
        best = sub.iloc[0] if len(sub) else None
        sheet.append({"item": iid, "audit": "G2", "pid_pair": pp, "mr_base_group": pp in mr_pairs,
                      "n_pairs_pass": int((hit & (pd2.pid_pair == pp)).sum()),
                      "inliers": int(best.inliers) if best is not None else 0,
                      "ncc": float(best.ncc) if best is not None else float("nan"), "label": ""})
    sh = pd.DataFrame(sheet)
    sh.to_csv(rdir / "audit_review_sheet.csv", index=False)
    g1d.drop(columns=["_r", "_i"]).to_csv(rdir / "audit_g1_bdneuro.csv", index=False)
    pd2[hit].drop(columns=["_r"]).to_csv(rdir / "audit_g2_pairs.csv", index=False)
    write_page(out, sh)
    summary = {"G1": g1d["class"].value_counts().to_dict(), "G2_slice_pairs_pass": int(hit.sum()),
               "G2_pid_pairs_review": len(review_pp), "G2_mr_pairs": len(mr_pairs), "review_items": len(sh)}
    (rdir / "audit_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary), flush=True)


def write_page(out: Path, sh: pd.DataFrame) -> None:
    """Self-contained review page: images + radio buttons + a button that downloads the labels as CSV."""
    opts = {"G1": ["same image (copy)", "different image", "unsure"],
            "G2": ["same subject", "different subjects", "unsure"]}
    parts = ["<!DOCTYPE html><html><head><meta charset='utf-8'><title>EXP-016 ground-truth review</title>",
             "<style>body{font-family:sans-serif;max-width:900px;margin:auto}div.it{border-bottom:1px solid #ccc;"
             "padding:12px 0}img{max-width:100%}label{margin-right:16px}</style></head><body>",
             "<h1>EXP-016 ground-truth review</h1>",
             "<p><b>Each picture:</b> left = image A, middle = image B, right = A moved onto B's position "
             "(computed automatically). Scores are hidden on purpose.</p>",
             "<p><b>G1 (one row):</b> is A the <i>same scan image</i> as B (only rotated, flipped, stretched, "
             "cropped, brighter/darker, or re-saved)? Look at: the tumour shape and position, the skull outline, "
             "the ventricles, small blood vessels and folds. Same image = every detail matches. A neighbouring "
             "slice of the same patient is NOT the same image.</p>",
             "<p><b>G2 (up to three rows):</b> two Figshare patient IDs. Are these the <i>same person</i>? "
             "Look at the head shape, the tumour, and the anatomy. Same person = same anatomy and tumour "
             "(identical or neighbouring slices). Different people = the anatomy differs even if the view is "
             "similar.</p><p>When finished, press the button at the bottom and send the CSV file to Claude.</p>"]
    for x in sh.itertuples():
        parts.append(f"<div class='it'><h3>{x.item}</h3><img src='img/{x.item}.png'><br>")
        for o in opts[x.audit]:
            parts.append(f"<label><input type='radio' name='{x.item}' value='{html.escape(o)}'> {o}</label>")
        parts.append("</div>")
    parts.append("<button onclick='dl()'>Download labels (CSV)</button><script>function dl(){let r=[\"item,label\"];"
                 "document.querySelectorAll('div.it').forEach(d=>{let n=d.querySelector('h3').textContent;"
                 "let c=d.querySelector('input:checked');r.push(n+','+(c?c.value:''))});"
                 "let a=document.createElement('a');a.href=URL.createObjectURL(new Blob([r.join('\\n')],"
                 "{type:'text/csv'}));a.download='exp016_review_labels.csv';a.click()}</script></body></html>")
    (out / "review.html").write_text("".join(parts), encoding="utf-8")


if __name__ == "__main__":
    main()
