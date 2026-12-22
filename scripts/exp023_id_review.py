"""EXP-023: duplicate patient IDs, with a two-rater review kit, the suffix-group sensitivity and the image-pair figure.

Specified in ``project-log/experiments/EXP-023-duplicate-id-review.md`` (committed before running).

Usage (from the repository root):
    .venv/Scripts/python scripts/exp023_id_review.py partb    # Li & Oluwadare suffix groups, saved predictions
    .venv/Scripts/python scripts/exp023_id_review.py kit      # blinded review page for Mudar and Ibrahim
    .venv/Scripts/python scripts/exp023_id_review.py figure   # image pairs of the current subject groups
"""

from __future__ import annotations

import argparse
import html
import itertools
import json
import re
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from audit_exp016_groundtruth import aligned_panel, best_local  # noqa: E402
from eval_exp014 import with_average  # noqa: E402
from mediscan import policy_eval as pe  # noqa: E402
from mediscan.data.figshare import read_case  # noqa: E402
from mediscan.dedup import transforms as T  # noqa: E402
from mediscan.dedup import verify as V  # noqa: E402
from mediscan.metrics import cls as clsm  # noqa: E402
from mediscan.stats import paired_stat_bootstrap  # noqa: E402

RUNS = Path("runs")
META = Path("data/processed/figshare_256/metadata.csv")
MAT = Path("dataset/dataset/data")
E16 = Path("project-log/experiments/EXP-016-detector-validation")
RES = Path("project-log/experiments/EXP-023-duplicate-id-review")
WORK = Path("outputs/exp023")
SEED = 23
N_CONTROLS = 12
# EXP-022 subject groups (Kareem's EXP-016 G2 labels, single rater)
GROUPS = [{"111710", "97793"}, {"97607", "97737"}, {"MR026175C", "MR026175E"},
          {"MR029209E", "MR029209G", "MR029209I"}, {"MR040240B", "MR040240D"}, {"MR050687", "MR050687C"},
          {"MR053110B", "MR053110E"}]
WEAK = (20, 0.85)  # a figure pair is flagged weak if its best slice pair has < 20 inliers or NCC < 0.85


def load_meta() -> pd.DataFrame:
    return pd.read_csv(META, dtype={"pid": str})


def stem(pid: str) -> str:
    """Li & Oluwadare 2026: remove all trailing letters of MR-prefixed IDs."""
    return re.sub(r"[A-Za-z]+$", "", pid) if pid.startswith("MR") else pid


def pair_key(a: str, b: str) -> str:
    return " | ".join(sorted((a, b)))


# ============================================================================ part B
def per_slice_outputs(meta: pd.DataFrame) -> tuple[dict, dict]:
    """Segmentation Dice and classifier predictions per metadata row (as EXP-022 C2)."""
    seg = {}
    for arm, run in (("exp002c", "exp002c_unet_r34"), ("exp002a", "exp002a_unet_s1_old")):
        m = pd.concat([pd.read_csv(RUNS / run / f"fold{k}" / "metrics_test.csv") for k in range(5)]).set_index("row").sort_index()
        assert len(m) == len(meta)
        seg[arm] = m.dice.to_numpy()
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
    score = json.loads(Path("project-log/experiments/EXP-006-router/results.json").read_text(encoding="utf-8"))["score"]
    frames = {k: pe.load_fold_frames(k, RUNS, [score.split(":")[0]]) for k in range(5)}
    params = {k: pe.fit_params(frames[k]["val"], score) for k in range(5)}
    te = pd.concat([with_average(params[k], frames[k]["test"]) for k in range(5)]).set_index("row").sort_index()
    cls["average"] = (te.y.to_numpy(), te.pred_average.to_numpy())
    return seg, cls


def recall3(y: np.ndarray, p: np.ndarray) -> list[float]:
    c = clsm.confusion(y, p)
    return [float(c[i, i] / c[i].sum()) if c[i].sum() else float("nan") for i in range(3)]


def part_b(n_boot: int) -> None:
    meta = load_meta()
    st = meta.pid.map(stem).to_numpy()
    g = meta.assign(stem=st).groupby("stem").agg(n_ids=("pid", "nunique"), n=("pid", "size"), folds=("fold", "nunique"))
    multi = g[g.n_ids > 1]
    span = multi[multi.folds > 1]
    counts = {"stem_groups": int(len(g)), "merged_groups": int(len(multi)), "merged_ids": int(multi.n_ids.sum()),
              "merged_slices": int(multi.n.sum()), "spanning_groups": int(len(span)), "spanning_slices": int(span.n.sum())}
    assert counts == {"stem_groups": 209, "merged_groups": 18, "merged_ids": 42, "merged_slices": 811,
                      "spanning_groups": 16, "spanning_slices": 734}, counts
    b1_drop = np.isin(st, span.index.to_numpy())
    splits = {k: json.loads(Path(f"data/splits/figshare_fold{k}.json").read_text()) for k in range(5)}
    b2_drop = np.zeros(len(meta), bool)
    for sp in splits.values():
        seen = set(st[np.array(sp["train"] + sp["val"])])
        for r in sp["test"]:
            b2_drop[r] = st[r] in seen
    seg, cls = per_slice_outputs(meta)
    variants = {"B1_drop_734": ~b1_drop, "B2_leaky_only": ~b2_drop}

    def stat(idx: np.ndarray) -> dict:
        o = {}
        for vname, keep in variants.items():
            sub = idx[keep[idx]]
            for nm, sel in (("all", idx), ("kept", sub)):
                for arm, d in seg.items():
                    o[f"{vname}|{arm}|dice|{nm}"] = float(np.mean(d[sel]))
                for arm, (y, p) in cls.items():
                    o[f"{vname}|{arm}|bal_acc|{nm}"] = float(clsm.balanced_accuracy_c(clsm.confusion(y[sel], p[sel])))
        for x in [x for x in o if x.endswith("|all")]:
            o[f"{x[:-4]}|all-kept"] = o[x] - o[f"{x[:-4]}|kept"]
        return o

    out: dict = {"counts": counts, "note": "stem groups are hypothetical (dataset author: treat 233 IDs as individuals)"}
    for vname, keep in variants.items():
        drop = ~keep
        out[vname] = {"n_dropped": int(drop.sum()),
                      "dropped_by_class": meta.class_name[drop].value_counts().to_dict(),
                      "kept_by_class": meta.class_name[keep].value_counts().to_dict(),
                      "recall_mgp_all": {a: recall3(*cls[a]) for a in ("r18_full", "average")},
                      "recall_mgp_kept": {a: recall3(cls[a][0][keep], cls[a][1][keep]) for a in ("r18_full", "average")}}
    out["metrics"] = paired_stat_bootstrap(st, stat, n_boot=n_boot)  # cluster bootstrap over stem groups
    RES.mkdir(parents=True, exist_ok=True)
    (RES / "results_partB.json").write_text(json.dumps(out, indent=1, default=float), encoding="utf-8")
    print(json.dumps(counts))
    for v in variants:
        print(v, "dropped", out[v]["n_dropped"], out[v]["dropped_by_class"])
        for k, x in out["metrics"].items():
            if k.startswith(v + "|"):
                print(f"  {k[len(v) + 1:]:32s} {x['estimate']:.4f} [{x['ci_low']:.4f}, {x['ci_high']:.4f}]")


# ============================================================================ images
def load_images(meta: pd.DataFrame) -> list[np.ndarray]:
    return [T.minmax_u8(read_case(MAT / f"{f}.mat").image) for f in meta["file"]]


def thumbs(imgs: list[np.ndarray]) -> np.ndarray:
    """z-normalised 64 x 64 thumbnails, shape (n, 8, 4096): the 8 dihedral orientations."""
    out = np.zeros((len(imgs), 8, 64 * 64), np.float32)
    for i, im in enumerate(imgs):
        t = cv2.resize(im, (64, 64), interpolation=cv2.INTER_AREA).astype(np.float32)
        for o in range(8):
            x = np.rot90(t, o % 4)
            x = np.fliplr(x) if o >= 4 else x
            x = x.ravel() - x.mean()
            out[i, o] = x / (np.linalg.norm(x) + 1e-8)
    return out


def best_corr_pairs(th: np.ndarray, ia: np.ndarray, ib: np.ndarray, k: int = 3) -> list[tuple[int, int, float]]:
    """Top-k slice pairs (a in ia, b in ib) by maximum dihedral correlation."""
    c = np.einsum("ad,bod->abo", th[ia, 0], th[ib]).max(2)
    flat = np.argsort(-c, axis=None)[:k]
    return [(int(ia[i // len(ib)]), int(ib[i % len(ib)]), float(c.flat[i])) for i in flat]


class Renderer:
    def __init__(self, imgs: list[np.ndarray]):
        self.imgs = imgs
        self.ents: dict[int, V.DbEntry] = {}

    def panel(self, a: int, b: int) -> tuple[np.ndarray, int, float]:
        if b not in self.ents:
            self.ents[b] = V.make_db_entry(self.imgs[b])
        q = V.prepare_corpus(cv2.resize(self.imgs[a], (256, 256), interpolation=cv2.INTER_AREA))
        r, _ = best_local(q, V.sift_features(q), self.ents[b])
        return aligned_panel(q, self.ents[b].img, r), int(r.inliers), float(r.ncc)


# ============================================================================ review kit
def id_pair_max_corr(th: np.ndarray, codes: np.ndarray, n_id: int) -> np.ndarray:
    """(n_id, n_id) maximum dihedral 64^2 correlation over all slice pairs of two IDs."""
    n = len(th)
    flat = th.reshape(n * 8, -1)
    out = np.full((n_id, n_id), -2.0, np.float32)
    for b in range(0, n, 256):
        c = (th[b:b + 256, 0] @ flat.T).reshape(-1, n, 8).max(2)
        for r, i in enumerate(range(b, min(b + 256, n))):
            np.maximum.at(out[codes[i]], codes, c[r])
    return np.maximum(out, out.T)


def part_kit() -> None:
    """Amendment 1: candidate pairs + 12 known-different + 12 known-same controls, shuffled and blinded."""
    meta = load_meta()
    pid = meta.pid.to_numpy()
    sheet = pd.read_csv(E16 / "audit_review_sheet.csv")
    g2_pairs = set(sheet.loc[sheet.audit == "G2", "pid_pair"])
    ss = pd.read_csv(RES / "second_search_id_pairs.csv")
    ss_pairs = set(ss.pid_pair)
    ids = pd.Series(meta.pid.unique())
    stem_pairs = {pair_key(a, b) for _, s in ids.groupby(ids.map(stem)) for a, b in itertools.combinations(s, 2)}
    review = sorted(g2_pairs | ss_pairs | stem_pairs)
    in_cand = {p for pp in review for p in pp.split(" | ")}
    hits = pd.read_csv(E16 / "audit_g2_pairs.csv", dtype={"pid_a": str, "pid_b": str})
    sver = pd.read_csv(WORK / "second_search_slicepairs.csv.gz", dtype={"pid_q": str, "pid_d": str})
    sver = sver[sver.verified]
    imgs = load_images(meta)
    th = thumbs(imgs)
    rend = Renderer(imgs)
    rng = np.random.default_rng(SEED)

    # known different: the most similar-looking cross-class ID pairs, each ID used once, not a candidate pair
    uid, codes = np.unique(pid, return_inverse=True)
    M = id_pair_max_corr(th, codes, len(uid))
    cls_of = meta.groupby("pid").class_name.first().reindex(uid).to_numpy()
    iu = np.triu_indices(len(uid), 1)
    order = np.argsort(-M[iu])
    diff, used = [], set()
    for o in order:
        a, b = uid[iu[0][o]], uid[iu[1][o]]
        if cls_of[iu[0][o]] == cls_of[iu[1][o]] or a in used or b in used or pair_key(a, b) in review:
            continue
        diff.append(pair_key(a, b))
        used |= {a, b}
        if len(diff) == N_CONTROLS:
            break

    # known same: one ID shown as two "records", non-adjacent slices (>= 2 apart in file order)
    n_sl = meta.groupby("pid").size()
    pool_ids = sorted(p for p in n_sl.index if n_sl[p] >= 6 and p not in in_cand and p not in used)
    same_ids = [str(x) for x in rng.choice(pool_ids, N_CONTROLS, replace=False)]

    items = ([("pair", p) for p in review] + [("control_different", p) for p in diff]
             + [("control_same", p) for p in same_ids])
    perm = rng.permutation(len(items))
    out_img = WORK / "review" / "img"
    if out_img.is_dir():
        for f in out_img.glob("*.png"):
            f.unlink()
    out_img.mkdir(parents=True, exist_ok=True)
    key = []
    for n, o in enumerate(perm):
        kind, pp = items[o]
        if kind == "control_same":
            rows = meta.index[meta.pid == pp].to_numpy()
            rows = rows[np.argsort(meta.file[rows].astype(int).to_numpy())]
            ra, rb = rows[0::2], rows[1::2]  # two disjoint "records": alternate slices in file order
            pa, pb = np.arange(0, len(rows), 2), np.arange(1, len(rows), 2)
            c = np.einsum("ad,bod->abo", th[ra, 0], th[rb]).max(2)
            c[np.abs(pa[:, None] - pb[None, :]) < 2] = -2.0  # non-adjacent only (gap >= 3)
            flat = [f for f in np.argsort(-c, axis=None) if c.flat[f] > -2.0][:12]
            cands = [(int(ra[f // len(rb)]), int(rb[f % len(rb)])) for f in flat]
            how = "same_id_two_records_nonadjacent_corr64_top12_sift_rerank"
        else:
            a, b = pp.split(" | ")
            h = hits[hits.pid_pair == pp].sort_values(["inliers", "ncc"], ascending=False)
            sv = sver[sver.pid_pair == pp].sort_values(["inliers", "ncc"], ascending=False)
            if len(h):
                cands, how = [(int(x.row_a), int(x.row_b)) for x in h.head(3).itertuples()], "g2_hits"
            elif len(sv):
                cands, how = [(int(x.q), int(x.d)) for x in sv.head(3).itertuples()], "second_search_hits"
            else:
                cands = [(x, y) for x, y, _ in best_corr_pairs(th, np.flatnonzero(pid == a), np.flatnonzero(pid == b), k=12)]
                how = "corr64_top12_sift_rerank"
        if how.endswith("rerank"):
            ranked = sorted(((rend.panel(x, y), x, y) for x, y in cands), key=lambda t: (t[0][1], t[0][2]), reverse=True)
            cands = [(x, y) for _, x, y in ranked[:3]]
        panels, scores = [], []
        for x, y in cands:
            pnl, inl, ncc = rend.panel(x, y)
            panels.append(pnl)
            scores.append((x, y, inl, round(ncc, 4)))
        iid = f"R{n:03d}"
        cv2.imwrite(str(out_img / f"{iid}.png"), np.vstack(panels))
        key.append({"item": iid, "kind": kind, "pid_pair": pp, "rows_rendered_by": how, "slice_pairs": json.dumps(scores),
                    "in_exp016_g2": pp in g2_pairs, "in_second_search": pp in ss_pairs, "in_li_stem_groups": pp in stem_pairs})
    kdf = pd.DataFrame(key)
    kdf.to_csv(WORK / "key.csv", index=False)
    kdf[["item"]].to_csv(RES / "review_items.csv", index=False)
    write_page(kdf.item.tolist())
    print(kdf.kind.value_counts().to_dict(), "->", WORK / "review")


def write_page(items: list[str]) -> None:
    opts = ["same person", "different people", "unsure"]
    parts = ["<!DOCTYPE html><html><head><meta charset='utf-8'><title>EXP-023 patient-ID review</title>",
             "<style>body{font-family:sans-serif;max-width:760px;margin:auto}.it{border-bottom:1px solid #ccc;padding:12px 0}"
             "img{max-width:100%}label{margin-right:16px}</style></head><body>",
             "<h2>EXP-023: are these two patient records the same person?</h2>",
             "<p>Each item shows up to three rows. In each row: a slice from record 1, the most similar slice from record 2, "
             "and slice 1 warped onto slice 2. Judge the <b>person</b> (skull shape, ventricles, anatomy), not the tumour type. "
             "Work alone; do not discuss with the other rater until both files are submitted. There are no scores on purpose. If the two records only show different views (for example axial against coronal) or the third image is empty, judge as well as you can or answer unsure.</p>",
             "<p>Your name: <input id='rater' placeholder='Mudar or Ibrahim'></p>"]
    for it in items:
        parts.append(f"<div class='it'><h3>{it}</h3><img src='img/{it}.png'><br>")
        for o in opts:
            parts.append(f"<label><input type='radio' name='{it}' value='{html.escape(o)}'> {o}</label>")
        parts.append("</div>")
    parts.append("<p><button onclick='dl()'>Download my labels (CSV)</button></p><script>"
                 f"const ITEMS={json.dumps(items)};function dl(){{const r=document.getElementById('rater').value.trim();"
                 "if(!r){alert('Enter your name first');return}let miss=ITEMS.filter(i=>!document.querySelector(`input[name=${i}]:checked`));"
                 "if(miss.length&&!confirm(miss.length+' items unlabelled. Download anyway?'))return;"
                 "let s='item,label\\n'+ITEMS.map(i=>{let e=document.querySelector(`input[name=${i}]:checked`);return i+','+(e?e.value:'')}).join('\\n');"
                 "let a=document.createElement('a');a.href=URL.createObjectURL(new Blob([s],{type:'text/csv'}));"
                 "a.download='exp023_labels_'+r+'.csv';a.click()}</script></body></html>")
    (WORK / "review" / "review.html").write_text("".join(parts), encoding="utf-8")


# ============================================================================ figure
def part_figure() -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    meta = load_meta()
    fold_of = meta.groupby("pid").fold.first()
    cls_of = meta.groupby("pid").class_name.first()
    hits = pd.read_csv(E16 / "audit_g2_pairs.csv", dtype={"pid_a": str, "pid_b": str})
    lab = pd.read_csv(E16 / "audit_review_labels.csv").merge(pd.read_csv(E16 / "audit_review_sheet.csv")[["item", "pid_pair"]], on="item")
    same = lab.pid_pair[lab.label == "same subject"].tolist()
    assert len(same) == 9, same
    imgs = {}

    def img(row: int) -> np.ndarray:
        if row not in imgs:
            imgs[row] = T.minmax_u8(read_case(MAT / f"{meta.file[row]}.mat").image)
        return imgs[row]

    rows = []
    for gi, grp in enumerate(GROUPS):
        kind = "suffix (MR stem)" if len({stem(p) for p in grp}) == 1 else "unrelated numbers"
        for pp in [p for p in same if set(p.split(" | ")) <= grp]:
            h = hits[hits.pid_pair == pp].sort_values(["inliers", "ncc"], ascending=False).iloc[0]
            weak = h.inliers < WEAK[0] or h.ncc < WEAK[1]
            rows.append({"group": gi + 1, "kind": kind, "pid_pair": pp, "row_a": int(h.row_a), "row_b": int(h.row_b),
                         "pid_a": h.pid_a, "pid_b": h.pid_b, "fold_a": int(fold_of[h.pid_a]) + 1, "fold_b": int(fold_of[h.pid_b]) + 1,
                         "class": cls_of[h.pid_a], "inliers": int(h.inliers), "ncc": float(h.ncc), "n_slice_pairs_pass": int((hits.pid_pair == pp).sum()),
                         "weak": bool(weak)})
    df = pd.DataFrame(rows).sort_values(["kind", "group"], ascending=[False, True]).reset_index(drop=True)
    RES.mkdir(parents=True, exist_ok=True)
    df.to_csv(RES / "figure_pairs.csv", index=False)

    bg, fg, grey, accent, warn = "#0B0F14", "#E6EDF3", "#7D8590", "#00C2A8", "#FF6B6B"
    n = len(df)
    fig, axes = plt.subplots(n, 2, figsize=(7.2, 3.15 * n), facecolor=bg)
    for i, x in df.iterrows():
        for j, (r, p, f) in enumerate(((x.row_a, x.pid_a, x.fold_a), (x.row_b, x.pid_b, x.fold_b))):
            ax = axes[i, j]
            ax.imshow(img(r), cmap="gray")
            ax.set_xticks([]), ax.set_yticks([])
            for s in ax.spines.values():
                s.set_color(warn if x.weak else accent)
            ax.set_title(f"ID {p}  ·  fold {f}", color=fg, fontsize=10)
        cross = "different folds" if x.fold_a != x.fold_b else "same fold"
        tag = "  ·  WEAK MATCH" if x.weak else ""
        axes[i, 0].text(0, -0.13, f"Group {x.group} · {x.kind} · {x['class']} · {cross}\n"
                        f"best slice pair: {x.inliers} SIFT inliers, NCC {x.ncc:.2f} · {x.n_slice_pairs_pass} slice pairs pass{tag}",
                        transform=axes[i, 0].transAxes, color=warn if x.weak else grey, fontsize=8.5, va="top")
    fig.suptitle("Patient IDs that appear to be the same person\n(EXP-016 G2, one rater; two-rater review pending: EXP-023)",
                 color=fg, fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.985), h_pad=3.2)
    out = Path("presentation/figures/fig_duplicate_ids.png")
    fig.savefig(out, dpi=150, facecolor=bg)
    print(df[["group", "kind", "pid_pair", "fold_a", "fold_b", "inliers", "ncc", "weak"]].to_string())
    print("->", out)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("part", choices=("partb", "kit", "figure"))
    ap.add_argument("--n-boot", type=int, default=2000)
    a = ap.parse_args()
    {"partb": lambda: part_b(a.n_boot), "kit": part_kit, "figure": part_figure}[a.part]()


if __name__ == "__main__":
    main()
