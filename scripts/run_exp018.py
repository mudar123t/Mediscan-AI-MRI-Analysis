"""EXP-018: does documented training-data exposure inflate MedSAM's segmentation scores? (session A5)

Pre-specification: project-log/experiments/EXP-018-medsam-exposure-effect.md (approved 2026-12-06).

Steps (each writes to ``paths.work``; ``infer`` is resumable per chunk of items):
  sets     build X (BRISC near-identity copies of Figshare meningioma), U (BRISC non-Figshare meningioma)
           and F (Figshare originals with a near-identity BRISC copy); refit the similarity transforms;
           subject clusters. CPU.
  g0       gate G0 for arm E2: (a) registration NCC >= 0.90 + 30 overlays for Kareem, (b) independence of
           the BRISC masks (median Dice(Figshare mask, warped BRISC mask) >= 0.95 -> E2 not run). CPU.
  probe    time the inference of 50 random items with both models (GPU) and project the full run.
  infer    MedSAM and SAM ViT-B on every (item, perturbation, prompt) unit. GPU, resumable.
  analyse  DiD estimands with cluster bootstrap and Holm; results.json in the results folder. CPU.

Usage:
    .venv/Scripts/python scripts/run_exp018.py --config configs/exp018.yaml --step sets
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import time
import zipfile
from multiprocessing import Pool
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pandas as pd

from mediscan.dedup import stage2 as S2
from mediscan.dedup import transforms as T
from mediscan.dedup import verify as V
from mediscan.exposure import geometry as G
from mediscan.exposure import stats as ST
from mediscan.metrics.seg import dice
from mediscan.utils.repro import environment_info, load_config

MODEL_KEYS = ("medsam", "sam")


# ============================================================================ shared
def P(cfg: dict) -> dict[str, Path]:
    p = cfg["paths"]
    w = Path(p["work"])
    return {"work": w, "sets": w / "sets", "g0": w / "g0", "infer": w / "infer", "res": Path(p["results"])}


def save_config(cfg: dict, cfg_path: str, step: str) -> None:
    d = P(cfg)["work"]
    d.mkdir(parents=True, exist_ok=True)
    shutil.copy(cfg_path, d / f"config_{step}.yaml")


def seg_members(cls_member: str, cfg: dict) -> tuple[str, str]:
    """Segmentation-task image and mask members of a BRISC classification member (same file stem)."""
    rel = cls_member[len(cfg["paths"]["brisc_cls_prefix"]):]  # e.g. train/meningioma/brisc2025_..._t1.jpg
    split, _, name = rel.split("/")
    stem = Path(name).stem
    seg = cfg["paths"]["brisc_seg_prefix"]
    return f"{seg}{split}/images/{name}", f"{seg}{split}/masks/{stem}.png"


def plane_of(name: str) -> str:
    for p in ("_ax_", "_co_", "_sa_"):
        if p in name:
            return p.strip("_")
    return "unknown"


def figshare_gray_mask(cfg: dict, file_id: int) -> tuple[np.ndarray, np.ndarray]:
    """Native-resolution Figshare rendering (min-max uint8, as in EXP-016/017) and its {0, 1} mask."""
    from mediscan.data.figshare import read_case

    c = read_case(Path(cfg["paths"]["figshare_mat"]) / f"{file_id}.mat")
    return T.minmax_u8(c.image), (c.mask > 0).astype(np.uint8)


def matrix(row: pd.Series) -> np.ndarray:
    return np.array([[row.m00, row.m01, row.m02], [row.m10, row.m11, row.m12]], np.float64)


# ============================================================================ sets
_W: dict[str, Any] = {}


def _init_refit(cfg: dict) -> None:
    cv2.setNumThreads(1)
    _W["cfg"] = cfg
    _W["zip"] = zipfile.ZipFile(cfg["paths"]["brisc_zip"])


def _refit(t: tuple[str, int, int]) -> dict[str, Any]:
    """Re-estimate the similarity transform BRISC copy -> Figshare (256 DB frame) with EXP-016 local_verify."""
    member, fig_row, fig_file = t
    cfg = _W["cfg"]
    s = cfg["sets"]
    b = T.decode_gray(_W["zip"].read(member))
    prep = V.prepare_corpus(b)
    pre = prep.shape[0] / b.shape[0]
    fig, _ = figshare_gray_mask(cfg, fig_file)
    r = V.local_verify(prep, V.sift_features(prep), V.make_db_entry(fig), s["sift"]["lowe_ratio"],
                       s["sift"]["ransac_reproj_px"], affine=False)
    rec: dict[str, Any] = {"member": member, "figshare_row": fig_row, "inliers": r.inliers, "ncc": r.ncc,
                           "overlap": r.overlap, "flipped": bool(r.flipped), "brisc_h": b.shape[0],
                           "brisc_w": b.shape[1], "prescale": pre}
    if r.M is None:
        return rec | {"near_identity": False, "near_identity_up_to_mirror": False}
    Mf = G.compose_prescale(r.M, pre)  # original BRISC pixels -> Figshare 256 frame (mirrored frame if flipped)
    sp = G.similarity_params(Mf)
    ni = G.near_identity(Mf, r.flipped, b.shape[:2], s["near_identity"]["max_rot_deg"],
                         s["near_identity"]["max_scale_dev"])
    ni_any = G.near_identity(Mf, False, b.shape[:2], s["near_identity"]["max_rot_deg"],
                             s["near_identity"]["max_scale_dev"])
    # stored matrix: (un-mirrored, if flipped) BRISC pixels -> Figshare 256 frame, a proper similarity
    Mu = G.unmirror_matrix(Mf, b.shape[1]) if r.flipped else Mf
    return rec | {"rotation_deg": sp.rotation_deg, "scale": sp.scale,
                  "scale_ratio": sp.scale / G.expected_scale(b.shape[:2]), "tx": sp.tx, "ty": sp.ty,
                  "near_identity": bool(ni), "near_identity_up_to_mirror": bool(ni_any),
                  **{f"m{i}{j}": float(Mu[i, j]) for i in range(2) for j in range(3)}}


def brisc_cls_members(cfg: dict) -> list[str]:
    """The 6,000 classification members in the order of ``ref256_brisc.npy`` (sorted, as ``load_brisc``)."""
    pre = cfg["paths"]["brisc_cls_prefix"]
    with zipfile.ZipFile(cfg["paths"]["brisc_zip"]) as z:
        return [n for n in sorted(z.namelist()) if n.startswith(pre) and n.lower().endswith((".jpg", ".jpeg", ".png"))]


def u_clusters(cfg: dict, u_members: list[str]) -> tuple[dict[str, str], int]:
    """Clusters of U: connected components of within-BRISC rule-(a) edges (64^2 dihedral corr >= 0.96)."""
    members = brisc_cls_members(cfg)
    ref = np.load(cfg["paths"]["brisc_ref256"], mmap_mode="r")
    if len(ref) != len(members):
        raise SystemExit(f"ref256_brisc has {len(ref)} images, expected {len(members)}")
    t8 = np.stack([V.thumbs64_8(np.asarray(ref[i])) for i in range(len(ref))]).astype(np.float32)
    edges = S2.dup_edges(t8[:, 0], t8, cfg["sets"]["cluster_corr64"])
    lab = S2.components(len(members), edges)
    pos = {m: i for i, m in enumerate(members)}
    return {m: f"u{lab[pos[m]]}" for m in u_members}, int(len(edges))


def step_sets(cfg: dict, workers: int) -> None:
    pp = P(cfg)
    pp["sets"].mkdir(parents=True, exist_ok=True)
    pre = cfg["paths"]["brisc_cls_prefix"]
    att = pd.read_csv(cfg["paths"]["attribution"])
    b = att[(att.set == "brisc") & (att.class_name != "no_tumor")].copy()
    b["member"] = pre + b.key.str.slice(len("brisc:"))
    meta = pd.read_csv(cfg["paths"]["figshare_meta"], dtype={"pid": str})

    # U: non-Figshare BRISC tumour images (figshare_class "none"); E1/P use the meningioma ones
    u_all = b[b.figshare_class == "none"]
    u = u_all[u_all.class_name == "meningioma"].sort_values("key")
    # strong Figshare copies: per Figshare slice the copy with the most SIFT inliers (ties: first key)
    s = b[b.figshare_class == "strong"].sort_values(["figshare_ref", "figshare_inliers", "key"],
                                                    ascending=[True, False, True])
    best = s.drop_duplicates("figshare_ref").copy()
    best["figshare_row"] = best.figshare_ref.str.slice(len("figshare:")).astype(int)
    print(f"U: {len(u_all)} non-Figshare tumour images ({len(u)} meningioma); "
          f"strong copies: {len(s)} of {best.figshare_row.nunique()} Figshare slices", flush=True)

    t0 = time.time()
    tasks = [(m, int(r), int(meta.file[int(r)])) for m, r in zip(best.member, best.figshare_row)]
    with Pool(workers, initializer=_init_refit, initargs=(cfg,)) as pool:
        recs = list(pool.imap(_refit, tasks, chunksize=16))
    pairs = pd.DataFrame(recs)
    pairs["class_name"] = [str(meta.class_name[r]) for r in pairs.figshare_row]
    pairs["plane"] = [plane_of(m) for m in pairs.member]
    pairs.to_csv(pp["sets"] / "pairs.csv", index=False)
    print(f"refit {len(pairs)} pairs in {time.time() - t0:.0f} s; near-identity {int(pairs.near_identity.sum())}",
          flush=True)

    # segmentation members: image bytes must equal the classification image (masks belong to them)
    rows = []
    with zipfile.ZipFile(cfg["paths"]["brisc_zip"]) as z:
        names = set(z.namelist())

        def seg(member: str) -> tuple[str, str]:
            im, mk = seg_members(member, cfg)
            if im not in names or mk not in names:
                raise SystemExit(f"no segmentation image/mask for {member}")
            if z.read(im) != z.read(member):
                raise SystemExit(f"segmentation image differs from classification image: {member}")
            return im, mk

        # all copies that are near-identity up to a mirror; "mirrored" ones are used (un-mirrored, lossless)
        # only if the config allows it (frozen pre-spec: not allowed, see ``selected``)
        ni = pairs[pairs.near_identity_up_to_mirror].reset_index(drop=True)
        codes = cfg["sets"]["set_codes"]
        for i, r in ni.iterrows():  # F: all classes
            im, mk = seg(r.member)
            fr = meta.iloc[int(r.figshare_row)]
            rows.append({"set": "F", "set_index": i, "class_name": r.class_name, "plane": r.plane,
                         "mirrored": bool(r.flipped), "figshare_row": int(r.figshare_row),
                         "figshare_file": int(fr.file), "pid": str(fr.pid),
                         "cluster": ST.subject_of_pid(fr.pid), "brisc_image": im, "brisc_mask": mk,
                         "ncc": r.ncc, **{f"m{a}{c}": r[f"m{a}{c}"] for a in range(2) for c in range(3)}})
        xi = ni[ni.class_name == "meningioma"].reset_index(drop=True)
        for i, r in xi.iterrows():  # X: meningioma BRISC copies
            im, mk = seg(r.member)
            fr = meta.iloc[int(r.figshare_row)]
            rows.append({"set": "X", "set_index": i, "class_name": "meningioma", "plane": r.plane,
                         "mirrored": bool(r.flipped), "figshare_row": int(r.figshare_row),
                         "figshare_file": int(fr.file), "pid": str(fr.pid),
                         "cluster": ST.subject_of_pid(fr.pid), "brisc_image": im, "brisc_mask": mk, "ncc": r.ncc})
        ucl, n_edges = u_clusters(cfg, list(u.member))
        for i, m in enumerate(u.member):
            im, mk = seg(m)
            rows.append({"set": "U", "set_index": i, "class_name": "meningioma", "plane": plane_of(m),
                         "mirrored": False, "cluster": ucl[m], "brisc_image": im, "brisc_mask": mk})
    items = pd.DataFrame(rows)
    items.insert(0, "item_id", range(len(items)))
    items["set_code"] = items.set.map(codes)
    items.to_csv(pp["sets"] / "items.csv", index=False)

    summ = {
        "u_non_figshare_tumour": u_all.class_name.value_counts().to_dict(),
        "strong_copies": int(len(s)), "figshare_slices_with_strong_copy": int(best.figshare_row.nunique()),
        "refit": {"n": int(len(pairs)), "flipped": int(pairs.flipped.sum()), "no_fit": int(pairs.m00.isna().sum()),
                  "near_identity": int(pairs.near_identity.sum()),
                  "near_identity_by_class": pairs[pairs.near_identity].class_name.value_counts().to_dict(),
                  "near_identity_up_to_mirror": int(pairs.near_identity_up_to_mirror.sum()),
                  "near_identity_up_to_mirror_by_class":
                      pairs[pairs.near_identity_up_to_mirror].class_name.value_counts().to_dict(),
                  "abs_rotation_deg_quantiles": pairs.rotation_deg.abs().quantile([.5, .9, .99]).round(3).tolist(),
                  "scale_ratio_quantiles": pairs.scale_ratio.quantile([.01, .5, .99]).round(4).tolist()},
        "items_strict": items[~items.mirrored].set.value_counts().to_dict(),
        "items_up_to_mirror": items.set.value_counts().to_dict(),
        "planes_strict": {k: g.plane.value_counts().to_dict() for k, g in items[~items.mirrored].groupby("set")},
        "planes_up_to_mirror": {k: g.plane.value_counts().to_dict() for k, g in items.groupby("set")},
        "clusters_strict": {k: int(g.cluster.nunique()) for k, g in items[~items.mirrored].groupby("set")},
        "clusters_up_to_mirror": {k: int(g.cluster.nunique()) for k, g in items.groupby("set")},
        "u_rule_a_edges_within_brisc": n_edges,
        "runtime_s": time.time() - t0,
    }
    (pp["sets"] / "sets_summary.json").write_text(json.dumps(summ, indent=2, default=str), encoding="utf-8")
    print(json.dumps(summ, indent=1, default=str), flush=True)


# ============================================================================ g0
def load_brisc(z: zipfile.ZipFile, im: str, mk: str, mirrored: bool = False) -> tuple[np.ndarray, np.ndarray]:
    """BRISC image (grey) and {0, 1} mask; a mirrored copy is mirrored back (lossless) if ``mirrored``."""
    img = T.decode_gray(z.read(im))
    mask = G.binarise(cv2.imdecode(np.frombuffer(z.read(mk), np.uint8), cv2.IMREAD_GRAYSCALE))
    if mask.shape != img.shape:
        raise SystemExit(f"mask/image shape mismatch: {mk}")
    if mirrored:
        img, mask = np.ascontiguousarray(np.fliplr(img)), np.ascontiguousarray(np.fliplr(mask))
    return img, mask


def selected(items: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Items of the run: mirrored copies only where the config allows them (frozen pre-spec: nowhere)."""
    am = cfg["sets"]["allow_mirrored"]
    keep = (~items.mirrored) | ((items.set == "X") & am["X"]) | ((items.set == "F") & am["F_e2"])
    return items[keep]


def overlay_tile(fig256: np.ndarray, warped: np.ndarray, fm: np.ndarray, bm: np.ndarray, label: str) -> np.ndarray:
    """Left: magenta = Figshare, green = warped BRISC (grey where they agree), contours yellow = Figshare
    mask, cyan = warped BRISC mask. Right: 32 px checkerboard of the two images."""
    comp = np.dstack([fig256, warped, fig256]).copy()  # BGR
    for m, col in ((fm, (0, 255, 255)), (bm, (255, 255, 0))):
        cs, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(comp, cs, -1, col, 1)
    yy, xx = np.mgrid[:256, :256]
    chk = np.where(((yy // 32) + (xx // 32)) % 2 == 0, fig256, warped)
    tile = np.concatenate([comp, np.dstack([chk] * 3)], 1)
    cv2.putText(tile, label, (4, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1, cv2.LINE_AA)
    return tile


def step_g0(cfg: dict) -> None:
    pp = P(cfg)
    pp["g0"].mkdir(parents=True, exist_ok=True)
    items = pd.read_csv(pp["sets"] / "items.csv")
    F = items[items.set == "F"].reset_index(drop=True)
    meta_m256 = np.load(cfg["paths"]["figshare_masks256"], mmap_mode="r")
    recs, fig_bits, brisc_bits, tiles_src = [], [], [], {}
    rng = np.random.default_rng(cfg["seed"])
    strict = np.flatnonzero(~F.mirrored.to_numpy())
    mirr = np.flatnonzero(F.mirrored.to_numpy())
    show = set(rng.choice(strict, size=min(cfg["g0"]["n_overlays"], len(strict)), replace=False).tolist())
    show_m = set(rng.choice(mirr, size=min(cfg["g0"]["n_overlays_mirrored"], len(mirr)), replace=False).tolist())
    with zipfile.ZipFile(cfg["paths"]["brisc_zip"]) as z:
        for i, r in F.iterrows():
            fig, fmask = figshare_gray_mask(cfg, int(r.figshare_file))
            bimg, bmask = load_brisc(z, r.brisc_image, r.brisc_mask, bool(r.mirrored))
            M = matrix(r)
            fm = G.to_out(fmask)
            bm = G.warp_mask(bmask, M)
            fig256 = cv2.resize(fig, (256, 256), interpolation=cv2.INTER_AREA)
            warped, valid = G.warp_image(bimg, M)
            recs.append({"item_id": int(r.item_id), "class_name": r.class_name, "mirrored": bool(r.mirrored),
                         "ncc_refit": float(r.ncc), "ncc_g0": G.ncc(fig256, warped, valid),
                         "dice_fig_vs_brisc": dice(fm, bm), "fig_area": int(fm.sum()), "brisc_area": int(bm.sum()),
                         "orient_check": dice(fm, np.asarray(meta_m256[int(r.figshare_row)]))})
            fig_bits.append(G.pack(fm))
            brisc_bits.append(G.pack(bm))
            if i in show or i in show_m:
                tiles_src[i] = overlay_tile(fig256, warped, fm, bm,
                                            f"#{r.item_id} {r.class_name[:4]}{' MIR' if r.mirrored else ''} "
                                            f"ncc {recs[-1]['ncc_g0']:.3f} dice {recs[-1]['dice_fig_vs_brisc']:.2f}")
    g = pd.DataFrame(recs)
    if g.orient_check.median() < 0.95:
        raise SystemExit(f"pre-specified check failed: orientation check median Dice {g.orient_check.median():.3f}")
    g["e2_ok"] = g.ncc_g0 >= cfg["g0"]["min_ncc"]
    g.to_csv(pp["g0"] / "g0.csv", index=False)
    np.savez_compressed(pp["g0"] / "masks256.npz", item_id=g.item_id.to_numpy(), fig=np.stack(fig_bits),
                        brisc=np.stack(brisc_bits))
    # overlay sheets (5 columns of 512 x 256 tiles): the frozen (non-mirrored) population and mirrored copies
    for name, idx in (("g0_overlays.png", show), ("g0_overlays_mirrored.png", show_m)):
        tiles = [tiles_src[k] for k in sorted(idx)]
        if tiles:
            rows_img = [np.concatenate(tiles[k:k + 5] + [np.zeros_like(tiles[0])] * (5 - len(tiles[k:k + 5])), 1)
                        for k in range(0, len(tiles), 5)]
            cv2.imwrite(str(pp["g0"] / name), np.concatenate(rows_img, 0))

    def summary(df: pd.DataFrame) -> dict[str, Any]:
        ok = df[df.e2_ok]
        med = float(ok.dice_fig_vs_brisc.median())
        return {"n_pairs": int(len(df)), "ncc_g0_quantiles_min_p01_p50": df.ncc_g0.quantile([0, .01, .5]).round(4).tolist(),
                "e2_ok": int(df.e2_ok.sum()), "excluded_low_ncc": int((~df.e2_ok).sum()),
                "dice_fig_vs_brisc_median": med,
                "dice_fig_vs_brisc_quartiles": ok.dice_fig_vs_brisc.quantile([.25, .5, .75]).round(4).tolist(),
                "dice_fig_vs_brisc_median_by_class":
                    ok.groupby("class_name").dice_fig_vs_brisc.median().round(4).to_dict(),
                "share_dice_ge_0.95": float((ok.dice_fig_vs_brisc >= 0.95).mean()),
                "area_ratio_brisc_over_fig_median": float((ok.brisc_area / ok.fig_area.clip(lower=1)).median()),
                "run_e2": bool(med < cfg["g0"]["independence_dice"])}

    pop = "up_to_mirror" if cfg["sets"]["allow_mirrored"]["F_e2"] else "strict"
    res = {"strict": summary(g[~g.mirrored]), "up_to_mirror": summary(g), "mirrored_only": summary(g[g.mirrored]),
           "orientation_check_median_dice": float(g.orient_check.median()), "e2_population": pop}
    run_e2 = res[pop]["run_e2"]
    res |= {"run_e2": run_e2,
            "decision_b": "E2 runs (BRISC masks not derived from Figshare by this rule)" if run_e2
            else "E2 NOT run: BRISC masks look derived from the Figshare masks",
            "overlay_items": [int(F.item_id[k]) for k in sorted(show)],
            "overlay_items_mirrored": [int(F.item_id[k]) for k in sorted(show_m)],
            "kareem_overlay_review": "PENDING"}
    (pp["g0"] / "g0.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(json.dumps(res, indent=1), flush=True)


# ============================================================================ inference
def item_units(r: pd.Series, cfg: dict, z: zipfile.ZipFile, g0m: dict[int, tuple[np.ndarray, np.ndarray]]):
    """Yield (cond, image, [(prompt, box, refs{name: mask256}), ...]) for one item."""
    perts = cfg["inference"]["perturbations"]
    if r.set in ("X", "U"):
        img, mask = load_brisc(z, r.brisc_image, r.brisc_mask, bool(r.mirrored))
        for cond in perts:
            im, mk = G.perturb(img, mask, cond)
            ref = G.to_out(mk)
            yield cond, im, [("ref", ref, {"brisc": ref})]
        return
    img, mask = figshare_gray_mask(cfg, int(r.figshare_file))
    fm, bm = g0m[int(r.item_id)]
    yield "orig", img, [("union", None, {"figshare": fm, "brisc": bm}), ("fig", fm, {"figshare": fm})]
    if r.class_name == "meningioma" and not r.mirrored:  # P secondary: frozen F population
        for cond in perts[1:]:
            im, mk = G.perturb(img, mask, cond)
            ref = G.to_out(mk)
            yield cond, im, [("fig", ref, {"figshare": ref})]


def process_item(model, r: pd.Series, cfg: dict, z, g0m) -> tuple[list[dict[str, Any]], list[np.ndarray]]:
    from mediscan.medsam import box_from_mask

    jc = cfg["inference"]["jitter"]
    recs, bits = [], []
    for cond, im, prompts in item_units(r, cfg, z, g0m):
        boxes, spans = [], []
        for prompt, boxmask, refs in prompts:
            box = G.union_box(refs["figshare"], refs["brisc"]) if boxmask is None else box_from_mask(boxmask)
            if box is None:
                spans.append(None)
                continue
            jit = G.outward_jitter(box, [cfg["seed"], int(r.set_code), int(r.set_index)], jc["k"], jc["max_px"])
            spans.append((len(boxes), 1 + len(jit)))
            boxes.extend([box, *jit])
        masks = model.segment(model.embed(im), np.stack(boxes)) if boxes else None
        for (prompt, _, refs), sp in zip(prompts, spans):
            idx = -1
            if sp is not None:  # keep the primary-prompt mask (bit-packed) for later checks and figures
                idx = len(bits)
                bits.append(G.pack(masks[sp[0]]))
            for ref_name, ref in refs.items():
                rec = {"item_id": int(r.item_id), "cond": cond, "prompt": prompt, "ref": ref_name,
                       "ref_area": int(ref.sum()), "mask_idx": idx}
                if sp is None:
                    recs.append(rec | {"dice": np.nan, "dice_jit": np.nan, "pred_area": -1})
                    continue
                m = masks[sp[0]:sp[0] + sp[1]]
                recs.append(rec | {"dice": dice(m[0], ref), "dice_jit": float(np.mean([dice(x, ref) for x in m[1:]])),
                                   "pred_area": int(m[0].sum())})
    return recs, bits


def load_g0_masks(cfg: dict) -> dict[int, tuple[np.ndarray, np.ndarray]]:
    d = np.load(P(cfg)["g0"] / "masks256.npz")
    return {int(i): (G.unpack(f), G.unpack(b)) for i, f, b in zip(d["item_id"], d["fig"], d["brisc"])}


def run_items(cfg: dict, key: str, items: pd.DataFrame, out_dir: Path | None) -> float:
    """Run one model over items in chunks (skip finished chunk files); return seconds of compute."""
    from mediscan.medsam import MedSAM

    import torch

    model = MedSAM(model_id=cfg["models"][key])
    g0m = load_g0_masks(cfg)
    ch = cfg["inference"]["chunk"]
    t_run = 0.0
    with zipfile.ZipFile(cfg["paths"]["brisc_zip"]) as z:
        for c in range(0, len(items), ch):
            f = out_dir / f"chunk_{c // ch:04d}.npz" if out_dir is not None else None
            if f is not None and f.is_file():
                continue
            t0 = time.time()
            recs, bits = [], []
            for _, r in items.iloc[c:c + ch].iterrows():
                rr, bb = process_item(model, r, cfg, z, g0m)
                off = len(bits)
                recs += [x | {"mask_idx": x["mask_idx"] + off if x["mask_idx"] >= 0 else -1} for x in rr]
                bits += bb
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            t_run += time.time() - t0
            if f is not None:
                tmp = f.with_suffix(".tmp.npz")
                np.savez_compressed(tmp, records=json.dumps(recs),
                                    masks=np.stack(bits) if bits else np.zeros((0, 8192), np.uint8))
                os.replace(tmp, f)
                print(f"  {key} chunk {c // ch:04d}: {len(recs)} records, {time.time() - t0:.0f} s", flush=True)
    del model
    return t_run


def n_embeddings(items: pd.DataFrame, cfg: dict) -> int:
    k = len(cfg["inference"]["perturbations"])
    xu = int(items.set.isin(["X", "U"]).sum()) * k
    f = items[items.set == "F"]
    return xu + len(f) + int(((f.class_name == "meningioma") & ~f.mirrored).sum()) * (k - 1)


def step_probe(cfg: dict) -> None:
    pp = P(cfg)
    items = selected(pd.read_csv(pp["sets"] / "items.csv"), cfg)
    rng = np.random.default_rng(cfg["seed"])
    sub = items.iloc[np.sort(rng.choice(len(items), cfg["inference"]["probe_items"], replace=False))]
    import torch

    out = {"probe_items": int(len(sub)), "probe_embeddings": n_embeddings(sub, cfg),
           "total_embeddings_per_model": n_embeddings(items, cfg), "gpu": torch.cuda.get_device_name(0)}
    for key in MODEL_KEYS:
        run_items(cfg, key, sub.iloc[:2], None)  # warm-up (cudnn, allocator)
        t = run_items(cfg, key, sub, None)
        out[f"{key}_s_per_embedding"] = t / out["probe_embeddings"]
        out[f"{key}_projected_min"] = t / out["probe_embeddings"] * out["total_embeddings_per_model"] / 60
    out["projected_total_min"] = sum(out[f"{k}_projected_min"] for k in MODEL_KEYS)
    out["peak_vram_mib"] = torch.cuda.max_memory_allocated() / 2**20
    (pp["work"] / "probe.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=1), flush=True)


def step_infer(cfg: dict) -> None:
    pp = P(cfg)
    items = selected(pd.read_csv(pp["sets"] / "items.csv"), cfg)
    g0 = json.loads((pp["g0"] / "g0.json").read_text())
    print(f"infer: {len(items)} items, {n_embeddings(items, cfg)} embeddings per model; "
          f"G0 run_e2={g0['run_e2']}", flush=True)
    for key in MODEL_KEYS:
        d = pp["infer"] / key
        d.mkdir(parents=True, exist_ok=True)
        t = run_items(cfg, key, items, d)
        print(f"{key} done ({t / 60:.1f} min this attempt)", flush=True)


# ============================================================================ analyse
def load_records(cfg: dict) -> pd.DataFrame:
    out = []
    for key in MODEL_KEYS:
        for f in sorted((P(cfg)["infer"] / key).glob("chunk_*.npz")):
            if f.name.endswith(".tmp.npz"):
                continue
            out.append(pd.DataFrame(json.loads(str(np.load(f)["records"]))).assign(model=key))
    return pd.concat(out, ignore_index=True)


def wide(rec: pd.DataFrame, metric: str) -> pd.DataFrame:
    """One row per (item, cond, prompt, ref) with columns medsam / sam for ``metric``."""
    w = rec.pivot_table(index=["item_id", "cond", "prompt", "ref"], columns="model", values=metric, aggfunc="first")
    return w.reset_index()


def step_analyse(cfg: dict) -> None:
    pp = P(cfg)
    ac = cfg["analysis"]
    items = selected(pd.read_csv(pp["sets"] / "items.csv"), cfg).set_index("item_id")
    g0 = json.loads((pp["g0"] / "g0.json").read_text())
    g0t = pd.read_csv(pp["g0"] / "g0.csv").set_index("item_id")
    rec = load_records(cfg)
    expected = 2 * n_embeddings(items.reset_index(), cfg)
    n_units = rec.groupby(["model", "item_id", "cond"]).ngroups
    if n_units != expected:
        raise SystemExit(f"incomplete inference: {n_units} of {expected} (model, item, condition) units")
    levels = ac["planes"]
    nb, alpha = ac["n_boot"], ac["alpha"]

    def rng(arm: int, k: int = 0) -> np.random.Generator:
        return np.random.default_rng([cfg["seed"], arm, k])

    def grp(df: pd.DataFrame, col: str, strata: bool = True) -> ST.Group:
        it = items.loc[df.item_id]
        return ST.Group(df[col].to_numpy(), it.cluster.to_numpy(), it.plane.to_numpy() if strata else None)

    res: dict[str, Any] = {"primary": {}, "secondary": {}, "descriptive": {}, "g0": g0}
    for metric in ("dice", "dice_jit"):
        w = wide(rec, metric)
        w["d"] = w.medsam - w.sam
        tag = "" if metric == "dice" else "_jitter"
        xu = w[(w.prompt == "ref") & (w.ref == "brisc")].copy()
        xu["set"] = items.loc[xu.item_id, "set"].to_numpy()
        o = xu[xu.cond == "orig"]
        X, U = o[o.set == "X"], o[o.set == "U"]
        # E1
        e1 = ST.did(grp(X, "d"), grp(U, "d"), nb, rng(1, int(metric == "dice_jit")), levels, True, alpha)
        (res["primary"] if metric == "dice" else res["secondary"])[f"E1{tag}"] = e1
        res["secondary"][f"E1{tag}_unweighted"] = ST.did(grp(X, "d"), grp(U, "d"), nb, rng(11, int(metric == "dice_jit")),
                                                         alpha=alpha)
        for m in MODEL_KEYS:
            for s, df in (("X", X), ("U", U)):
                res["descriptive"][f"dice{tag}_{m}_{s}"] = ST.one_group(grp(df, m, False), nb, rng(9, len(res["descriptive"])),
                                                                        alpha)
        # P: drop = orig - perturbed, per model; DiD on dropM - dropS
        base = xu[xu.cond == "orig"].set_index("item_id")
        for k, cond in enumerate(cfg["inference"]["perturbations"][1:]):
            pc = xu[xu.cond == cond].set_index("item_id")
            dd = pd.DataFrame({"item_id": pc.index, "set": pc.set,
                               "v": (base.loc[pc.index, "d"] - pc["d"]).to_numpy(),
                               **{f"drop_{m}": (base.loc[pc.index, m] - pc[m]).to_numpy() for m in MODEL_KEYS}})
            Xp, Up = dd[dd.set == "X"], dd[dd.set == "U"]
            r = ST.did(grp(Xp, "v"), grp(Up, "v"), nb, rng(3, 10 * k + (int(metric == "dice_jit"))), levels, True, alpha)
            if cond == "hflip" and metric == "dice":
                res["primary"]["P_hflip"] = r
                res["secondary"]["P_hflip_unweighted"] = ST.did(grp(Xp, "v"), grp(Up, "v"), nb, rng(31), alpha=alpha)
            else:
                res["secondary"][f"P_{cond}{tag}"] = r
            for m in MODEL_KEYS:
                for s, df in (("X", Xp), ("U", Up)):
                    res["descriptive"][f"drop{tag}_{cond}_{m}_{s}"] = float(df[f"drop_{m}"].mean())
            # secondary: F (exact Figshare training pairs, Figshare masks) vs U
            f = w[(w.prompt == "fig") & (w.ref == "figshare")]
            fb, fc = f[f.cond == "orig"].set_index("item_id"), f[f.cond == cond].set_index("item_id")
            fv = pd.DataFrame({"item_id": fc.index, "v": (fb.loc[fc.index, "d"] - fc["d"]).to_numpy()})
            res["secondary"][f"P_{cond}{tag}_F_vs_U"] = ST.did(grp(fv, "v"), grp(Up, "v"), nb,
                                                              rng(4, 10 * k + (int(metric == "dice_jit"))), levels, True, alpha)
        # E2
        if g0["run_e2"]:
            e = w[(w.prompt == "union") & (w.cond == "orig")]
            fig, bri = e[e.ref == "figshare"].set_index("item_id"), e[e.ref == "brisc"].set_index("item_id")
            ok = [i for i in fig.index if bool(g0t.loc[i, "e2_ok"])]
            dm = fig.loc[ok, "medsam"] - bri.loc[ok, "medsam"]
            ds = fig.loc[ok, "sam"] - bri.loc[ok, "sam"]
            df = pd.DataFrame({"item_id": ok, "v": (dm - ds).to_numpy(), "dm": dm.to_numpy(), "ds": ds.to_numpy()})
            r = ST.one_group(grp(df, "v", False), nb, rng(2, int(metric == "dice_jit")), alpha)
            (res["primary"] if metric == "dice" else res["secondary"])[f"E2{tag}"] = r
            res["descriptive"][f"E2{tag}_delta_medsam"] = ST.one_group(grp(df, "dm", False), nb, rng(21), alpha)
            res["descriptive"][f"E2{tag}_delta_sam"] = ST.one_group(grp(df, "ds", False), nb, rng(22), alpha)
            if metric == "dice":
                for c, g in df.assign(c=items.loc[df.item_id, "class_name"].to_numpy()).groupby("c"):
                    res["secondary"][f"E2_{c}"] = ST.one_group(grp(g, "v", False), nb, rng(23, len(c)), alpha)
                res["descriptive"]["E2_delta_unet"] = ST.one_group(grp(unet_delta(cfg, items, ok), "v", False), nb,
                                                                   rng(24), alpha)
        else:
            res["primary"]["E2"] = {"status": "not run (gate G0b)"}
    fam = {k: v["p_two_sided"] for k, v in res["primary"].items() if "p_two_sided" in v}
    for k, p in ST.holm(fam).items():
        res["primary"][k]["p_holm"] = p
        v = res["primary"][k]
        v["reading"] = ("exposure advantage (Holm p < 0.05)" if p < alpha and v["estimate"] > 0
                        else "significant negative DiD" if p < alpha
                        else f"no detectable exposure advantage (at most {max(v['ci_high'], 0):.3f} Dice)")
    res["n_records"] = int(len(rec))
    res["environment"] = environment_info()
    pp["res"].mkdir(parents=True, exist_ok=True)
    (pp["res"] / "results.json").write_text(json.dumps(res, indent=2, default=str), encoding="utf-8")
    print(json.dumps(res["primary"], indent=1, default=str), flush=True)


def unet_delta(cfg: dict, items: pd.DataFrame, ok: list[int]) -> pd.DataFrame:
    """Model R (EXP-002c out-of-fold U-Net, thr 0.5): Dice vs Figshare mask - Dice vs warped BRISC mask."""
    probs: dict[int, np.ndarray] = {}
    for f in sorted(Path(cfg["paths"]["unet_runs"]).glob("fold*/pred_test.npz")):
        d = np.load(f)
        probs |= {int(r): p for r, p in zip(d["rows"], d["probs"])}
    g0m = load_g0_masks(cfg)
    v = []
    for i in ok:
        pred = (probs[int(items.loc[i, "figshare_row"])] >= 128).astype(np.uint8)
        fm, bm = g0m[i]
        v.append(dice(pred, fm) - dice(pred, bm))
    return pd.DataFrame({"item_id": ok, "v": v})


# ============================================================================ figure
FOREST = [  # (key in results.json section, label, primary?)
    ("primary", "E1", "E1 image exposure (X vs U, meningioma)", True),
    ("primary", "E2", "E2 annotation exposure (Figshare vs BRISC mask)", True),
    ("primary", "P_hflip", "P horizontal flip (X vs U)", True),
    ("secondary", "E2_glioma", "E2 glioma", False),
    ("secondary", "E2_meningioma", "E2 meningioma", False),
    ("secondary", "E2_pituitary", "E2 pituitary", False),
    ("secondary", "P_rot5", "P rotation +5 deg", False),
    ("secondary", "P_scale09", "P rescale 0.9", False),
    ("secondary", "P_hflip_F_vs_U", "P flip, Figshare originals vs U", False),
]


def step_figure(cfg: dict) -> None:
    """Forest plot of the difference-in-differences (MedSAM minus SAM), 95 % cluster-bootstrap CIs."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    res = json.loads((P(cfg)["res"] / "results.json").read_text())
    rows = [(lab, res[sec][key], prim) for sec, key, lab, prim in FOREST if key in res[sec]]
    ink, muted = "#1f2328", "#6e7781"
    fig, ax = plt.subplots(figsize=(7.2, 0.42 * len(rows) + 1.2), dpi=200)
    for i, (lab, v, prim) in enumerate(rows):
        y = len(rows) - 1 - i
        c = ink if prim else muted
        ax.plot([v["ci_low"], v["ci_high"]], [y, y], color=c, lw=2, solid_capstyle="round")
        ax.plot(v["estimate"], y, "o", ms=8 if prim else 6, color=c, mec="white", mew=1.5)
        txt = f"{v['estimate']:+.3f} [{v['ci_low']:+.3f}, {v['ci_high']:+.3f}]"
        if prim:
            txt += f"  Holm p {v['p_holm']:.2f}"
        ax.text(1.02, y, txt, transform=ax.get_yaxis_transform(), va="center", fontsize=7.5, color=ink)
    ax.axvline(0, color=muted, lw=1, zorder=0)
    ax.set_yticks(range(len(rows)), [r[0] for r in rows][::-1], fontsize=8)
    for t, (_, _, prim) in zip(ax.get_yticklabels(), rows[::-1]):
        t.set_fontweight("bold" if prim else "normal")
    ax.set_xlabel("Difference-in-differences in Dice (MedSAM minus SAM ViT-B); > 0 = exposure advantage", fontsize=8)
    ax.tick_params(axis="x", labelsize=8)
    for sp in ("top", "right", "left"):
        ax.spines[sp].set_visible(False)
    ax.grid(axis="x", color="#d0d7de", lw=0.5)
    ax.set_title("EXP-018: MedSAM shows no detectable advantage on its Figshare development data\n"
                 "(bold = pre-specified primaries; grey = secondary, unadjusted)", fontsize=9, loc="left")
    fig.tight_layout()
    out = P(cfg)["res"] / "fig_exp018_forest.png"
    fig.savefig(out, bbox_inches="tight")
    print(f"wrote {out}", flush=True)


# ============================================================================ main
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", required=True)
    ap.add_argument("--step", required=True, choices=["sets", "g0", "probe", "infer", "analyse", "figure"])
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    cfg = load_config(a.config)
    save_config(cfg, a.config, a.step)
    {"sets": lambda: step_sets(cfg, a.workers), "g0": lambda: step_g0(cfg), "probe": lambda: step_probe(cfg),
     "infer": lambda: step_infer(cfg), "analyse": lambda: step_analyse(cfg),
     "figure": lambda: step_figure(cfg)}[a.step]()


if __name__ == "__main__":
    main()
