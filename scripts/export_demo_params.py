"""Export the demo's policy parameters and example slices for one fold.

Parameters (temperatures, tau1, fill value, conformal thresholds) are fitted on the fold's
**val** frame with ``policy_eval.fit_params`` and the EXP-006 frozen score, exactly as in
EXP-006, and checked against the tau1 stored in EXP-006 ``results.json``.
Per-class (M1, class-conditional) conformal thresholds of the averaged system are refitted on
the same val frame with ``mediscan.conformal.fit`` and checked against the per-fold thresholds
stored in EXP-020 ``results.json`` (ADR-0013: M1 at alpha 0.05 is the recommended variant).
Examples: a few test-fold slices (never seen by that fold's models), chosen by fixed rules
from EXP-006 ``test_routed.csv``: per class the first correctly classified slice routed to
the crop; the first slice routed to the full image; the first referred slice (alpha 0.1).

Usage:
    .venv/Scripts/python scripts/export_demo_params.py --config configs/demo.yaml
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from mediscan import conformal as C
from mediscan import policy_eval as pe
from mediscan.metrics.cls import softmax
from mediscan.demo import CLASS_NAMES
from mediscan.utils.repro import load_config


def m1_thresholds(va: pd.DataFrame, p: dict, k: int, exp020: Path) -> dict[str, list[float]]:
    """Per-class thresholds of the averaged system, refitted on val and checked against EXP-020."""
    y = va.y.to_numpy()
    probs = {v: softmax(pe.logits(va, v) / p["temps"][v]) for v in ("crop32", "full")}
    p_avg = pe.average_probs(probs)
    u = va[p["score"]].fillna(p["fill"]).to_numpy()
    stored = json.loads(exp020.read_text(encoding="utf-8"))["thresholds"]
    out = {}
    for alpha in (0.1, 0.05):
        fit = C.fit("M1", p_avg, y, u, va.row.to_numpy(), alpha)
        q = [float(fit["q"][c]) for c in range(3)]
        ref = stored[f"fold{k}|main|average|a{alpha}|M1"]
        ref = [float(ref[str(c)]) for c in range(3)]
        if not all(math.isclose(a, b, rel_tol=1e-6) for a, b in zip(q, ref)):
            raise SystemExit(f"M1 thresholds at alpha {alpha} differ from EXP-020: {q} vs {ref}")
        out[str(alpha)] = q
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", required=True)
    args = ap.parse_args()
    cfg = load_config(args.config)
    k = int(cfg["fold"])
    exp006 = json.loads(Path(cfg["exp006_results"]).read_text(encoding="utf-8"))
    score = exp006["score"]
    frames = pe.load_fold_frames(k, Path("runs"), [score.split(":")[0]])
    p = pe.fit_params(frames["val"], score)
    stored = float(exp006["fitted_per_fold"][str(k)]["tau1"])
    if not (p["tau1"] == stored or math.isclose(p["tau1"], stored, rel_tol=1e-9)):
        raise SystemExit(f"tau1 {p['tau1']} differs from EXP-006 {stored}")
    q_m1 = m1_thresholds(frames["val"], p, k, Path(cfg["exp020_results"]))
    out = {"fold": k, "score": score, "fill": p["fill"], "tau1": p["tau1"],
           "temps": {v: float(t) for v, t in p["temps"].items()}, "q": {kk: float(v) for kk, v in p["q"].items()},
           "q_m1": q_m1,
           "frac_crop_val": p["frac_crop_val"], "class_names": list(CLASS_NAMES),
           "ensemble_runs": cfg["ensemble_runs"], "source": "EXP-006 frozen protocol, fitted on val fold "
           f"{(k + 1) % 5} by scripts/export_demo_params.py"}
    Path(cfg["params_out"]).write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(f"params -> {cfg['params_out']}: tau1 {p['tau1']:.4f}, temps {out['temps']}, val crop share {p['frac_crop_val']:.2f}")

    te = pd.read_csv(cfg["routed_csv"])
    te = te[te.fold == k].sort_values("row")
    picks: list[tuple[int, str]] = []
    for c, name in enumerate(CLASS_NAMES):
        r = te[(te.y == c) & te.used_crop & (te.pred_router == te.y)].row
        if len(r):
            picks.append((int(r.iloc[0]), f"{name}_crop"))
    r = te[~te.used_crop].row
    if len(r):
        picks.append((int(r.iloc[0]), f"{CLASS_NAMES[int(te.loc[te.row == r.iloc[0], 'y'].iloc[0])]}_full"))
    r = te[te["cp0.1_router_size"] != 1].row
    if len(r):
        picks.append((int(r.iloc[0]), f"{CLASS_NAMES[int(te.loc[te.row == r.iloc[0], 'y'].iloc[0])]}_referred"))
    images = np.load("data/processed/figshare_256/images.npy", mmap_mode="r")
    ex = Path(cfg["examples_dir"])
    ex.mkdir(parents=True, exist_ok=True)
    masks = np.load("data/processed/figshare_256/masks.npy", mmap_mode="r")
    mdir = Path(cfg["expert"]["example_masks"])  # expert masks of the examples (0/255), for the released zip
    mdir.mkdir(parents=True, exist_ok=True)
    for row, tag in picks:
        cv2.imwrite(str(ex / f"fold{k}_row{row}_{tag}.png"), np.asarray(images[row]))
        cv2.imwrite(str(mdir / f"fold{k}_row{row}_{tag}.png"), (np.asarray(masks[row]) > 0).astype(np.uint8) * 255)
    print(f"{len(picks)} examples (+ expert masks) -> {ex}: {[t for _, t in picks]}")


if __name__ == "__main__":
    main()
