"""EXP-023 recompute: EXP-022 C2 (fold leakage) with the EXP-023 rater groups.

Runs eval_exp022.c2 twice, with GROUPS replaced by (1) the groups both raters
called "same" and (2) the upper bound (confirmed + disputed). Saved predictions
only, no retraining.

Usage: python scripts/exp023_recompute_c2.py <results_partA.json> <out.json>
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import eval_exp022 as e  # noqa: E402


def main() -> None:
    part_a = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    score = json.loads(Path("project-log/experiments/EXP-006-router/results.json").read_text(encoding="utf-8"))["score"]
    frames = {k: e.pe.load_fold_frames(k, e.RUNS, [score.split(":")[0]]) for k in range(5)}
    params = {k: e.pe.fit_params(frames[k]["val"], score) for k in range(5)}
    out = {}
    for name, key in (("confirmed", "confirmed_groups"), ("upper_bound", "upper_bound_groups")):
        e.GROUPS = [set(g) for g in part_a[key]]
        print("==", name, len(e.GROUPS), "groups")
        r = e.c2(params, frames, 2000)["primary"]
        out[name] = {"n_groups": len(e.GROUPS), **r}
    Path(sys.argv[2]).write_text(json.dumps(out, indent=1, default=float), encoding="utf-8")


if __name__ == "__main__":
    main()
