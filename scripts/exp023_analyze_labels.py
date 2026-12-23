"""EXP-023 Part A analysis: inter-rater agreement, control accuracy, confirmed groups.

Usage: python scripts/exp023_analyze_labels.py <key.csv> <labels_a.csv> <labels_b.csv> <out.json>
"""
from __future__ import annotations

import json
import sys

import numpy as np
import pandas as pd

CATS = ["same person", "different people", "unsure"]


def cohen_kappa(a: np.ndarray, b: np.ndarray) -> float:
    """Unweighted Cohen's kappa over the label categories."""
    po = float(np.mean(a == b))
    pe = sum(float(np.mean(a == c)) * float(np.mean(b == c)) for c in CATS)
    return float("nan") if pe == 1 else (po - pe) / (1 - pe)


def kappa_ci(a: np.ndarray, b: np.ndarray, n_boot: int = 2000, seed: int = 0) -> list[float]:
    """Percentile bootstrap 95% CI over items."""
    rng = np.random.default_rng(seed)
    n = len(a)
    ks = []
    for _ in range(n_boot):
        i = rng.integers(0, n, n)
        k = cohen_kappa(a[i], b[i])
        if not np.isnan(k):
            ks.append(k)
    return [float(np.percentile(ks, 2.5)), float(np.percentile(ks, 97.5))]


def components(edges: list[tuple[str, str]]) -> list[list[str]]:
    """Connected components of an undirected graph given as edges."""
    parent: dict[str, str] = {}

    def find(x: str) -> str:
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for u, v in edges:
        parent[find(u)] = find(v)
    groups: dict[str, list[str]] = {}
    for x in parent:
        groups.setdefault(find(x), []).append(x)
    return sorted(sorted(g) for g in groups.values())


def main() -> None:
    key_p, la_p, lb_p, out_p = sys.argv[1:5]
    key = pd.read_csv(key_p)
    la, lb = pd.read_csv(la_p), pd.read_csv(lb_p)
    na = la_p.split("labels_")[-1].removesuffix(".csv")
    nb = lb_p.split("labels_")[-1].removesuffix(".csv")
    df = key.merge(la.rename(columns={"label": na}), on="item").merge(lb.rename(columns={"label": nb}), on="item")
    assert len(df) == len(key) == 61
    res: dict = {"raters": [na, nb], "n_items": len(df)}
    for name in (na, nb):
        d = df[df.kind == "control_different"]
        s = df[df.kind == "control_same"]
        p = df[df.kind == "pair"]
        res[name] = {
            "known_different_correct": int((d[name] == "different people").sum()), "known_different_n": len(d),
            "known_different_called_same": int((d[name] == "same person").sum()),
            "known_same_correct": int((s[name] == "same person").sum()), "known_same_n": len(s),
            "candidate_label_counts": p[name].value_counts().to_dict(),
        }
    a, b = df[na].to_numpy(), df[nb].to_numpy()
    pm = (df.kind == "pair").to_numpy()
    res["kappa_all"] = cohen_kappa(a, b)
    res["kappa_all_ci"] = kappa_ci(a, b)
    res["kappa_candidates"] = cohen_kappa(a[pm], b[pm])
    res["kappa_candidates_ci"] = kappa_ci(a[pm], b[pm])
    res["raw_agreement_all"] = float(np.mean(a == b))
    p = df[df.kind == "pair"].copy()
    both = p[(p[na] == "same person") & (p[nb] == "same person")]
    disputed = p[((p[na] == "same person") | (p[nb] == "same person")) & ~p.index.isin(both.index)]
    edge = lambda s: tuple(x.strip() for x in s.split("|"))
    res["confirmed_pairs"] = both[["item", "pid_pair", "in_exp016_g2", "in_second_search"]].to_dict("records")
    res["disputed_pairs"] = disputed[["item", "pid_pair", na, nb]].to_dict("records")
    res["confirmed_groups"] = components([edge(x) for x in both.pid_pair])
    res["upper_bound_groups"] = components([edge(x) for x in pd.concat([both, disputed]).pid_pair])
    res["per_item"] = df[["item", "kind", "pid_pair", na, nb]].to_dict("records")
    with open(out_p, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=1, default=str)
    print(json.dumps({k: v for k, v in res.items() if k not in ("per_item",)}, indent=1, default=str))


if __name__ == "__main__":
    main()
