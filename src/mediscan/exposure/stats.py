"""Statistics for EXP-018: subject clusters, cluster bootstrap of (difference-in-)differences, Holm.

Every estimand is built from per-image paired values (e.g. Dice_MedSAM - Dice_SAM on the same image and
prompt), so one resample of clusters serves both models (models paired). Groups (exposed, unexposed) are
resampled independently. Percentile CIs; two-sided p-values by CI inversion.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np

_MR = re.compile(r"^(MR\d+)[A-Z]?$")


def subject_of_pid(pid: str) -> str:
    """Figshare subject: PIDs with the same MR base (MR049453 / MR049453B) count as one (ADR-0014)."""
    return _MR.sub(r"\1", str(pid))


@dataclass
class Group:
    """Per-image values of one group with their cluster labels and optional strata (for post-stratification)."""

    values: np.ndarray
    clusters: np.ndarray
    strata: np.ndarray | None = None

    def __post_init__(self) -> None:
        self.values = np.asarray(self.values, dtype=np.float64)
        self.clusters = np.asarray(self.clusters)
        if self.strata is not None:
            self.strata = np.asarray(self.strata)
        ok = np.isfinite(self.values)
        if not ok.all():
            self.values, self.clusters = self.values[ok], self.clusters[ok]
            if self.strata is not None:
                self.strata = self.strata[ok]


def _cluster_table(g: Group, levels: list) -> tuple[np.ndarray, np.ndarray]:
    """Per-cluster sums and counts per stratum: (n_clusters, n_strata) each."""
    _, cl = np.unique(g.clusters, return_inverse=True)
    n_c = int(cl.max()) + 1 if cl.size else 0
    if g.strata is None or levels == [None]:  # no post-stratification: one stratum
        st = np.zeros(len(g.values), int)
    else:
        st = np.array([levels.index(s) for s in g.strata], int)
    sums = np.zeros((n_c, len(levels)))
    cnt = np.zeros((n_c, len(levels)))
    np.add.at(sums, (cl, st), g.values)
    np.add.at(cnt, (cl, st), 1.0)
    return sums, cnt


def _combine(sums: np.ndarray, cnt: np.ndarray, target: np.ndarray | None) -> np.ndarray:
    """Plain mean (``target`` None) or post-stratified mean sum_s target_s * mean_s over the last axis.

    A stratum missing from a resample is dropped and the remaining target shares are renormalised.
    """
    if target is None:
        return sums.sum(-1) / np.maximum(cnt.sum(-1), 1e-12)
    with np.errstate(invalid="ignore", divide="ignore"):
        m = sums / cnt
    w = np.where(cnt > 0, target, 0.0)
    return np.nansum(m * w, -1) / w.sum(-1)


def group_mean(g: Group, levels: list | None = None, target: np.ndarray | None = None) -> float:
    """Observed (post-stratified if ``target``) mean of a group."""
    lv = levels if levels is not None else [None]
    s, c = _cluster_table(g, lv)
    return float(_combine(s.sum(0), c.sum(0), target))


def boot_group_means(g: Group, n_boot: int, rng: np.random.Generator, levels: list | None = None,
                     target: np.ndarray | None = None) -> np.ndarray:
    """(n_boot,) means of cluster resamples of one group."""
    lv = levels if levels is not None else [None]
    s, c = _cluster_table(g, lv)
    idx = rng.integers(0, len(s), size=(n_boot, len(s)))
    return _combine(s[idx].sum(1), c[idx].sum(1), target)


def plane_target(strata_u: np.ndarray, levels: list) -> np.ndarray:
    """Shares of each stratum level in the reference (unexposed) group."""
    strata_u = np.asarray(strata_u)
    return np.array([(strata_u == lv).mean() for lv in levels])


def summarise(estimate: float, boots: np.ndarray, alpha: float = 0.05) -> dict[str, float]:
    """Estimate, percentile CI, bootstrap SE, MDE (2.8 SE: 80 % power, two-sided 5 %), CI-inversion p."""
    boots = boots[np.isfinite(boots)]
    lo, hi = np.percentile(boots, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    se = float(np.std(boots, ddof=1))
    p = min(1.0, 2.0 * min(float(np.mean(boots <= 0)), float(np.mean(boots >= 0))))
    return {"estimate": float(estimate), "ci_low": float(lo), "ci_high": float(hi), "se": se,
            "mde_80": 2.8 * se, "p_two_sided": p, "n_boot": int(boots.size)}


def did(exposed: Group, unexposed: Group, n_boot: int, rng: np.random.Generator,
        levels: list | None = None, poststratify: bool = False, alpha: float = 0.05) -> dict[str, float]:
    """mean(exposed) - mean(unexposed) of paired per-image values, independent cluster resampling per group.

    With ``poststratify`` the exposed mean is reweighted to the unexposed group's stratum shares (observed
    shares, held fixed). Group sizes (images, clusters) are added to the result.
    """
    target = plane_target(unexposed.strata, levels) if poststratify else None
    lv_x = levels if poststratify else None
    est = group_mean(exposed, lv_x, target) - group_mean(unexposed)
    bx = boot_group_means(exposed, n_boot, rng, lv_x, target)
    bu = boot_group_means(unexposed, n_boot, rng)
    out = summarise(est, bx - bu, alpha)
    out |= {"n_exposed": int(exposed.values.size), "n_unexposed": int(unexposed.values.size),
            "clusters_exposed": int(np.unique(exposed.clusters).size),
            "clusters_unexposed": int(np.unique(unexposed.clusters).size)}
    return out


def one_group(g: Group, n_boot: int, rng: np.random.Generator, alpha: float = 0.05) -> dict[str, float]:
    """Mean of paired per-image values in one group, with a cluster-bootstrap CI."""
    out = summarise(group_mean(g), boot_group_means(g, n_boot, rng), alpha)
    return out | {"n": int(g.values.size), "clusters": int(np.unique(g.clusters).size)}


def holm(pvals: dict[str, float]) -> dict[str, float]:
    """Holm-adjusted p-values (family-wise), monotone."""
    keys = sorted(pvals, key=lambda k: pvals[k])
    m = len(keys)
    out, run = {}, 0.0
    for i, k in enumerate(keys):
        run = max(run, min(1.0, (m - i) * pvals[k]))
        out[k] = run
    return out
