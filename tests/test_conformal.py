"""Tests for mediscan.conformal (EXP-020)."""

from __future__ import annotations

import numpy as np

from mediscan import conformal as C
from mediscan.router import conformal_threshold


def _cal(n: int = 600, seed: int = 0):
    rng = np.random.default_rng(seed)
    logits = rng.normal(size=(n, 3)) + 2 * np.eye(3)[rng.integers(0, 3, n)]
    p = np.exp(logits) / np.exp(logits).sum(1, keepdims=True)
    y = rng.integers(0, 3, n)
    u = rng.random(n)
    pids = rng.integers(0, 40, n)
    return p, y, u, pids


def test_unweighted_is_exact_order_statistic() -> None:
    p, y, _, _ = _cal()
    s = np.sort(C.lac_scores(p, y))
    n = len(s)
    for a in (0.1, 0.05):
        k = int(np.ceil((n + 1) * (1 - a)))
        q = C.weighted_threshold(s, a)
        assert q == s[k - 1]
        assert conformal_threshold(p, y, a) >= q  # the older helper is at most one order statistic higher


def test_threshold_infinite_when_too_few_points() -> None:
    assert C.weighted_threshold(np.array([0.1, 0.2, 0.3]), 0.05) == float("inf")


def test_patient_weights_sum_to_one_per_patient() -> None:
    pids = np.array([1, 1, 1, 2, 3, 3])
    w = C.patient_weights(pids)
    assert np.allclose([w[pids == k].sum() for k in (1, 2, 3)], 1)


def test_marginal_and_class_conditional_coverage_exchangeable() -> None:
    p, y, u, pids = _cal(4000, 1)
    cal, te = slice(0, 2000), slice(2000, 4000)
    for m in C.METHODS:
        mod = C.fit(m, p[cal], y[cal], u[cal], pids[cal], 0.1)
        sets = C.predict_sets(mod, p[te], u[te])
        cov = sets[np.arange(2000), y[te]]
        assert cov.mean() >= 0.87, m
        if m in ("M1", "M3"):
            assert min(cov[y[te] == k].mean() for k in range(3)) >= 0.86, m


def test_bins_and_sets_shapes() -> None:
    p, y, u, pids = _cal()
    cuts = C.tertile_cuts(u)
    assert set(np.unique(C.bin_of(u, cuts))) == {0, 1, 2}
    for m in C.METHODS:
        assert C.predict_sets(C.fit(m, p, y, u, pids, 0.1), p, u).shape == p.shape
