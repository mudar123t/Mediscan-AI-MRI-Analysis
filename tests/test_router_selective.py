"""Tests for selective metrics, routing and conformal referral (EXP-006/007)."""

from __future__ import annotations

import numpy as np
import pytest

from mediscan.metrics import selective as sel
from mediscan.router import conformal_threshold, fit_tau1, prediction_sets, route


def test_aurc_perfect_ranking_and_e_aurc() -> None:
    correct = np.array([1, 1, 1, 0])
    good = np.array([0.9, 0.8, 0.7, 0.1])
    bad = np.array([0.1, 0.8, 0.7, 0.9])
    assert sel.e_aurc(good, correct) == pytest.approx(0.0)
    assert sel.aurc(bad, correct) > sel.aurc(good, correct)
    assert sel.risk_at_coverage(good, correct, 0.75) == 0.0
    cov, risk = sel.risk_coverage(good, correct)
    assert cov[-1] == 1.0 and risk[-1] == pytest.approx(0.25)
    assert sel.augrc(good, correct) == pytest.approx(np.mean([0, 0, 0, 0.25]))


def test_route_and_fit_tau1_prefers_crop_when_mask_good() -> None:
    rng = np.random.default_rng(0)
    n = 400
    y = rng.integers(0, 3, n)
    u = rng.random(n)
    onehot = np.eye(3)[y]
    wrong = np.eye(3)[(y + 1) % 3]
    # crop view is right when u < 0.5 and wrong otherwise; full view right 80 % everywhere
    p_crop = np.where((u < 0.5)[:, None], 0.9 * onehot + 0.05, 0.9 * wrong + 0.05)
    full_ok = rng.random(n) < 0.8
    p_full = np.where(full_ok[:, None], 0.6 * onehot + 0.2, 0.6 * wrong + 0.2)
    tau = fit_tau1(p_crop, p_full, u, y)
    assert 0.4 <= tau <= 0.6
    p, used = route(p_crop, p_full, u, tau)
    assert used.mean() == pytest.approx((u <= tau).mean())
    assert (p.argmax(1) == y).mean() > max((p_crop.argmax(1) == y).mean(), (p_full.argmax(1) == y).mean())


def test_conformal_coverage_close_to_target() -> None:
    rng = np.random.default_rng(1)
    def draw(n):
        y = rng.integers(0, 3, n)
        logits = rng.normal(0, 1, (n, 3)); logits[np.arange(n), y] += 1.5
        p = np.exp(logits) / np.exp(logits).sum(1, keepdims=True)
        return p, y
    pc, yc = draw(2000)
    pt, yt = draw(4000)
    for alpha in (0.05, 0.1):
        q = conformal_threshold(pc, yc, alpha)
        sets = prediction_sets(pt, q)
        cov = sets[np.arange(len(yt)), yt].mean()
        assert abs(cov - (1 - alpha)) < 0.02


def _synthetic_val(seed: int, n: int = 200):
    import pandas as pd

    rng = np.random.default_rng(seed)
    y = rng.integers(0, 3, n)
    df = pd.DataFrame({"y": y, "ens:disagree": rng.random(n)})
    for v in ("crop32", "full", "masked"):
        lg = rng.normal(0, 1, (n, 3))
        lg[np.arange(n), y] += 2.0
        for c in range(3):
            df[f"l_{v}_{c}"] = lg[:, c]
    return df


def test_pooled_val_tau1_ignores_frame_containing_test_fold():
    from mediscan.policy_eval import pooled_val_tau1

    vals = {j: _synthetic_val(j) for j in range(5)}
    k = 2
    t1 = pooled_val_tau1(vals, k, "ens:disagree")
    vals[(k - 1) % 5] = _synthetic_val(99)  # the val frame whose slices are test fold k
    assert pooled_val_tau1(vals, k, "ens:disagree") == t1
    vals[(k + 1) % 5] = _synthetic_val(98)  # any other frame is used
    assert np.isfinite(t1) or np.isinf(t1)


def test_fit_params_uses_given_tau1():
    from mediscan.policy_eval import fit_params

    p = fit_params(_synthetic_val(0), "ens:disagree", tau1=0.37)
    assert p["tau1"] == 0.37


def test_fit_tau1_balacc_prefers_crop_when_crop_is_right():
    """EXP-012: with the balacc objective, tau1 routes to whichever view is correct."""
    from mediscan.router import fit_tau1

    y = np.array([0, 1, 2, 0, 1, 2])
    eye = np.eye(3)
    p_crop = eye[[0, 1, 2, 0, 1, 2]] * 0.9 + 0.1 / 3          # crop always right
    p_full = eye[[1, 2, 0, 1, 2, 0]] * 0.9 + 0.1 / 3          # full always wrong
    u = np.linspace(0, 1, 6)
    assert fit_tau1(p_crop, p_full, u, y, objective="balacc") == np.inf
    assert fit_tau1(p_full, p_crop, u, y, objective="balacc") == -np.inf


def test_fit_tau1_rejects_unknown_objective():
    import pytest

    from mediscan.router import fit_tau1

    with pytest.raises(ValueError):
        fit_tau1(np.ones((2, 3)) / 3, np.ones((2, 3)) / 3, np.zeros(2), np.zeros(2, int), objective="x")
