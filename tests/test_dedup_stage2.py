"""Tests for mediscan.dedup.stage2 (EXP-017 A3). CPU only, synthetic images."""

from __future__ import annotations

import numpy as np

from mediscan.dedup import stage2 as S2
from mediscan.dedup import transforms as T
from mediscan.dedup import verify as V
from test_dedup import brain_like

THR = {"corr64_min": 0.96, "m": 20, "nu": 0.85, "min_overlap": 0.40}


def _record(corpus: np.ndarray, db: np.ndarray) -> dict:
    prep = V.prepare_corpus(corpus)
    return S2.pair_record(prep, V.sift_features(prep), V.thumb64(corpus), V.make_db_entry(db), 0.75, 3.0)


def test_flipped_copy_passes_both_rules_and_reports_orientation():
    db = brain_like(1)
    rec = _record(T.dihedral(db, 4), db)
    ok, score = S2.decide_pair(rec, THR)
    assert ok and rec["corr"] > 0.99 and rec["corr_k"] == 4
    assert rec["flipped"] and rec["inliers"] >= 20 and score > 0.99


def test_unrelated_image_fails():
    rec = _record(brain_like(2), brain_like(3))
    assert not S2.decide_pair(rec, THR)[0]


def test_decide_pair_matches_frozen_rule_definition():
    base = {"corr": 0.5, "inliers": 25, "ncc": 0.9, "overlap": 0.5}
    assert S2.decide_pair(base, THR) == (True, 0.9)
    assert not S2.decide_pair({**base, "overlap": 0.39}, THR)[0]
    assert S2.decide_pair({**base, "corr": 0.97, "inliers": 0}, THR) == (True, 0.97)


def test_near_threshold():
    assert S2.near_threshold({"corr": 0.965, "inliers": 0, "ncc": -1, "overlap": 0}, THR)
    assert not S2.near_threshold({"corr": 0.99, "inliers": 0, "ncc": -1, "overlap": 0}, THR)
    assert S2.near_threshold({"corr": 0.3, "inliers": 21, "ncc": 0.99, "overlap": 0.9}, THR)
    assert not S2.near_threshold({"corr": 0.3, "inliers": 40, "ncc": 0.95, "overlap": 0.9}, THR)


def test_components_and_dup_edges():
    a, b = brain_like(4), brain_like(5)
    imgs = [a, T.dihedral(a, 1), b]
    th8 = np.stack([V.thumbs64_8(g) for g in imgs])
    e = S2.dup_edges(th8[:, 0], th8, 0.96)
    assert e.tolist() == [[0, 1]]
    lab = S2.components(3, e)
    assert lab[0] == lab[1] != lab[2]
