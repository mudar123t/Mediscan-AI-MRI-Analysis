"""Training-data check helpers (no model or data needed)."""

from mediscan.dedup.lookup import best_verified, role_of

THR = {"corr64_min": 0.96, "m": 20, "nu": 0.85, "min_overlap": 0.4}


def test_role_of_matches_split_rule():
    # demo fold 3: test = fold 3, val = fold 4 ((k + 1) % 5), the rest is training data
    assert role_of(3, 3) == "test"
    assert role_of(4, 3) == "val"
    assert [role_of(f, 3) for f in (0, 1, 2)] == ["train"] * 3
    assert role_of(0, 4) == "val"  # wraps around


def _r(j, corr=0.0, inliers=0, ncc=-1.0, overlap=0.0):
    return {"j": j, "corr": corr, "inliers": inliers, "ncc": ncc, "overlap": overlap, "flipped": False}


def test_best_verified_uses_frozen_rule():
    assert best_verified([_r(0, corr=0.95), _r(1, inliers=19, ncc=0.99, overlap=0.9)], THR) is None
    best = best_verified([_r(0, corr=0.97), _r(1, inliers=40, ncc=0.99, overlap=0.5), _r(2, corr=0.5)], THR)
    assert best["j"] == 1 and best["score"] == 0.99
    assert best_verified([_r(0, inliers=40, ncc=0.99, overlap=0.3)], THR) is None  # overlap too small
