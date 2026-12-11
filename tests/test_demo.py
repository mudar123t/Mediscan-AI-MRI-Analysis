"""Demo logic: averaged prediction, conformal referral, mask-quality note, preprocessing (no models needed)."""

import cv2
import numpy as np
import pytest

from mediscan.data.figshare import normalize_intensity, to_uint8
from mediscan.demo import decide, overlay_mask, overlay_uncertainty, preprocess_upload, thresholds

PARAMS = {"score": "ens:disagree", "fill": 0.9, "tau1": 0.2, "temps": {"crop32": 1.0, "full": 1.0},
          "q": {"average@0.1": 0.6, "average@0.05": 0.9},
          "q_m1": {"0.1": [0.6, 0.6, 0.6], "0.05": [0.95, 0.5, 0.2]}}


def _rec(u, crop, full, area=100):
    r = {"ens:disagree": u, "pred_area": area}
    r.update({f"l_crop32_{c}": v for c, v in enumerate(crop)})
    r.update({f"l_full_{c}": v for c, v in enumerate(full)})
    return r


def test_prediction_averages_both_views():
    d = decide(_rec(0.2, [6, 0, 0], [0, 3, 0]), PARAMS, 0.1)
    assert np.allclose(d["probs"]["average"], 0.5 * (d["probs"]["crop32"] + d["probs"]["full"]))
    assert d["pred"] == 0 and d["confidence"] == pytest.approx(d["probs"]["average"][0])


def test_mask_quality_note_and_missing_u():
    assert decide(_rec(0.2, [5, 0, 0], [0, 5, 0]), PARAMS, 0.1)["used_crop"]
    assert "trusted" in decide(_rec(0.1, [5, 0, 0], [5, 0, 0]), PARAMS, 0.1)["reason_route"]
    d = decide(_rec(float("nan"), [5, 0, 0], [0, 5, 0], area=0), PARAMS, 0.1)  # empty mask -> fill (0.9) > tau1
    assert not d["used_crop"] and d["u"] == 0.9 and "no tumor region" in d["reason_route"]


@pytest.mark.parametrize("rule", ["M0", "M1"])
def test_conformal_referral_cases(rule):
    # at alpha 0.1 both rules have threshold 0.6 for every class, so they must agree
    single = decide(_rec(0.0, [8, 0, 0], [8, 0, 0]), PARAMS, 0.1, rule)          # p ~ 1 -> set {0}
    assert single["conformal_set"] == [0] and not single["refer"]
    ambiguous = decide(_rec(0.0, [3, 3, -5], [3, 3, -5]), PARAMS, 0.1, rule)    # two classes ~0.5 -> both in set
    assert len(ambiguous["conformal_set"]) == 2 and ambiguous["refer"]
    empty = decide(_rec(0.0, [1, 0.9, 0.8], [1, 0.9, 0.8]), PARAMS, 0.1, rule)  # all 1 - p > 0.6 -> empty set
    assert empty["conformal_set"] == [] and empty["refer"]


def test_per_class_thresholds_differ_from_standard():
    assert np.allclose(thresholds(PARAMS, 0.05, "M0"), 0.9)
    assert np.allclose(thresholds(PARAMS, 0.05, "M1"), [0.95, 0.5, 0.2])
    with pytest.raises(ValueError):
        thresholds(PARAMS, 0.05, "M9")
    # p ~ (0.08, 0.92, 0): M0 (q 0.9) excludes meningioma (1 - 0.08 > 0.9); M1 (q_men 0.95) includes it
    rec = _rec(0.0, [0, 2.44, -20], [0, 2.44, -20])
    assert decide(rec, PARAMS, 0.05, "M0")["conformal_set"] == [1]
    assert decide(rec, PARAMS, 0.05, "M1")["conformal_set"] == [0, 1]
    assert "per-class" in decide(rec, PARAMS, 0.05, "M1")["reason_refer"]


def test_per_class_answer_can_differ_from_top_probability():
    # p ~ (0.26, 0.02, 0.72), as in demo example row 185: M1 q (0.95, 0.5, 0.2) keeps only meningioma
    rec = _rec(0.0, [3.6, 1.0, 4.6], [3.6, 1.0, 4.6])
    d = decide(rec, PARAMS, 0.05, "M1")
    assert d["pred"] == 2 and d["conformal_set"] == [0] and d["answer"] == 0 and not d["refer"]
    assert "highest probability" in d["reason_refer"]
    assert decide(rec, PARAMS, 0.05, "M0")["answer"] in (None, 2)  # M0 never answers against the top class


def test_preprocess_matches_data_pipeline():
    rng = np.random.default_rng(0)
    raw = rng.integers(0, 4000, (512, 512)).astype(np.uint16)
    expected = to_uint8(cv2.resize(normalize_intensity(raw, 0.5, 99.5), (256, 256), interpolation=cv2.INTER_AREA))
    assert np.array_equal(preprocess_upload(raw), expected)
    rgb = np.repeat(rng.integers(0, 255, (300, 200, 1)).astype(np.uint8), 3, axis=2)
    assert preprocess_upload(rgb).shape == (256, 256)


@pytest.mark.parametrize("fn", [lambda x, m: overlay_mask(x, m), lambda x, m: overlay_uncertainty(x, m.astype(float))])
def test_overlays_are_rgb(fn):
    x = np.zeros((256, 256), np.uint8)
    m = np.zeros((256, 256), np.uint8)
    m[100:120, 100:120] = 1
    out = fn(x, m)
    assert out.shape == (256, 256, 3) and out.dtype == np.uint8
