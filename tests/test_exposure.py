"""EXP-018 helpers: geometry (transform checks, warps, perturbations, prompts) and statistics."""

import math

import cv2

import numpy as np
import pytest

from mediscan.exposure import geometry as G
from mediscan.exposure import stats as ST


def _sim(angle_deg: float, scale: float, tx: float = 0.0, ty: float = 0.0) -> np.ndarray:
    a = math.radians(angle_deg)
    return np.array([[scale * math.cos(a), -scale * math.sin(a), tx], [scale * math.sin(a), scale * math.cos(a), ty]])


# ----------------------------------------------------------------------------- geometry
def test_similarity_params_recover_rotation_and_scale():
    p = G.similarity_params(_sim(1.5, 0.5, 3, -2))
    assert p.rotation_deg == pytest.approx(1.5) and p.scale == pytest.approx(0.5)
    assert (p.tx, p.ty) == (3, -2)


def test_near_identity_rule():
    hw = (512, 512)  # expected scale onto the 256 frame: 0.5
    assert G.near_identity(_sim(0.0, 0.5), False, hw)
    assert G.near_identity(_sim(-1.9, 0.52), False, hw)
    assert not G.near_identity(_sim(0.0, 0.5), True, hw)  # mirrored
    assert not G.near_identity(_sim(2.5, 0.5), False, hw)  # rotated
    assert not G.near_identity(_sim(0.0, 0.55), False, hw)  # scaled 10 % (a crop)
    assert not G.near_identity(None, False, hw)


def test_compose_prescale_equals_two_step_warp():
    M = _sim(0.0, 0.5, 4, 2)
    Mf = G.compose_prescale(M, 0.5)
    pt = np.array([100.0, 60.0, 1.0])
    assert np.allclose(Mf @ pt, M @ np.array([50.0, 30.0, 1.0]))


def test_warp_mask_identity_and_scale():
    m = np.zeros((512, 512), np.uint8)
    m[100:200, 300:400] = 1
    w = G.warp_mask(m, _sim(0.0, 0.5))
    assert w.shape == (256, 256) and set(np.unique(w)) <= {0, 1}
    assert np.array_equal(w, G.to_out(m))


def test_ncc_of_identical_and_inverted_images():
    rng = np.random.default_rng(0)
    a = rng.integers(0, 255, (64, 64)).astype(np.uint8)
    v = np.ones_like(a, bool)
    assert G.ncc(a, a, v) == pytest.approx(1.0)
    assert G.ncc(a, 255 - a, v) == pytest.approx(-1.0)
    assert G.ncc(a, a, np.zeros_like(v)) == -1.0


def test_binarise_brisc_style_mask():
    m = np.array([[0, 3, 7, 248, 255]], np.uint8)
    assert G.binarise(m).tolist() == [[0, 0, 0, 1, 1]]


def test_union_box_covers_both_masks():
    a = np.zeros((256, 256), np.uint8)
    b = np.zeros((256, 256), np.uint8)
    a[10:20, 10:20] = 1
    b[15:40, 5:12] = 1
    assert np.allclose(G.union_box(a, b), np.array([5, 10, 20, 40]) * 4)
    assert G.union_box(np.zeros_like(a), np.zeros_like(b)) is None


def test_outward_jitter_is_deterministic_outward_and_bounded():
    box = np.array([100, 200, 300, 260], np.float32)
    j1 = G.outward_jitter(box, [18, 1, 5])
    j2 = G.outward_jitter(box, [18, 1, 5])
    assert np.array_equal(j1, j2) and j1.shape == (8, 4)
    assert (j1[:, :2] <= box[:2]).all() and (j1[:, 2:] >= box[2:]).all()
    assert (np.abs(j1 - box) <= 20 + 1e-4).all()
    assert not np.array_equal(j1, G.outward_jitter(box, [18, 2, 5]))
    edge = G.outward_jitter(np.array([0, 0, 1024, 1024], np.float32), [18, 1, 0])
    assert edge.min() >= 0 and edge.max() <= 1024


def test_perturbations_move_image_and_mask_together():
    img = np.zeros((128, 128), np.uint8)
    m = np.zeros((128, 128), np.uint8)
    img[40:60, 10:30] = 200
    m[40:60, 10:30] = 1
    for kind in G.PERTURBATIONS:
        im, mk = G.perturb(img, m, kind)
        assert im.shape == img.shape and mk.shape == m.shape
        inside = im[mk > 0]
        assert inside.size > 0 and inside.mean() > 150  # the mask still covers the bright square
    im, mk = G.perturb(img, m, "hflip")
    assert np.array_equal(mk, m[:, ::-1])
    _, mk = G.perturb(img, m, "scale09")
    assert mk.sum() < m.sum()
    with pytest.raises(ValueError):
        G.perturb(img, m, "blur")


def test_pack_roundtrip():
    m = (np.random.default_rng(1).random((256, 256)) > 0.7).astype(np.uint8)
    b = G.pack(m)
    assert b.size == 8192 and np.array_equal(G.unpack(b), m)


# ----------------------------------------------------------------------------- statistics
def test_subject_of_pid_merges_mr_base():
    assert ST.subject_of_pid("MR049453B") == ST.subject_of_pid("MR049453") == "MR049453"
    assert ST.subject_of_pid("100360") == "100360"


def test_group_mean_plain_and_poststratified():
    g = ST.Group(np.array([1.0, 1.0, 0.0, np.nan]), np.array([0, 1, 2, 3]), np.array(["ax", "ax", "co", "co"]))
    assert g.values.size == 3  # NaN dropped
    assert ST.group_mean(g) == pytest.approx(2 / 3)
    assert ST.group_mean(g, ["ax", "co"], np.array([0.5, 0.5])) == pytest.approx(0.5)


def test_did_finds_a_planted_effect_and_not_a_null():
    rng = np.random.default_rng(0)
    n = 300
    cl_x, cl_u = np.repeat(np.arange(100), 3), np.repeat(np.arange(100), 3)
    sx, su = np.array(["ax"] * n), np.array(["ax"] * n)
    x = ST.Group(0.05 + 0.02 * rng.standard_normal(n), cl_x, sx)
    u = ST.Group(0.00 + 0.02 * rng.standard_normal(n), cl_u, su)
    r = ST.did(x, u, 500, np.random.default_rng(1), ["ax"], True)
    assert r["ci_low"] > 0 and r["p_two_sided"] < 0.01 and r["estimate"] == pytest.approx(0.05, abs=0.01)
    assert r["clusters_exposed"] == 100 and r["mde_80"] == pytest.approx(2.8 * r["se"])
    u2 = ST.Group(0.05 + 0.02 * rng.standard_normal(n), cl_u, su)
    r0 = ST.did(x, u2, 500, np.random.default_rng(2), ["ax"], True)
    assert r0["ci_low"] < 0 < r0["ci_high"]


def test_poststratification_removes_a_plane_imbalance():
    # value depends only on plane; X is 90 % ax, U is 50 % ax -> raw DiD != 0, post-stratified DiD = 0
    xs = np.array(["ax"] * 90 + ["co"] * 10)
    us = np.array(["ax"] * 50 + ["co"] * 50)
    val = {"ax": 1.0, "co": 0.0}
    x = ST.Group(np.array([val[s] for s in xs]), np.arange(100), xs)
    u = ST.Group(np.array([val[s] for s in us]), np.arange(100), us)
    assert ST.did(x, u, 200, np.random.default_rng(0))["estimate"] == pytest.approx(0.4)
    assert ST.did(x, u, 200, np.random.default_rng(0), ["ax", "co"], True)["estimate"] == pytest.approx(0.0)


def test_cluster_bootstrap_is_wider_than_image_bootstrap_for_clustered_data():
    rng = np.random.default_rng(3)
    cl = np.repeat(np.arange(20), 15)
    v = np.repeat(rng.standard_normal(20), 15) + 0.01 * rng.standard_normal(300)
    se_cluster = ST.one_group(ST.Group(v, cl), 500, np.random.default_rng(0))["se"]
    se_image = ST.one_group(ST.Group(v, np.arange(300)), 500, np.random.default_rng(0))["se"]
    assert se_cluster > 2 * se_image


def test_holm():
    adj = ST.holm({"a": 0.01, "b": 0.04, "c": 0.03})
    assert adj["a"] == pytest.approx(0.03) and adj["c"] == pytest.approx(0.06) and adj["b"] == pytest.approx(0.06)
    assert ST.holm({"a": 0.5, "b": 0.6}) == {"a": 1.0, "b": 1.0}


def test_overlay_tile_shape():
    import importlib.util
    from pathlib import Path

    spec = importlib.util.spec_from_file_location("run_exp018", Path(__file__).parents[1] / "scripts" / "run_exp018.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    a = np.zeros((256, 256), np.uint8)
    m = np.zeros((256, 256), np.uint8)
    m[50:80, 50:80] = 1
    t = mod.overlay_tile(a, a, m, m, "x")
    assert t.shape == (256, 512, 3) and t.dtype == np.uint8
    assert mod.plane_of("brisc2025_train_01148_me_co_t1.jpg") == "co"
    cfg = {"paths": {"brisc_cls_prefix": "b/classification_task/", "brisc_seg_prefix": "b/segmentation_task/"}}
    assert mod.seg_members("b/classification_task/train/meningioma/x_me_ax_t1.jpg", cfg) == (
        "b/segmentation_task/train/images/x_me_ax_t1.jpg", "b/segmentation_task/train/masks/x_me_ax_t1.png")


def test_unmirror_matrix_maps_mirrored_back_source_into_the_unmirrored_frame():
    M = _sim(0.7, 0.5, 3.0, -1.0)
    W = 512
    Mu = G.unmirror_matrix(M, W)
    for xu, y in ((0.0, 0.0), (100.0, 40.0), (511.0, 300.0)):
        xm, ym = M @ np.array([W - 1 - xu, y, 1.0])  # mirrored source -> mirrored frame
        assert np.allclose(Mu @ np.array([xu, y, 1.0]), [255.0 - xm, ym])
    p = G.similarity_params(Mu)  # still a proper similarity with the same scale and opposite rotation
    assert p.scale == pytest.approx(0.5) and p.rotation_deg == pytest.approx(-0.7)
    # image check: a mirrored, 2x upscaled copy warps back onto the original
    rng = np.random.default_rng(0)
    a = cv2.GaussianBlur(rng.integers(0, 255, (256, 256)).astype(np.uint8), (9, 9), 3)
    b = np.ascontiguousarray(np.fliplr(cv2.resize(a, (512, 512), interpolation=cv2.INTER_LINEAR)))
    # local_verify would return M: b -> fliplr(a) frame, here a pure 512 -> 256 pixel-centre scale
    Mb = np.array([[0.5, 0.0, -0.25], [0.0, 0.5, -0.25]])
    w, v = G.warp_image(np.ascontiguousarray(np.fliplr(b)), G.unmirror_matrix(Mb, 512))
    assert G.ncc(a, w, v) > 0.98
    assert np.allclose(G.unmirror_matrix(Mb, 512), Mb)  # a centred pure scale commutes with the mirror
