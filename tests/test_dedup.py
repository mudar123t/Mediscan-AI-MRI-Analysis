"""Tests for mediscan.dedup (EXP-016 copy detector). CPU only, synthetic images."""

from __future__ import annotations

import io
import zipfile

import cv2
import numpy as np
import pytest

from mediscan.dedup import baselines as B
from mediscan.dedup import embed as E
from mediscan.dedup import metrics as M
from mediscan.dedup import panels, pmcoa
from mediscan.dedup import search as S
from mediscan.dedup import transforms as T
from mediscan.dedup import verify as V


def brain_like(seed: int, size: int = 256) -> np.ndarray:
    """A textured synthetic 'slice': smoothed noise inside an ellipse on black."""
    rng = np.random.default_rng(seed)
    x = cv2.GaussianBlur(rng.random((size, size)).astype(np.float32), (0, 0), 3)
    x = (x - x.min()) / (x.max() - x.min())
    yy, xx = np.mgrid[:size, :size]
    ell = ((yy - size / 2) / (size * 0.42)) ** 2 + ((xx - size / 2) / (size * 0.35)) ** 2 <= 1
    blob = ((yy - size * 0.4) ** 2 + (xx - size * 0.6) ** 2) < (size * 0.08) ** 2
    img = (x * 180 + 40) * ell + 60 * blob
    return np.clip(img, 0, 255).astype(np.uint8)


# ----------------------------------------------------------------------------- transforms
def test_dihedral_group_inverses_and_distinct() -> None:
    a = np.arange(12).reshape(3, 4)
    outs = [T.dihedral(a, k) for k in range(8)]
    assert len({o.tobytes() + bytes(o.shape) for o in outs}) == 8
    for k in range(8):
        assert np.array_equal(T.dihedral(T.dihedral(a, k), T.dihedral_inverse(k)), a)


def test_renderings() -> None:
    img = np.linspace(-100, 900, 64 * 64).reshape(64, 64)
    mm = T.minmax_u8(img)
    assert mm.min() == 0 and mm.max() == 255
    pc = T.percentile_u8(img, 1, 99)
    assert pc.dtype == np.uint8 and (pc == 0).mean() > 0.005
    assert np.array_equal(T.gamma_u8(mm, 1.0), mm)


@pytest.mark.parametrize("fam,level", [("F1", None), ("F2", 3), ("F3", 0.7), ("F4", 128), ("F5", None),
                                       ("F6", "g1.6"), ("F6", "win"), ("F7", None), ("F8", None), ("F9", None)])
def test_make_copy_decodes(fam: str, level) -> None:
    rng = np.random.default_rng(0)
    src = brain_like(1, 512)
    fillers = [brain_like(i, 200) for i in (2, 3, 4)]
    data, p = T.make_copy(fam, src, rng, level=level, fillers=fillers)
    img = T.decode_image(data)
    assert p["family"] == fam
    if fam == "F3":
        assert T.to_gray(img).shape == (179, 179)
    if fam == "F4":
        assert min(img.shape[:2]) == 128
    if fam == "F8":
        assert 450 <= img.shape[1] <= 700
    if fam == "F9":
        assert min(img.shape[:2]) == 224


def test_overlay_area_limit() -> None:
    rng = np.random.default_rng(5)
    for s in range(20):
        _, p = T.overlay(brain_like(s), rng)
        assert p["changed_frac"] <= 0.10


# ----------------------------------------------------------------------------- panels
def test_gutter_split_finds_tiles() -> None:
    rng = np.random.default_rng(0)
    tile = brain_like(7, 200)
    canvas, lay = T.panel(tile, [brain_like(i, 200) for i in (8, 9, 10)], rng)
    gray = T.to_gray(canvas)
    regs = panels.gutter_regions(gray)
    rows, cols = map(int, lay["grid"].split("x"))
    assert len(regs) == rows * cols
    assert panels.needs_split(*gray.shape)
    assert not panels.needs_split(224, 198)


# ----------------------------------------------------------------------------- pmcoa byte parsing
def test_parse_local_entry_roundtrip() -> None:
    buf = io.BytesIO()
    payload = b"\xff\xd8" + bytes(range(256)) * 20
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as z:
        z.writestr("a/PMC1_Fig1_1.jpg", payload)
    raw = buf.getvalue()
    info = zipfile.ZipFile(io.BytesIO(raw)).infolist()[0]

    def read(off: int, length: int) -> bytes:
        return raw[off:off + length]

    out = pmcoa.fetch_entry(read, info.header_offset, len(info.filename), info.compress_size, info.compress_type,
                            slack=0)
    assert out == payload
    short = pmcoa.parse_local_entry(raw[info.header_offset:info.header_offset + 10], info.compress_size, 8)
    assert short == 30


def test_blob_store(tmp_path) -> None:
    blobs = [b"abc", b"", b"\x00\x01"]
    pmcoa.save_blobs(tmp_path / "x.npz", blobs)
    assert pmcoa.load_blobs(tmp_path / "x.npz") == blobs


# ----------------------------------------------------------------------------- embed helpers
def test_target_shape_rounds_and_caps() -> None:
    spec = E.SPECS["dinov2_s14"]
    assert E.target_shape(224, 224, spec) == (224, 224)
    h, w = E.target_shape(100, 250, spec)
    assert h == 224 and w % 14 == 0
    h, w = E.target_shape(1000, 100, spec)
    assert w == 224 and h <= 224 * 3 and h % 14 == 0


def test_whitener_identity_like() -> None:
    rng = np.random.default_rng(0)
    x = rng.normal(size=(2000, 16)) * np.linspace(0.1, 5, 16)
    w = E.Whitener.fit(x, floor_frac=0.0)
    y = (x - w.mean) @ w.proj
    assert np.allclose(np.cov(y, rowvar=False), np.eye(16), atol=0.05)
    assert np.allclose(np.linalg.norm(w(x.astype(np.float32)), axis=1), 1, atol=1e-4)


# ----------------------------------------------------------------------------- search
def test_pooled_scores_and_rules() -> None:
    rng = np.random.default_rng(0)
    db = E.l2n(rng.normal(size=(5 * 8, 8)).astype(np.float32))
    units = np.vstack([db[8 * 2 + 3], db[8 * 4], rng.normal(size=8), rng.normal(size=8)]).astype(np.float32)
    units = E.l2n(units)
    owner = np.array([0, 1, 1, 2])
    Sm = S.pooled_scores(units, owner, 3, db, device="cpu")
    assert Sm.shape == (3, 5)
    assert np.isclose(Sm[0, 2], 1, atol=1e-5) and np.isclose(Sm[1, 4], 1, atol=1e-5)
    r1 = S.threshold_candidates(Sm, 0.99, top=2)
    assert set(r1) == {0, 1} and r1[0][0] == 2
    r2 = S.topk_per_db(Sm, k=1)
    assert sum(map(len, r2.values())) == 5
    merged = S.merge_pairs(r1, r2)
    assert set(merged[0]) >= set(r1[0])
    assert S.tau_for_rate(np.arange(100, dtype=float), 0.01) == 99.0


# ----------------------------------------------------------------------------- verify
def test_global_corr_finds_dihedral_copy() -> None:
    src = brain_like(3)
    db = V.make_db_entry(src)
    copy = T.dihedral(src, 6)
    assert V.global_corr(V.thumb64(copy), db.thumbs8) > 0.99
    other = brain_like(4)
    assert V.global_corr(V.thumb64(other), db.thumbs8) < 0.96


@pytest.mark.parametrize("edit", ["crop", "rot_flip", "panel"])
def test_local_verify_accepts_edits_rejects_other(edit: str) -> None:
    rng = np.random.default_rng(1)
    src = brain_like(11)
    db = V.make_db_entry(src)
    if edit == "crop":
        q = T.crop_keep(src, 0.75, rng)
    elif edit == "rot_flip":
        q = T.dihedral(src, 5)
    else:
        q = T.to_gray(T.panel(src, [brain_like(i, 180) for i in (12, 13, 14)], rng)[0])
    q = V.prepare_corpus(q)
    r = V.local_verify(q, V.sift_features(q), db)
    assert V.local_pass(r, m=12, nu=0.9), r
    o = V.prepare_corpus(brain_like(20))
    ro = V.local_verify(o, V.sift_features(o), db)
    assert not V.local_pass(ro, m=12, nu=0.9), ro


# ----------------------------------------------------------------------------- baselines and metrics
def test_hash_screens_flip_awareness() -> None:
    db = [brain_like(s) for s in range(5)]
    corpus = [db[1].copy(), np.ascontiguousarray(np.fliplr(db[2])), brain_like(99)]
    f = B.hash_screens(corpus, db)
    assert f["B1"][0] and f["B2"][0] and f["B3"][0]
    assert not f["B2"][1] and f["B3"][1]
    assert not f["B3"][2]


def test_wilson_and_mcnemar() -> None:
    lo, hi = M.wilson(0, 520)
    assert lo == 0 and 0.007 < hi < 0.0075
    assert M.mcnemar_exact(0, 0) == 1.0
    assert M.mcnemar_exact(10, 0) < 0.01


def test_affine_verify_catches_stretched_copy() -> None:
    src = brain_like(21)
    db = V.make_db_entry(src)
    stretched = cv2.resize(src, (256, 180), interpolation=cv2.INTER_AREA)  # squash one axis by 30 %
    q = V.prepare_corpus(stretched)
    r = V.local_verify(q, V.sift_features(q), db, affine=True)
    assert V.local_pass(r, m=12, nu=0.9), r
    assert r.M is not None and r.M.shape == (2, 3)
