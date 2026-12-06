"""Tests for the EXP-017 scan pieces: local zip reading, chunk scoring, query-set loaders, attribution."""

from __future__ import annotations

import sys
import zipfile
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from mediscan.dedup import pmcoa
from mediscan.dedup import querysets as Q
from mediscan.dedup import search as S

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import audit_exp017_querysets as A  # noqa: E402
import run_exp017_scan as R  # noqa: E402


def _jpg(seed: int, shape=(40, 50)) -> bytes:
    img = np.random.default_rng(seed).integers(0, 256, shape, dtype=np.uint8)
    return cv2.imencode(".jpg", img)[1].tobytes()


def test_read_chunk_from_local_zip(tmp_path: Path) -> None:
    zp = tmp_path / "images.zip"
    data = {f"PMC{i}_F1_{i}.jpg": _jpg(i) for i in range(7)}
    with zipfile.ZipFile(zp, "w") as z:
        for k, (n, b) in enumerate(data.items()):
            z.writestr(n, b, compress_type=zipfile.ZIP_DEFLATED if k % 2 else zipfile.ZIP_STORED)
    with zipfile.ZipFile(zp) as z:
        infos = z.infolist()
    idx = {"names": np.array([i.filename for i in infos]),
           "offsets": np.array([i.header_offset for i in infos], np.int64),
           "csize": np.array([i.compress_size for i in infos], np.int64),
           "ctype": np.array([i.compress_type for i in infos], np.int16)}
    rows = np.array([5, 0, 3])
    got = R.read_chunk(zp, idx, rows)
    assert got == [data[str(idx["names"][r])] for r in rows]


def test_units_of_handles_bad_and_panels() -> None:
    g, regs = R.units_of(b"not an image")
    assert g is None and regs == []
    img = np.full((200, 420), 255, np.uint8)
    img[:, :200] = np.random.default_rng(0).integers(0, 200, (200, 200))
    img[:, 220:] = np.random.default_rng(1).integers(0, 200, (200, 200))
    g, regs = R.units_of(cv2.imencode(".png", img)[1].tobytes())
    assert g.shape == (200, 420) and len(regs) == 2


def test_score_chunk_matches_pooled_scores() -> None:
    rng = np.random.default_rng(0)
    units = rng.normal(size=(23, 16)).astype(np.float32)
    units /= np.linalg.norm(units, axis=1, keepdims=True)
    owner = np.sort(rng.integers(0, 9, 23)).astype(np.int32)
    owner[0] = 0
    db8 = rng.normal(size=(8 * 6, 16)).astype(np.float32)
    db8 /= np.linalg.norm(db8, axis=1, keepdims=True)
    ref = S.pooled_scores(units, owner, 10, db8, "cpu")  # image 9 has no units (undecodable)
    import torch

    out = R.score_chunk(units, owner, 10, torch.from_numpy(db8), top_db=5, top_corpus=4, block=5)
    assert np.allclose(out["top_val"][:, 0], ref.max(1), atol=1e-5)
    assert np.array_equal(out["top_db"][:, 0], ref.argmax(1))
    assert np.allclose(out["col_val"][0], np.sort(ref, 0)[::-1][0], atol=1e-5)
    assert set(out["col_row"][:, 2]) == set(np.argsort(-ref[:, 2])[:4])


def test_loaders_on_folder_and_zip(tmp_path: Path) -> None:
    for split, cls in (("Training", "glioma"), ("Testing", "notumor")):
        (tmp_path / "nick" / split / cls).mkdir(parents=True)
        (tmp_path / "nick" / split / cls / "a.jpg").write_bytes(_jpg(1))
    nick = Q.load_nickparvar(tmp_path / "nick")
    assert [q.key for q in nick] == ["nickparvar:Testing/notumor/a.jpg", "nickparvar:Training/glioma/a.jpg"]
    assert nick[1].class_name == "glioma" and nick[0].gray().shape == (40, 50)
    zp = tmp_path / "b.zip"
    with zipfile.ZipFile(zp, "w") as z:
        z.writestr("brisc2025/classification_task/train/glioma/x.jpg", _jpg(2))
        z.writestr("brisc2025/segmentation_task/train/images/x.jpg", _jpg(3))
    b = Q.load_brisc(zp, "brisc2025/classification_task/")
    assert [q.key for q in b] == ["brisc:train/glioma/x.jpg"] and b[0].class_name == "glioma"


def _q(key: str) -> Q.QueryImage:
    s = key.split(":")[0]
    return Q.QueryImage(key, s, "glioma", b"")


def test_resolve_canonical_chain() -> None:
    sets = {"figshare": [_q("figshare:0"), _q("figshare:1")],
            "nickparvar": [_q("nickparvar:a"), _q("nickparvar:b"), _q("nickparvar:c")],
            "brisc": [_q("brisc:x"), _q("brisc:y"), _q("brisc:z")],
            "bdneuro": [_q("bdneuro:u")]}
    rows = [  # key, ref_set, ref_idx, class
        ("nickparvar:a", "figshare", 1, "strong"),
        ("nickparvar:b", "figshare", 0, "borderline"),
        ("nickparvar:c", "figshare", 0, "none"),
        ("brisc:x", "figshare", 0, "none"), ("brisc:x", "nickparvar", 0, "strong"),   # -> figshare:1 via a
        ("brisc:y", "figshare", 0, "none"), ("brisc:y", "nickparvar", 1, "strong"),   # -> excluded chain via b
        ("brisc:z", "figshare", 0, "none"), ("brisc:z", "nickparvar", 2, "none"),     # kept
        ("bdneuro:u", "nickparvar", 2, "strong"), ("bdneuro:u", "brisc", 2, "none"),  # -> nickparvar:c
    ]
    att = pd.DataFrame([{"key": k, "ref_set": r, "ref_idx": i, "class": c, "inliers": 0, "ncc": 0.0,
                         "overlap": 0.0, "model": "similarity"} for k, r, i, c in rows])
    res = A.resolve(att, sets).set_index("key")
    assert res.loc["nickparvar:a", "canonical"] == "figshare:1" and res.loc["nickparvar:a", "status"] == "copy"
    assert res.loc["nickparvar:b", "status"] == "excluded_borderline"
    assert res.loc["nickparvar:c", "status"] == "kept"
    assert res.loc["brisc:x", "canonical"] == "figshare:1"
    assert res.loc["brisc:y", "status"] == "excluded_chain"
    assert res.loc["brisc:z", "status"] == "kept"
    assert res.loc["bdneuro:u", "canonical"] == "nickparvar:c"
