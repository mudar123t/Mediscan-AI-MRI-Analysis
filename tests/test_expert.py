"""Tests for the demo's expert reference lookup (synthetic data; no dataset needed)."""

import numpy as np

from mediscan.expert import ExpertLookup, dice, dihedral


def _db(n: int = 4, seed: int = 0):
    rng = np.random.default_rng(seed)
    images = rng.integers(0, 256, size=(n, 256, 256), dtype=np.uint8)
    masks = np.zeros((n, 256, 256), np.uint8)
    for i in range(n):
        masks[i, 40 + 10 * i:90 + 10 * i, 60:140] = 1  # an off-centre box, so orientation matters
    return ExpertLookup(images, masks, np.array([0, 1, 2, 0][:n]))


def test_dice():
    a = np.zeros((8, 8), np.uint8); a[:4] = 1
    b = np.zeros((8, 8), np.uint8); b[2:6] = 1
    assert dice(a, a) == 1.0
    assert dice(a, b) == 0.5
    assert dice(np.zeros_like(a), np.zeros_like(a)) == 1.0
    assert dice(a, np.zeros_like(a)) == 0.0


def test_dihedral_gives_eight_distinct_orientations():
    a = np.arange(9).reshape(3, 3)
    assert len({dihedral(a, k).tobytes() for k in range(8)}) == 8


def test_exact_match_without_copy_check():
    db = _db()
    ref = db.find(np.asarray(db.images[2]))
    assert ref is not None and ref.row == 2 and ref.label == 2 and ref.how == "exact"
    assert np.array_equal(ref.mask, db.masks[2])


def test_unknown_image_gives_nothing():
    db = _db()
    x = np.random.default_rng(9).integers(0, 256, size=(256, 256), dtype=np.uint8)
    assert db.find(x) is None
    assert db.find(x, matched_row=1) is None  # copy check said row 1, but the pixels do not line up


def test_mirrored_and_rotated_copy_gets_the_mask_turned_the_same_way():
    db = _db()
    for k in range(1, 8):
        x = dihedral(np.asarray(db.images[3]), k)
        assert db.find(x) is None                      # not an exact copy
        ref = db.find(x, matched_row=3)
        assert ref is not None and ref.row == 3
        assert np.array_equal(ref.mask, dihedral(np.asarray(db.masks[3]), k))


def test_lookup_from_exported_examples(tmp_path):
    import cv2

    db = _db(2)
    (tmp_path / "masks").mkdir()
    for i, (row, cls) in enumerate([(185, "meningioma"), (739, "glioma")]):
        name = f"fold3_row{row}_{cls}_crop.png"
        cv2.imwrite(str(tmp_path / name), np.asarray(db.images[i]))
        if i == 0:  # the second example has no mask and is skipped
            cv2.imwrite(str(tmp_path / "masks" / name), np.asarray(db.masks[i]) * 255)
    lk = ExpertLookup.from_examples(tmp_path, tmp_path / "masks")
    ref = lk.find(np.asarray(db.images[0]))
    assert ref is not None and ref.row == 185 and ref.label == 0 and np.array_equal(ref.mask, db.masks[0])
    assert lk.find(np.asarray(db.images[1])) is None
    flipped = lk.find(dihedral(np.asarray(db.images[0]), 4), matched_row=185)
    assert flipped is not None and flipped.row == 185
    assert ExpertLookup.from_examples(tmp_path, tmp_path / "none") is None
