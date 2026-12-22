"""EXP-024 image-level splits: matched to cvind fold sizes and class counts, rows partitioned."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from mediscan.data.splits import LeakageError, assert_patient_disjoint, assert_row_partition

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from make_image_splits import image_folds, splits_from_folds  # noqa: E402


def toy_meta(n_pat: int = 25, per: int = 6) -> pd.DataFrame:
    rng = np.random.default_rng(0)
    rows = []
    for p in range(n_pat):
        c = p % 3
        for _ in range(per):
            rows.append({"pid": f"p{p}", "class_index": c, "fold": p % 5})
    m = pd.DataFrame(rows)
    return m.sample(frac=1, random_state=int(rng.integers(100))).reset_index(drop=True)


def test_image_folds_match_counts_and_partition() -> None:
    m = toy_meta()
    f = image_folds(m, seed=1)
    pd.testing.assert_frame_equal(pd.crosstab(f, m.class_index), pd.crosstab(m.fold.to_numpy(), m.class_index))
    for sp in splits_from_folds(f):
        assert_row_partition(m, sp)
        assert sp.val_fold == (sp.test_fold + 1) % 5


def test_image_folds_break_patient_disjointness_and_depend_on_seed() -> None:
    m = toy_meta()
    f1, f2 = image_folds(m, 1), image_folds(m, 2)
    assert not np.array_equal(f1, f2)
    with pytest.raises(LeakageError):
        assert_patient_disjoint(m, splits_from_folds(f1)[0])
