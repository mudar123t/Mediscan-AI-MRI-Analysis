"""Training-data check for one image: is it (an edited copy of) a Figshare slice? (demo, Track A).

Applies the frozen copy detector of EXP-016/017 to a single query image against the 3,064 Figshare
slices only: stage 1 = whitened DINOv2 ViT-S/14 cosine (whole image plus gutter regions, 8 orientations
of each database slice), top ``top_db`` slices above ``tau1``; stage 2 = the frozen pixel rule
(64 x 64 dihedral correlation, or similarity-SIFT + NCC). Nothing is refitted; the database embeddings,
thumbnails and thresholds are the files written by EXP-016/017.

The answer is reported relative to one cross-validation fold: a matched slice is in that fold's
``test`` part (never seen by its models), its ``val`` part (used for calibration only) or ``train``.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROLE_TEXT = {"test": "held-out test slice", "val": "calibration slice", "train": "training slice"}


def role_of(fold: int, test_fold: int, n_folds: int = 5) -> str:
    """Role of a slice of cross-validation ``fold`` for the models of ``test_fold`` (val = next fold)."""
    if fold == test_fold:
        return "test"
    if fold == (test_fold + 1) % n_folds:
        return "val"
    return "train"


def best_verified(records: list[dict[str, Any]], thr: dict[str, Any]) -> dict[str, Any] | None:
    """The stage-2 record that passes the frozen rule with the highest ranking score, or None."""
    from mediscan.dedup.stage2 import decide_pair

    best, best_score = None, -np.inf
    for r in records:
        ok, score = decide_pair(r, thr)
        if ok and score > best_score:
            best, best_score = {**r, "score": float(score)}, score
    return best


@dataclass
class CopyMatch:
    row: int            # Figshare row (metadata.csv index)
    pid: str            # patient ID
    fold: int           # cross-validation fold of the patient
    role: str           # "test", "val" or "train" for the demo fold
    evidence: str       # which stage-2 rule passed, in words
    cosine: float       # stage-1 similarity


class FigshareCopyChecker:
    """Frozen detector + Figshare database, loaded once (GPU if available)."""

    def __init__(self, cfg: dict[str, Any], test_fold: int, device: str) -> None:
        import torch

        from mediscan.dedup import embed as E

        self.thr = json.loads(Path(cfg["thresholds"]).read_text(encoding="utf-8"))
        assert self.thr["model"] == "dinov2_s14", self.thr["model"]
        db = pd.read_csv(cfg["query_db"])
        fs = db[db["set"] == "figshare"]
        self.db_ids = fs.db_id.to_numpy()
        self.rows = np.array([int(k.split(":")[1]) for k in fs.key])
        meta = pd.read_csv(cfg["figshare_meta"], dtype={"pid": str})
        self.pid = meta.pid.to_numpy()
        self.fold = meta.fold.to_numpy()
        self.test_fold = test_fold
        self.device = device
        self.wh = E.Whitener.fit(np.load(cfg["whiten"])["whiten"].astype(np.float32),
                                 self.thr["whitening_floor_frac"])
        raw = np.load(cfg["db8"], mmap_mode="r")
        idx = (8 * self.db_ids[:, None] + np.arange(8)[None, :]).ravel()
        self.db8 = torch.from_numpy(self.wh(np.asarray(raw[idx], np.float32))).to(device)
        self.img256 = np.load(cfg["db_img256"], mmap_mode="r")
        self.thumbs8 = np.load(cfg["db_thumbs8"], mmap_mode="r")
        self.model, _ = E.load_model("dinov2_s14", Path(cfg["weights"]), device)
        self.spec = E.SPECS["dinov2_s14"]

    @classmethod
    def maybe(cls, cfg: dict[str, Any] | None, test_fold: int, device: str) -> "FigshareCopyChecker | None":
        """The checker, or None when the section or one of its files is missing."""
        if not cfg:
            return None
        files = ("thresholds", "query_db", "figshare_meta", "db8", "whiten", "db_img256", "db_thumbs8")
        if not all(Path(cfg[k]).is_file() for k in files):
            return None
        return cls(cfg, test_fold, device)

    def _units(self, gray: np.ndarray) -> list[np.ndarray]:
        from mediscan.dedup import panels

        regs = panels.gutter_regions(gray) if panels.needs_split(*gray.shape) else []
        return [gray] + [np.ascontiguousarray(gray[y0:y1, x0:x1]) for (y0, y1, x0, x1) in regs]

    def check(self, gray: np.ndarray) -> CopyMatch | None:
        """Best verified Figshare match of a grey uint8 image, or None."""
        import torch

        from mediscan.dedup import embed as E
        from mediscan.dedup import stage2 as S2
        from mediscan.dedup import verify as V

        units = self._units(gray)
        q = self.wh(E.embed(self.model, self.spec, len(units), lambda i: units[i], self.device, batch=8))
        with torch.no_grad():
            s = (torch.from_numpy(q).to(self.device) @ self.db8.T).view(len(units), -1, 8).amax(2).amax(0)
        s = s.cpu().numpy()
        cand = [int(j) for j in np.argsort(-s)[: self.thr["top_db"]] if s[j] >= self.thr["tau1"]]
        if not cand:
            return None
        prep = V.prepare_corpus(gray)
        feats = V.sift_features(prep)
        th = V.thumb64(gray)
        recs = []
        for j in cand:
            img = np.ascontiguousarray(self.img256[self.db_ids[j]])
            ent = V.DbEntry(img, np.asarray(self.thumbs8[self.db_ids[j]]),
                            (V.sift_features(img), V.sift_features(np.ascontiguousarray(np.fliplr(img)))))
            recs.append({"j": j, **S2.pair_record(prep, feats, th, ent, self.thr["lowe_ratio"],
                                                  self.thr["ransac_reproj_px"])})
        best = best_verified(recs, self.thr)
        if best is None:
            return None
        row = int(self.rows[best["j"]])
        if S2.rule_a(best["corr"], self.thr):
            ev = f"whole-image correlation {best['corr']:.3f}"
        else:
            ev = f"{best['inliers']} matching keypoints, NCC {best['ncc']:.2f}" + (", mirrored" if best["flipped"] else "")
        return CopyMatch(row=row, pid=str(self.pid[row]), fold=int(self.fold[row]),
                         role=role_of(int(self.fold[row]), self.test_fold), evidence=ev,
                         cosine=float(s[best["j"]]))
