"""Query sets of EXP-017: the benchmark images searched for in PMC-OA.

Every set is returned as a list of :class:`QueryImage` in a fixed, sorted order. Images are kept as
encoded bytes (PNG for Figshare, the original JPEG otherwise) so that large sets fit in memory and can
be sent to worker processes; :func:`gray` decodes one image.

Renderings follow EXP-016: Figshare ``.mat`` slices are min-max scaled to ``uint8`` at native
resolution; the other sets are their native JPEGs converted to grey.
"""

from __future__ import annotations

import json
import zipfile
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from mediscan.dedup import transforms as T


@dataclass(frozen=True)
class QueryImage:
    key: str  # "<set>:<id>", unique over all sets
    set: str  # figshare | nickparvar | brisc | bdneuro
    class_name: str
    data: bytes  # encoded image

    def gray(self) -> np.ndarray:
        return T.decode_gray(self.data)


def _png(gray: np.ndarray) -> bytes:
    ok, buf = cv2.imencode(".png", gray)
    if not ok:
        raise ValueError("PNG encoding failed")
    return buf.tobytes()


def load_figshare(mat_dir: Path, meta_csv: Path) -> list[QueryImage]:
    """All 3,064 Figshare slices, key ``figshare:<row>`` (row of ``metadata.csv``), min-max rendering."""
    from mediscan.data.figshare import read_case

    meta = pd.read_csv(meta_csv, dtype={"pid": str})
    return [QueryImage(f"figshare:{i}", "figshare", str(r.class_name),
                       _png(T.minmax_u8(read_case(mat_dir / f"{r.file}.mat").image)))
            for i, r in meta.iterrows()]


def load_nickparvar(root: Path) -> list[QueryImage]:
    """All images of the Kaggle download (``Training``/``Testing`` x class folders), key = relative path."""
    out = []
    for p in sorted(root.rglob("*")):
        if p.is_file() and p.suffix.lower() in (".jpg", ".jpeg", ".png"):
            rel = p.relative_to(root).as_posix()
            out.append(QueryImage(f"nickparvar:{rel}", "nickparvar", rel.split("/")[1], p.read_bytes()))
    return out


def load_brisc(zip_path: Path, prefix: str) -> list[QueryImage]:
    """The BRISC 2025 classification images (members under ``prefix``), key = member path."""
    out = []
    with zipfile.ZipFile(zip_path) as z:
        for n in sorted(z.namelist()):
            if n.startswith(prefix) and n.lower().endswith((".jpg", ".jpeg", ".png")):
                rel = n[len(prefix):]
                out.append(QueryImage(f"brisc:{rel}", "brisc", rel.split("/")[1], z.read(n)))
    return out


def load_bdneuro_truly_clean(zip_path: Path, meta_csv: Path, exp016_db_csv: Path,
                             thresholds_json: Path) -> list[QueryImage]:
    """The BDNeuro images that stayed in the EXP-016 DB after the amendment-2 audit (374 expected)."""
    db = pd.read_csv(exp016_db_csv)
    removed = set(json.loads(thresholds_json.read_text())["removed_db_ids"])
    rows = db[(db.source == "bdneuro") & ~db.db_id.isin(removed)]
    meta = pd.read_csv(meta_csv)
    files = [(str(meta.file[int(r)]), str(meta.class_name[int(r)])) for r in rows.src_row]
    with zipfile.ZipFile(zip_path) as z:  # metadata ``file`` is the zip member name (as in run_exp016)
        return [QueryImage(f"bdneuro:{f}", "bdneuro", c, z.read(f)) for f, c in sorted(files)]
