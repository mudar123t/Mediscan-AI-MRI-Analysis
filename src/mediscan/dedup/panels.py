"""Sub-regions of multi-panel figures for the V-split variant of EXP-016.

A region is ``(y0, y1, x0, x1)`` in pixel coordinates (end exclusive). The whole image is never
included; callers embed it separately.
"""

from __future__ import annotations

import numpy as np

Region = tuple[int, int, int, int]


def _interior_runs(flat: np.ndarray, min_run: int) -> list[tuple[int, int]]:
    """Runs of True of length >= ``min_run`` that touch neither end of the axis."""
    runs, start = [], None
    for i, v in enumerate(np.append(flat, False)):
        if v and start is None:
            start = i
        elif not v and start is not None:
            if i - start >= min_run and start > 0 and i < len(flat):
                runs.append((start, i))
            start = None
    return runs


def _segments(length: int, runs: list[tuple[int, int]]) -> list[tuple[int, int]]:
    segs, cur = [], 0
    for a, b in runs:
        segs.append((cur, a))
        cur = b
    segs.append((cur, length))
    return segs


def gutter_regions(gray: np.ndarray, std_max: float = 3.0, min_run: int = 4, min_side: int = 32) -> list[Region]:
    """Split at interior rows/columns that are near-constant (std <= ``std_max``) for >= ``min_run`` px.

    Columns are split first, then each column strip is split by rows. Returns [] when nothing splits.
    """
    g = gray.astype(np.float32)
    h, w = g.shape
    col_flat = g.std(axis=0) <= std_max
    out: list[Region] = []
    for x0, x1 in _segments(w, _interior_runs(col_flat, min_run)):
        if x1 - x0 < min_side:
            continue
        strip = g[:, x0:x1]
        row_flat = strip.std(axis=1) <= std_max
        for y0, y1 in _segments(h, _interior_runs(row_flat, min_run)):
            if y1 - y0 >= min_side:
                out.append((y0, y1, x0, x1))
    return [] if out == [(0, h, 0, w)] else out


def grid_regions(h: int, w: int) -> list[Region]:
    """The four cells of a 2 x 2 grid."""
    hy, hx = h // 2, w // 2
    return [(0, hy, 0, hx), (0, hy, hx, w), (hy, h, 0, hx), (hy, h, hx, w)]


def needs_split(h: int, w: int, min_long: int = 400, min_aspect: float = 1.5) -> bool:
    """V-split applies to images with a longer side >= ``min_long`` px or an aspect ratio >= ``min_aspect``."""
    return max(h, w) >= min_long or max(h, w) / max(1, min(h, w)) >= min_aspect


def split_regions(gray: np.ndarray) -> list[Region]:
    """Gutter regions plus the 2 x 2 grid, for images that qualify; [] otherwise. Duplicates are removed."""
    h, w = gray.shape
    if not needs_split(h, w):
        return []
    regs = gutter_regions(gray) + grid_regions(h, w)
    seen, uniq = set(), []
    for r in regs:
        if r not in seen:
            seen.add(r)
            uniq.append(r)
    return uniq
