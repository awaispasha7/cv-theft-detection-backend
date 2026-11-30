from __future__ import annotations

import itertools
from dataclasses import dataclass

import cv2
import numpy as np

from core.config import CameraConfig, Roi
from core.types import BBox, Frame, ShelfChange

SUB = 4  # a cell is compared as SUB x SUB block means of its grey pixels


@dataclass(frozen=True)
class ShelfChangeConfig:
    cell_px: int = 24  # grid cell size, frame pixels
    stable_ms: int = 500  # a cell must sit still in its new look this long before it counts
    diff_grey: float = 10.0  # pattern: a sub-block moved this many grey levels against its cell's mean move
    min_sub: int = 4  # a cell differs when this many of its SUB*SUB sub-blocks changed pattern ...
    level_grey: float = 20.0  # ... or when half its sub-blocks moved more than this (soft light shifts stay below)
    person_margin: float = 0.1  # person boxes grow by this fraction of their size on every side
    scene_frac: float = 0.5  # more visible cells than this differing at once = lights / camera moved
    follow_ms: int = 5000  # references of unchanged cells follow slow drift with this time constant
    restore_frac: float = 0.3  # share of a new region back to an earlier change's old look (items go back askew)
    memory_ms: int = 30 * 60 * 1000  # remembered changes expire after this
    memory_max: int = 100  # remembered changes per shelf


@dataclass
class _Past:
    change_id: int
    ts_ms: int
    cells: np.ndarray  # (rows, cols) bool, the cells not yet undone
    look: np.ndarray  # (cells.sum(), SUB*SUB) their references before the change, row-major


class _Shelf:
    def __init__(self, camera_id: str, roi: Roi, shape: tuple[int, int], cfg: ShelfChangeConfig, ids: itertools.count):
        self.camera_id, self.shelf_id, self.cfg, self.ids = camera_id, roi.id, cfg, ids
        h, w = shape
        c = cfg.cell_px
        pts = np.asarray(roi.polygon, np.int32).reshape(-1, 2)
        lo, hi = np.clip(pts.min(0), 0, (w, h)), np.clip(pts.max(0), 0, (w, h))
        self.cols, self.rows = (int(v) for v in (hi - lo) // c)
        self.x0, self.y0 = (int(v) for v in lo + ((hi - lo) % c) // 2)  # centre the grid in the zone
        self.xs = self.x0 + c * np.arange(self.cols)
        self.ys = self.y0 + c * np.arange(self.rows)
        mask = np.zeros((h, w), np.uint8)
        cv2.fillPoly(mask, [pts], 1)
        self.inside = mask[self.ys[:, None] + c // 2, self.xs[None, :] + c // 2] > 0

        grid = (self.rows, self.cols)
        self.ref = np.zeros((*grid, SUB * SUB), np.float32)
        self.has_ref = np.zeros(grid, bool)
        self.prev = np.zeros_like(self.ref)
        self.prev_vis = np.zeros(grid, bool)
        self.last_match = np.zeros(grid, np.int64)
        self.stable_since = np.full(grid, -1, np.int64)
        self.last_ts = 0
        self.past: list[_Past] = []

    def _changed(self, d: np.ndarray) -> np.ndarray:
        """Cells (last axis = sub-blocks) whose pattern changed, or whose whole level moved a lot."""
        pattern = (np.abs(d - d.mean(-1, keepdims=True)) > self.cfg.diff_grey).sum(-1) >= self.cfg.min_sub
        level = (np.abs(d) > self.cfg.level_grey).sum(-1) * 2 >= SUB * SUB  # half the cell moved a lot
        return pattern | level

    def update(self, ts: int, image: np.ndarray, boxes: list[BBox]) -> list[ShelfChange]:
        cfg, c = self.cfg, self.cfg.cell_px
        zone = image[self.y0 : self.y0 + self.rows * c, self.x0 : self.x0 + self.cols * c]
        small = cv2.resize(
            cv2.cvtColor(zone, cv2.COLOR_BGR2GRAY), (self.cols * SUB, self.rows * SUB), interpolation=cv2.INTER_AREA
        )
        cur = small.reshape(self.rows, SUB, self.cols, SUB).transpose(0, 2, 1, 3).reshape(self.ref.shape)
        cur = cur.astype(np.float32)

        vis = self.inside.copy()
        for b in boxes:
            mx, my = cfg.person_margin * b.width(), cfg.person_margin * b.height()
            rows = (self.ys < b.y2 + my) & (self.ys + c > b.y1 - my)
            cols = (self.xs < b.x2 + mx) & (self.xs + c > b.x1 - mx)
            vis &= ~(rows[:, None] & cols[None, :])

        still = vis & self.prev_vis & ~(np.abs(cur - self.prev) > cfg.diff_grey).any(-1)  # no sub-block moved
        self.prev, self.prev_vis = cur, vis
        known = vis & self.has_ref
        # ponytail: one exposure gain per shelf; local light shifts are only tolerated below level_grey
        g = float(np.median((cur[known].mean(-1) + 1) / (self.ref[known].mean(-1) + 1))) if known.any() else 1.0
        diff = known & self._changed(cur - g * self.ref)
        # lights or camera moved: relearn what is seen, report nothing. Only judged while at least scene_frac of
        # the shelf is in view, and hidden cells keep their reference: an item taken behind a person must still show.
        if known.sum() >= cfg.scene_frac * self.inside.sum() and diff.sum() > cfg.scene_frac * known.sum():
            self.has_ref[known] = False
            self.stable_since[known] = -1
            return []

        match = known & ~diff
        self.last_match[match] = ts
        a = min(1.0, max(0, ts - self.last_ts) / cfg.follow_ms)
        self.last_ts = ts
        self.ref[match] += a * (cur[match] / g - self.ref[match])

        pend = still & (diff | ~self.has_ref)  # a cell without reference also waits to be still
        self.stable_since[~pend] = -1
        self.stable_since[pend & (self.stable_since < 0)] = ts
        age = np.where(pend, ts - self.stable_since, -1)
        new = (age >= cfg.stable_ms) & ~self.has_ref  # first clear, still view sets the reference, no event
        self.ref[new] = cur[new] / g
        self.has_ref |= new
        self.last_match[new] = ts
        if not (age[diff] >= cfg.stable_ms).any():
            return []

        # a region counts only when all of it is still: a hand on an item keeps its whole region open
        n, labels = cv2.connectedComponents(diff.astype(np.uint8), connectivity=8)
        low = np.full(n, cfg.stable_ms, np.int64)
        np.minimum.at(low, labels[diff], age[diff])
        self.past = [p for p in self.past if ts - p.ts_ms <= cfg.memory_ms]
        out = []
        for lab in np.flatnonzero(low[1:] >= cfg.stable_ms) + 1:
            cells = labels == lab
            restores = None
            for p in reversed(self.past):  # undo: enough of the new region is back to its look before p
                ov = cells & p.cells
                if (~self._changed(cur[ov] / g - p.look[ov[p.cells]])).sum() >= cfg.restore_frac * cells.sum():
                    restores = p.change_id
                    # keep the cells not yet undone, so later pieces of a split put-back also restore p
                    p.look, p.cells = p.look[~cells[p.cells]], p.cells & ~cells
                    if not p.cells.any():
                        self.past.remove(p)
                    break
            r, k = np.nonzero(cells)
            x1, y1, x2, y2 = self.xs[k.min()], self.ys[r.min()], self.xs[k.max()] + c, self.ys[r.max()] + c
            cid = next(self.ids)
            out.append(
                ShelfChange(
                    camera_id=self.camera_id,
                    shelf_id=self.shelf_id,
                    change_id=cid,
                    ts_ms=ts,
                    since_ts_ms=int(self.last_match[cells].max()),
                    bbox=BBox(float(x1), float(y1), float(x2), float(y2)),
                    score=float(min(1.0, np.abs(cur[cells] - g * self.ref[cells]).mean() / 64)),
                    restores=restores,
                )
            )
            if restores is None:  # a restore brings back a known look: nothing left to undo
                self.past.append(_Past(cid, ts, cells, self.ref[cells]))
            self.ref[cells] = cur[cells] / g
            self.last_match[cells] = ts
            self.stable_since[cells] = -1
        del self.past[: max(0, len(self.past) - cfg.memory_max)]
        return out


class ShelfChangeDetector:
    """Reports where and when a shelf zone changed look (item taken or put), without knowing the item."""

    def __init__(self, cameras: list[CameraConfig], cfg: ShelfChangeConfig = ShelfChangeConfig()):
        self.cfg = cfg
        self._rois = {c.id: c.shelves for c in cameras if c.shelves}
        self._shelves: dict[str, list[_Shelf]] = {}
        self._shapes: dict[str, tuple[int, int]] = {}
        self._warned: set[tuple[str, str]] = set()
        self._ids = itertools.count(1)

    def update(self, frame: Frame, person_boxes: list[BBox]) -> list[ShelfChange]:
        cam, rois = frame.camera_id, self._rois.get(frame.camera_id)
        if not rois:
            return []
        shape = frame.image.shape[:2]
        if self._shapes.get(cam) != shape:  # first frame, or the stream changed resolution: grids need the size
            self._shapes[cam] = shape
            self._shelves[cam] = []
            for r in rois:
                s = _Shelf(cam, r, shape, self.cfg, self._ids)
                pts = np.asarray(r.polygon).reshape(-1, 2)
                if ((pts < 0) | (pts > (shape[1], shape[0]))).any() and (cam, r.id) not in self._warned:
                    self._warned.add((cam, r.id))
                    print(
                        f"[{cam}] WARNING: shelf '{r.id}' polygon lies {'partly' if s.inside.any() else 'wholly'} "
                        f"outside the {shape[1]}x{shape[0]} frame (drawn for another resolution?)"
                    )
                if s.inside.any():
                    self._shelves[cam].append(s)
        return [ch for s in self._shelves[cam] for ch in s.update(frame.ts_ms, frame.image, person_boxes)]
