from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

from core.config import CameraConfig
from core.events.engine import EventPlugin
from core.types import BBox, Event, Frame, Track


def _bbox_center(b: BBox) -> tuple[float, float]:
    return ((b.x1 + b.x2) / 2.0, (b.y1 + b.y2) / 2.0)


def _point_in_poly(pt: tuple[float, float], poly: list[list[int]]) -> bool:
    # Ray casting algorithm
    x, y = pt
    inside = False
    n = len(poly)
    if n < 3:
        return False
    j = n - 1
    for i in range(n):
        xi, yi = poly[i]
        xj, yj = poly[j]
        intersect = ((yi > y) != (yj > y)) and (x < (xj - xi) * (y - yi) / ((yj - yi) + 1e-9) + xi)
        if intersect:
            inside = not inside
        j = i
    return inside


def _track_in_any_roi(track: Track, rois: list[list[list[int]]]) -> bool:
    c = _bbox_center(track.bbox)
    return any(_point_in_poly(c, poly) for poly in rois)


@dataclass(frozen=True)
class TheftRulesConfig:
    person_class_ids: set[int]
    product_class_ids: set[int]
    near_px: float = 120.0


@dataclass
class _ProductState:
    on_shelf: bool
    picked_by: str | None
    last_ts_ms: int


class TheftRules(EventPlugin):
    """
    MVP theft rules:
    - Pick: product transitions from shelfROI -> outside AND a person is nearby
    - Return: product transitions outside -> shelfROI
    - Exit risk: person enters exit ROI with non-empty cart
    """

    def __init__(self, cameras: list[CameraConfig], cfg: TheftRulesConfig):
        self.cfg = cfg
        self._cam_shelves: dict[str, list[list[list[int]]]] = {c.id: [s.polygon for s in c.shelves] for c in cameras}
        self._cam_exits: dict[str, list[list[list[int]]]] = {c.id: [e.polygon for e in c.exits] for c in cameras}
        self._product_state: dict[tuple[str, int], _ProductState] = {}  # (camera_id, track_id) -> state
        self._cart: dict[str, set[str]] = {}  # global_person_id -> set(product_key)

    def on_tracks(self, frame: Frame, tracks: list[Track]) -> Iterable[Event]:
        cam_id = frame.camera_id
        shelf_rois = self._cam_shelves.get(cam_id, [])
        exit_rois = self._cam_exits.get(cam_id, [])

        people = [t for t in tracks if t.class_id in self.cfg.person_class_ids]
        products = [t for t in tracks if t.class_id in self.cfg.product_class_ids]

        # --- product pick/return ---
        for p in products:
            key = (p.camera_id, p.track_id)
            in_shelf = _track_in_any_roi(p, shelf_rois) if shelf_rois else False
            st = self._product_state.get(key)
            if st is None:
                st = _ProductState(on_shelf=in_shelf, picked_by=None, last_ts_ms=frame.ts_ms)
                self._product_state[key] = st
                continue

            if st.on_shelf and (not in_shelf):
                # candidate pick
                pid, dist = self._nearest_person(p, people)
                if pid is not None and dist <= self.cfg.near_px:
                    st.on_shelf = False
                    st.picked_by = pid
                    st.last_ts_ms = frame.ts_ms
                    prod_key = f"{p.camera_id}:{p.track_id}"
                    self._cart.setdefault(pid, set()).add(prod_key)
                    yield Event(
                        type="pick",
                        ts_ms=frame.ts_ms,
                        camera_id=cam_id,
                        subject_id=pid,
                        payload={"product_key": prod_key, "product_track_id": p.track_id, "class_id": p.class_id},
                    )
            elif (not st.on_shelf) and in_shelf:
                # return
                st.on_shelf = True
                pid = st.picked_by
                st.picked_by = None
                st.last_ts_ms = frame.ts_ms
                prod_key = f"{p.camera_id}:{p.track_id}"
                if pid is not None:
                    self._cart.setdefault(pid, set()).discard(prod_key)
                yield Event(
                    type="return",
                    ts_ms=frame.ts_ms,
                    camera_id=cam_id,
                    subject_id=pid,
                    payload={"product_key": prod_key, "product_track_id": p.track_id, "class_id": p.class_id},
                )

        # --- exit risk ---
        for person in people:
            pid = person.global_person_id or f"{person.camera_id}:{person.track_id}"
            if exit_rois and _track_in_any_roi(person, exit_rois):
                if self._cart.get(pid):
                    yield Event(
                        type="exit_risk",
                        ts_ms=frame.ts_ms,
                        camera_id=cam_id,
                        subject_id=pid,
                        payload={"cart_size": len(self._cart.get(pid, set()))},
                    )

    def _nearest_person(self, prod: Track, people: list[Track]) -> tuple[str | None, float]:
        px, py = _bbox_center(prod.bbox)
        best_pid = None
        best_d = 1e18
        for person in people:
            pid = person.global_person_id or f"{person.camera_id}:{person.track_id}"
            cx, cy = _bbox_center(person.bbox)
            d = ((px - cx) ** 2 + (py - cy) ** 2) ** 0.5
            if d < best_d:
                best_d = d
                best_pid = pid
        return best_pid, float(best_d)


