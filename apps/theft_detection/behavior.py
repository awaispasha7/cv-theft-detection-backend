from __future__ import annotations

import math
from collections import deque
from collections.abc import Iterable
from dataclasses import dataclass, field

from apps.theft_detection.ledger import PickLedger, PickRecord
from apps.theft_detection.rules import _bbox_center, _point_in_poly
from core.config import CameraConfig
from core.events.engine import EventPlugin
from core.types import (
    KP_L_HIP, KP_L_SHOULDER, KP_L_WRIST, KP_R_HIP, KP_R_SHOULDER, KP_R_WRIST,
    BBox, Event, Frame, Observation, Pose, ShelfChange, Track,
)

KP_L_ELBOW, KP_R_ELBOW = 7, 8
_ARMS = ((KP_L_SHOULDER, KP_L_ELBOW, KP_L_WRIST), (KP_R_SHOULDER, KP_R_ELBOW, KP_R_WRIST))


@dataclass(frozen=True)
class BehaviorConfig:
    min_kp_score: float = 0.3
    hand_ext: float = 0.35  # hand point = wrist pushed this fraction further along elbow->wrist
    reach_min_ms: int = 200
    hand_px: float = 60.0  # at 720p; every *_px is scaled by frame height / 720
    near_px: float = 120.0  # at 720p
    lost_grace_ms: int = 1500
    pick_min_ms: int = 300  # continuously off its shelf this long -> pick
    return_min_ms: int = 500  # continuously on a shelf this long -> return
    return_px: float = 60.0  # at 720p
    reveal_ms: int = 800  # a same-class item at a pick's origin sooner than this is the one behind it
    owner_near_ms: int = 5000  # later, it is a put-back when the picker's hand was near within this time
    unknown_confirm_ms: int = 1500  # a shelf-change pick is held this long; a restore inside it drops both
    static_frac: float = 0.1  # box centre never further than this x box height from where it was first seen
    static_s: float = 20.0  # ... for this long on a camera: a static "person" (mannequin, poster)
    history_s: float = 30.0
    conceal_after_ms: int = 2000
    conceal_window_ms: int = 6000
    conceal_dwell_ms: int = 400
    pocket_frac: float = 0.25
    elbow_bent_deg: float = 140.0
    bag_class_ids: frozenset[int] = frozenset()
    checkout_min_dwell_s: float = 5.0
    zone_gap_ms: int = 2000
    record_ttl_s: float = 4 * 3600.0
    person_ttl_s: float = 4 * 3600.0
    staff_s: float = 3.0  # foot point this long in a camera's `staff` zone: staff for the session, no alerts (0 = off)
    # frame pixels, NOT scaled (pose needs real pixels at any resolution, so it also acts on far people at 720+ lines):
    # a person whose tallest recent box is lower gets no pickup, nobody does (0 = off)
    min_person_h: float = 60.0


@dataclass
class _Visit:  # one stay in a checkout / exit zone
    last: int  # last time inside
    total: int = 0  # ms inside
    inside: bool = True
    done: bool = False


@dataclass
class _Cam:  # one person on one camera
    last_ts: int
    visible_since: int
    home: tuple[float, float]  # box centre when first seen here
    since: int  # first seen here
    moved: bool = False  # ever further than static_frac x box height from home
    reach: dict = field(default_factory=dict)  # (shelf_id, arm) -> [start, last]
    reach_out: dict = field(default_factory=dict)  # shelf_id -> [start, last] of hands out while another is in
    hold: dict = field(default_factory=dict)  # (where, arm) -> [start, last]
    zones: dict = field(default_factory=dict)  # (kind, zone_id) -> _Visit


@dataclass
class _Person:
    last_ts: int
    cams: dict[str, _Cam] = field(default_factory=dict)
    hist: deque = field(default_factory=deque)  # (ts, camera_id, box, hand points)
    holds: dict = field(default_factory=dict)  # (where, arm) -> start of the latest hand dwell there
    staff: bool = False


@dataclass
class _Product:  # one product track
    class_id: int
    bbox: BBox
    last_ts: int
    shelf: str | None = None  # the shelf it sits on (None: off the shelves or picked)
    origin: BBox | None = None  # last box on that shelf
    record_id: int | None = None  # open pick of this very track
    off_since: int | None = None  # first sighting off its shelf (pick pending)
    on_since: int | None = None  # first sighting back on a shelf while picked (return pending)
    taker: str | None = None  # who it is given to if it stays gone
    in_owner: bool = False  # centre inside the picker's box when last seen


class BehaviorRules(EventPlugin):
    """Behaviour rules over tracks + poses + shelf changes; picks are kept in a `PickLedger`."""

    def __init__(self, cameras: list[CameraConfig], person_class_ids: set[int], product_class_ids: set[int],
                 cfg: BehaviorConfig = BehaviorConfig(), ledger: PickLedger | None = None):
        self.cfg = cfg
        self.ledger = ledger if ledger is not None else PickLedger()
        self._cams = {c.id: c for c in cameras}
        self._person_ids, self._product_ids = set(person_class_ids), set(product_class_ids)
        self._people: dict[str, _Person] = {}
        self._alias: dict[str, str] = {}  # "<camera>:<track_id>" -> global id
        self._products: dict[str, dict[int, _Product]] = {}  # camera -> track_id -> state
        self._unknown: dict[tuple[str, int], tuple] = {}  # (camera, change_id) -> (arrived, pid, pick_ts, change)
        self._swept: int | None = None
        self._events: list[Event] = []
        self._ts, self._cam_id, self._h, self._scale = 0, "", None, 1.0

    def on_tracks(self, frame: Frame, tracks: list[Track]) -> Iterable[Event]:
        return self.on_observation(Observation(frame=frame, tracks=tracks))

    def on_observation(self, obs: Observation) -> list[Event]:
        self._events, self._ts, self._cam_id = [], obs.frame.ts_ms, obs.frame.camera_id
        self._h = obs.frame.image.shape[0] if obs.frame.image is not None else None
        self._scale = self._h / 720 if self._h else 1.0
        cam = self._cams.get(self._cam_id) or CameraConfig(self._cam_id, "", True, [], [], [])
        bags = [t.bbox for t in obs.tracks if t.class_id in self.cfg.bag_class_ids]
        people = []  # (pid, track, hands, pose)
        for t in obs.tracks:
            if t.class_id in self._person_ids:
                pid = self._pid(t)
                pose = obs.poses.get(t.track_id)
                hands = self._hands(pose) if pose else {}
                self._see(pid, t, hands)
                people.append((pid, t, hands, pose))
        movers = [x for x in people if not self._static(x[0], self._cam_id)]
        self._update_products(cam, [t for t in obs.tracks if t.class_id in self._product_ids], movers)
        for ch in obs.shelf_changes:
            self._shelf_change(ch)
        self._confirm_unknown()
        for pid, t, hands, pose in people:
            p = self._people[pid]
            cs = p.cams[self._cam_id]
            if pose is not None:
                self._reach(cam, cs, pid, hands)
                self._hold(cam, p, cs, pid, pose, hands, t.bbox, bags)
            self._zones(cam, cs, pid, t)
        self._sweep()
        return self._events

    def _px(self, v: float) -> float:
        return v * self._scale

    def _too_small(self, pid: str, cam_id: str) -> bool:
        """Too few pixels to see hands: no pickup is given to this person. Judged on their tallest box on this camera
        over the kept history, so crouching or sitting at the shelf does not count as small."""
        p = self._people.get(pid)
        tallest = max((e[2].height() for e in p.hist if e[1] == cam_id), default=0.0) if p else self.cfg.min_person_h
        return tallest < self.cfg.min_person_h

    # --- identity -------------------------------------------------------------------------------

    def _pid(self, t: Track) -> str:
        tmp = f"{t.camera_id}:{t.track_id}"
        gid = t.global_person_id or self._alias.get(tmp)
        if gid is None:
            return tmp
        self._alias[tmp] = gid
        if tmp in self._people:
            self._merge(tmp, gid)
        return gid

    def _merge(self, src: str, dst: str) -> None:
        a = self._people.pop(src)
        b = self._people.setdefault(dst, a)
        if b is not a:
            if a.staff and not b.staff:  # traceable: the flag rides on a re-id link
                self._emit("staff", dst, merged_from=src)
            b.last_ts, b.staff = max(a.last_ts, b.last_ts), a.staff or b.staff
            b.hist = deque(sorted([*b.hist, *a.hist], key=lambda e: e[0]))
            for cam_id, cs in a.cams.items():
                old = b.cams.get(cam_id)
                if old is not None:  # newest state, but known here (and static or not) since the first one
                    first, moved = min(old, cs, key=lambda s: s.since), old.moved or cs.moved
                    cs = max(old, cs, key=lambda s: s.last_ts)
                    cs.home, cs.since, cs.moved = first.home, first.since, moved
                b.cams[cam_id] = cs
            for k, start in a.holds.items():
                b.holds[k] = max(start, b.holds.get(k, start))
        self.ledger.move(src, dst, self._ts)

    def _see(self, pid: str, t: Track, hands: dict) -> None:
        ts, c = self._ts, _bbox_center(t.bbox)
        p = self._people.setdefault(pid, _Person(ts))
        p.last_ts = ts
        cs = p.cams.get(self._cam_id)
        if cs is None:
            cs = p.cams[self._cam_id] = _Cam(ts, ts, c, ts)
        elif ts - cs.last_ts > self.cfg.zone_gap_ms:
            cs.visible_since = ts
        cs.last_ts = ts
        if not cs.moved and _dist(c, cs.home) > self.cfg.static_frac * t.bbox.height():
            cs.moved = True
        p.hist.append((ts, self._cam_id, t.bbox, tuple(hands.values())))

    def _static(self, pid: str, cam_id: str) -> bool:
        # ponytail: a real shopper standing perfectly still for static_s counts as a mannequin until they move
        p = self._people.get(pid)
        cs = p.cams.get(cam_id) if p else None
        return cs is not None and not cs.moved and self._ts - cs.since >= self.cfg.static_s * 1000

    # --- pose geometry --------------------------------------------------------------------------

    def _kp(self, pose: Pose, i: int) -> tuple[float, float] | None:
        if pose.scores[i] < self.cfg.min_kp_score:
            return None
        return float(pose.keypoints[i][0]), float(pose.keypoints[i][1])

    def _hands(self, pose: Pose) -> dict[int, tuple[float, float]]:
        k, out = self.cfg.hand_ext, {}
        for arm, (_, e, w) in enumerate(_ARMS):
            wp, ep = self._kp(pose, w), self._kp(pose, e)
            if wp:
                out[arm] = (wp[0] + k * (wp[0] - ep[0]), wp[1] + k * (wp[1] - ep[1])) if ep else wp
        return out

    def _hold_seen(self, pose: Pose, hands: dict, box: BBox, bags: list[BBox]) -> dict:
        # ponytail: 2-D geometry only (an item carried in front of the chest looks like "torso"); needs real footage
        ls, rs, lh, rh = (self._kp(pose, i) for i in (KP_L_SHOULDER, KP_R_SHOULDER, KP_L_HIP, KP_R_HIP))
        torso = [ls, rs, rh, lh] if ls and rs and lh and rh else None
        shoulders, hips = [p for p in (ls, rs) if p], [p for p in (lh, rh) if p]
        torso_len = _dist(_mean(shoulders), _mean(hips)) if shoulders and hips else 0.0
        my_bags = [b for b in bags if _box_box(b, box) == 0]
        seen = {}
        for arm, h in hands.items():
            if torso:
                seen[("torso", arm)] = _point_in_poly(h, torso)
            s, e, w = (self._kp(pose, i) for i in _ARMS[arm])
            if torso_len and s and e and w:
                bent = _angle(s, e, w) < self.cfg.elbow_bent_deg
                seen[("pocket", arm)] = bent and any(_dist(h, hp) <= self.cfg.pocket_frac * torso_len for hp in hips)
            seen[("bag", arm)] = any(_in_box(h, b) for b in my_bags)
        return seen

    # --- products: pick / return / concealment (a) ----------------------------------------------

    def _update_products(self, cam: CameraConfig, products: list[Track], people: list) -> None:
        states = self._products.setdefault(cam.id, {})
        seen = {t.track_id for t in products}
        for t in products:
            inside = [s.id for s in cam.shelves if _point_in_poly(_bbox_center(t.bbox), s.polygon)]
            st = states.get(t.track_id)
            if st is None:
                shelf = inside[0] if inside else None
                states[t.track_id] = _Product(int(t.class_id), t.bbox, self._ts, shelf, t.bbox if shelf else None)
                if shelf:
                    self._appeared(cam.id, t, states, seen)
            else:
                self._seen_product(t, st, inside, people, seen)
        for tid, st in states.items():
            if tid not in seen:
                self._vanished_product(cam.id, tid, st, people)

    def _seen_product(self, t: Track, st: _Product, inside: list[str], people: list, seen: set[int]) -> None:
        cfg, ts = self.cfg, self._ts
        if st.record_id and not self._open(st.record_id):
            st.record_id = None
        if st.record_id:  # picked: back on any shelf for return_min_ms -> return
            # ponytail: a carried item over a shelf zone for longer than return_min_ms still counts as put back
            st.on_since = (ts if st.on_since is None else st.on_since) if inside else None
            if inside and ts - st.on_since >= cfg.return_min_ms:
                self._return(st.record_id)
                st.record_id, st.shelf, st.on_since = None, inside[0], None
        elif st.shelf in inside:
            st.off_since = None
        elif st.shelf:  # off its shelf for pick_min_ms -> pick, timed from when it left
            st.off_since = ts if st.off_since is None else st.off_since
            if ts - st.off_since >= cfg.pick_min_ms:
                pid = self._nearest(people, t.bbox, self._px(cfg.near_px), boxes_too=True)
                if pid:
                    self._pick(pid, t.track_id, st, st.off_since)
                st.shelf = None if pid else (inside[0] if inside else None)
                st.off_since = None
        elif inside:  # an unpicked product put onto a shelf
            st.shelf = inside[0]
            self._return_like(self._cam_id, t, seen)
        if st.shelf in inside:
            st.origin = t.bbox
        st.bbox, st.last_ts, st.taker = t.bbox, ts, None
        if st.record_id:
            owner_id = self.ledger.get(st.record_id).person_id
            owner = next((tr.bbox for pid, tr, _, _ in people if pid == owner_id), None)
            st.in_owner = owner is not None and _in_box(_bbox_center(t.bbox), owner)

    def _vanished_product(self, cam_id: str, tid: int, st: _Product, people: list) -> None:
        cfg, ts = self.cfg, self._ts
        if st.record_id and not self._open(st.record_id):
            st.record_id = None
        if st.shelf and st.record_id is None:  # gone on its shelf (under a hand) or just after leaving it
            if st.taker is None and ts - st.last_ts <= cfg.lost_grace_ms:
                left = st.off_since is not None  # seen leaving: anyone attributable, else a hand on it
                radius = cfg.near_px if left else cfg.hand_px
                st.taker = self._nearest(people, st.bbox, self._px(radius), boxes_too=left)
            if st.taker and ts - st.last_ts >= cfg.lost_grace_ms:
                left_ts = st.last_ts if st.off_since is None else st.off_since
                self._pick(self._alias.get(st.taker, st.taker), tid, st, left_ts)
                st.shelf = st.off_since = None
        elif st.record_id and st.in_owner and ts - st.last_ts >= cfg.conceal_after_ms:
            r = self.ledger.get(st.record_id)
            p = self._people.get(r.person_id)
            cs = p.cams.get(cam_id) if p else None
            if r.concealed_where != "vanished" and cs and cs.last_ts == ts and cs.visible_since <= st.last_ts:
                self._conceal(r, "vanished", "medium")
        if ts - st.last_ts > cfg.lost_grace_ms:  # missing too long to call a pending pick / return continuous
            st.off_since = st.on_since = None

    def _appeared(self, cam_id: str, t: Track, states: dict[int, _Product], seen: set[int]) -> None:
        # A new track at the place of a same-class product that vanished (and was not picked) is that product:
        # always when it vanished on its shelf, but when it was seen leaving only from reveal_ms on (sooner, it
        # is the one behind it, revealed by the lift). The picker's hand was near less than lost_grace_ms ago.
        c, ts = _bbox_center(t.bbox), self._ts
        twins = [k for k, o in states.items()
                 if k not in seen and o.shelf and o.record_id is None and o.class_id == t.class_id
                 and (o.off_since is None or ts - o.off_since >= self.cfg.reveal_ms)
                 and _dist(_bbox_center(o.origin), c) <= self._px(self.cfg.return_px)]
        for k in twins:
            del states[k]
        if not twins:
            self._return_like(cam_id, t, seen)

    def _return_like(self, cam_id: str, t: Track, seen: set[int]) -> None:
        # A same-class product showing up at a pick's origin closes it only as a put-back: not within
        # reveal_ms of the pick (that is the one behind it coming into view) and with the picker's hand there.
        # ponytail: the nearest such pick is closed; two picks of one class from one spot can swap
        cfg, ts = self.cfg, self._ts
        c, visible, best = _bbox_center(t.bbox), {f"{cam_id}:{k}" for k in seen}, None
        for r in self.ledger.open_records():
            if (r.kind == "known" and r.camera_id == cam_id and r.class_id == t.class_id
                    and r.product_key not in visible and ts - r.ts_ms >= cfg.reveal_ms):
                d = _dist(_bbox_center(r.origin), c)
                if d <= self._px(cfg.return_px) and (best is None or d < best[0]) and self._owner_near(r):
                    best = (d, r.record_id)
        if best:
            self._return(best[1])

    def _owner_near(self, r: PickRecord) -> bool:
        """The picker's hand (box when they had no hand point) was near the origin in the last owner_near_ms."""
        p, near = self._people.get(r.person_id), self._px(self.cfg.near_px)
        seen = [e for e in p.hist if e[1] == r.camera_id and self._ts - e[0] <= self.cfg.owner_near_ms] if p else []
        if any(hands for _, _, _, hands in seen):
            return any(_pt_box(h, r.origin) <= near for _, _, _, hands in seen for h in hands)
        return any(_box_box(box, r.origin) <= near for _, _, box, _ in seen)

    def _nearest(self, people: list, box: BBox, radius: float, boxes_too: bool) -> str | None:
        # A person with a hand point is judged by it; the box only counts for people without one.
        best, c = None, _bbox_center(box)
        for pid, t, hands, _ in people:
            if hands:
                rank, d = 0, min(_pt_box(h, box) for h in hands.values())
            elif boxes_too:
                rank, d = 1, _pt_box(c, t.bbox)
            else:
                continue
            if d <= radius and (best is None or (rank, d, pid) < best):
                best = (rank, d, pid)
        return best[2] if best and not self._too_small(best[2], self._cam_id) else None

    def _pick(self, pid: str, tid: int, st: _Product, pick_ts: int) -> None:
        key = f"{self._cam_id}:{tid}"
        r = self.ledger.add(pid, self._cam_id, st.shelf, pick_ts, "known", class_id=st.class_id,
                            product_key=key, origin=st.origin)
        st.record_id, st.taker = r.record_id, None
        self._emit("pick", pid, record_id=r.record_id, product_key=key, product_track_id=tid,
                   class_id=st.class_id, shelf_id=st.shelf)
        self._check_conceal(pid)

    # --- shelf changes: unknown pick / return (c) -----------------------------------------------

    def _shelf_change(self, ch: ShelfChange) -> None:
        if ch.restores is not None:
            if self._unknown.pop((ch.camera_id, ch.restores), None):
                return  # undone while held (a flicker, or moved and put straight back): neither pick nor return
            for r in self.ledger.open_records():
                if r.camera_id == ch.camera_id and ch.restores in r.change_ids:
                    self._return(r.record_id)
            return
        who = self._who_changed(ch)
        if who is None:
            self._emit("shelf_change", None, shelf_id=ch.shelf_id, change_id=ch.change_id, bbox=_coords(ch.bbox))
            return
        pid, pick_ts = who
        region = _grow(ch.bbox, self._px(self.cfg.near_px) / 2)
        for r in self.ledger.records(pid):
            # the same act already seen as a known pick (a product's last sighting may predate the
            # region's last clear view by a moment, hence the grace)
            if (r.kind == "known" and r.camera_id == ch.camera_id
                    and ch.since_ts_ms - self.cfg.lost_grace_ms <= r.ts_ms <= ch.ts_ms
                    and _in_box(_bbox_center(r.origin), region)):
                if ch.change_id not in r.change_ids:
                    self.ledger.add_change(r.record_id, ch.change_id, self._ts)
                return
        self._unknown[(ch.camera_id, ch.change_id)] = (self._ts, pid, pick_ts, ch)

    def _confirm_unknown(self, pid: str | None = None) -> None:
        """Held shelf-change picks: due ones, and all of `pid`'s (who is checking out or leaving)."""
        for key, (arrived, who, pick_ts, ch) in list(self._unknown.items()):
            who = self._alias.get(who, who)
            if who == pid or self._ts - arrived >= self.cfg.unknown_confirm_ms:
                del self._unknown[key]
                r = self.ledger.add(who, ch.camera_id, ch.shelf_id, pick_ts, "unknown", origin=ch.bbox,
                                    change_id=ch.change_id)
                self._emit("unknown_product_pick", who, camera_id=ch.camera_id, record_id=r.record_id,
                           shelf_id=ch.shelf_id, change_id=ch.change_id, bbox=_coords(ch.bbox))
                self._check_conceal(who)

    def _who_changed(self, ch: ShelfChange) -> tuple[str, int] | None:
        # Per person over [since, ts]: by hand if they had any hand point (first hand into the region),
        # by box only if they had none (closest, then longest near). Hands beat boxes; static people never count.
        # ponytail: two people reaching into one spot in one interval is a guess
        region, near_px, best = _grow(ch.bbox, self._px(self.cfg.near_px) / 2), self._px(self.cfg.near_px), None
        for pid, p in self._people.items():
            if self._static(pid, ch.camera_id):
                continue
            seen = [e for e in p.hist if e[1] == ch.camera_id and ch.since_ts_ms <= e[0] <= ch.ts_ms]
            if any(hands for _, _, _, hands in seen):
                hits = [ts for ts, _, _, hands in seen if any(_in_box(h, region) for h in hands)]
                cand = ((0, min(hits), 0, pid), min(hits)) if hits else None
            else:
                near = [(d, ts) for ts, _, box, _ in seen if (d := _box_box(box, ch.bbox)) <= near_px]
                cand = ((1, min(near)[0], -len(near), pid), min(ts for _, ts in near)) if near else None
            if cand and (best is None or cand[0] < best[0]):
                best = cand
        if best is None or self._too_small(best[0][3], ch.camera_id):
            return None  # nobody: the change is not handed on to the next person
        return best[0][3], best[1]

    # --- per person: reach, concealment (b), checkout, exit -------------------------------------

    def _reach(self, cam: CameraConfig, cs: _Cam, pid: str, hands: dict) -> None:
        seen = {(s.id, arm): _point_in_poly(h, s.polygon) for arm, h in hands.items() for s in cam.shelves}
        self._reach_ended(pid, self._cam_id, cs, _stay(cs.reach, seen, self._ts, self.cfg.zone_gap_ms))

    def _reach_ended(self, pid: str, cam_id: str, cs: _Cam, ended: list) -> None:
        # One reach per shelf: from the first hand in to the last hand out.
        for (shelf_id, _), start, last in ended:
            s = cs.reach_out.setdefault(shelf_id, [start, last])
            s[0], s[1] = min(s[0], start), max(s[1], last)
        for shelf_id in [s for s in cs.reach_out if not any(k[0] == s for k in cs.reach)]:
            start, last = cs.reach_out.pop(shelf_id)
            if last - start >= self.cfg.reach_min_ms and not self._static(pid, cam_id):
                self._emit("reach", pid, camera_id=cam_id, shelf_id=shelf_id, duration_ms=last - start)

    def _hold(self, cam: CameraConfig, p: _Person, cs: _Cam, pid: str, pose: Pose, hands: dict, box: BBox,
              bags: list[BBox]) -> None:
        # A hand off the spot for less than conceal_dwell_ms (pose noise) does not restart the dwell, unless
        # it went into a shelf meanwhile (grab and tuck).
        dwell, ts = self.cfg.conceal_dwell_ms, self._ts
        seen = self._hold_seen(pose, hands, box, bags)
        in_shelf = {arm for arm, h in hands.items() if any(_point_in_poly(h, s.polygon) for s in cam.shelves)}
        for k in [k for k in cs.hold if k[1] in in_shelf and not seen.get(k)]:
            del cs.hold[k]
        _stay(cs.hold, {k: v for k, v in seen.items() if v}, ts, dwell)
        done = {k: start for k, (start, last) in cs.hold.items() if last == ts and last - start >= dwell}
        if done:
            p.holds.update(done)
            self._check_conceal(pid)

    def _check_conceal(self, pid: str) -> None:
        # A hand dwell that began after the pick and within the window; at most one per record, and
        # "low": in 2-D, looking at an item held to the chest is the same geometry as hiding it.
        # ponytail: only the latest dwell per place and hand is kept, so a pick confirmed late can miss an earlier one
        p = self._people.get(pid)
        if p is None or not p.holds:
            return
        for r in self.ledger.open_records(pid):
            if r.concealed:
                continue
            for where in ("torso", "pocket", "bag"):
                if any(k[0] == where and r.ts_ms <= s <= r.ts_ms + self.cfg.conceal_window_ms for k, s in p.holds.items()):
                    self._conceal(r, where, "low")
                    break

    def _zones(self, cam: CameraConfig, cs: _Cam, pid: str, t: Track) -> None:
        box, p = t.bbox, self._people[pid]
        foot = ((box.x1 + box.x2) / 2, box.y2)
        # A staff zone drawn down to the frame's bottom edge also holds people cut off by that edge.
        # ponytail: sticky for the session and carried by any re-id link, so one wrong link or one 3 s stay behind the
        # counter silences an id; upgrade: a per-track flag, or the share of time spent in staff zones on the camera
        for roi in cam.staff:
            v = self._visit(cs.zones, ("staff", roi.id), _point_in_poly(foot, roi.polygon))
            if v and self.cfg.staff_s and v.total >= self.cfg.staff_s * 1000 and not p.staff:
                p.staff = True
                self._emit("staff", pid, zone_id=roi.id, dwell_ms=v.total, track_id=t.track_id)
        if self._h is not None and box.y2 >= self._h - 2:
            return  # cut off by the bottom of the frame: no reliable foot point
        for roi in cam.checkouts:
            v = self._visit(cs.zones, ("checkout", roi.id), _point_in_poly(foot, roi.polygon))
            if v and not v.done and v.total >= self.cfg.checkout_min_dwell_s * 1000:
                # ponytail: standing at the till counts as paying for everything; needs till data
                v.done = True
                self._confirm_unknown(pid)
                closed = [self.ledger.close(r.record_id, "checked_out", self._ts) for r in self.ledger.open_records(pid)]
                self._emit("checkout", pid, checkout_id=roi.id, items=len(closed))
        for roi in cam.exits:
            v = self._visit(cs.zones, ("exit", roi.id), _point_in_poly(foot, roi.polygon))
            if v is None:
                continue
            self._confirm_unknown(pid)
            recs = self.ledger.open_records(pid)
            if recs:  # also when a pick is confirmed while the person is already in the zone
                for r in recs:
                    self.ledger.close(r.record_id, "exited", self._ts)
                self._emit("exit_risk", pid, exit_id=roi.id, cart_size=len(recs),
                           concealed=any(r.concealed for r in recs),
                           record_ids=[r.record_id for r in recs], severity="high")
                v.done = True
            elif not v.done:
                v.done = True
                self._emit("exit", pid, exit_id=roi.id)

    def _visit(self, visits: dict, key: tuple, inside: bool) -> _Visit | None:
        """The current visit when inside now; gaps up to zone_gap_ms do not end a visit."""
        ts, v = self._ts, visits.get(key)
        if v and ts - v.last > self.cfg.zone_gap_ms:
            del visits[key]
            v = None
        if not inside:
            if v:
                v.inside = False
            return None
        if v is None:
            v = visits[key] = _Visit(ts)
        elif v.inside:
            v.total += ts - v.last
        v.last, v.inside = ts, True
        return v

    # --- shared ---------------------------------------------------------------------------------

    def _open(self, record_id: int) -> PickRecord | None:
        r = self.ledger.get(record_id)
        return r if r is not None and r.status == "open" else None

    def _return(self, record_id: int) -> None:
        r = self.ledger.close(record_id, "returned", self._ts)
        if r:
            extra = {"product_key": r.product_key} if r.product_key else {}
            self._emit("return", r.person_id, record_id=r.record_id, kind=r.kind, **extra)

    def _conceal(self, r: PickRecord, where: str, severity: str) -> None:
        # "vanished" (medium) may follow a hand dwell (low) on the same record, never the other way round
        if self._static(r.person_id, self._cam_id):
            return
        self.ledger.mark_concealed(r.record_id, where, self._ts)
        self._emit("concealment_suspected", r.person_id, record_id=r.record_id, where=where, severity=severity)

    def _emit(self, type_: str, subject: str | None, camera_id: str | None = None, **payload) -> None:
        p = self._people.get(subject) if subject else None
        if p is not None and p.staff:  # logged, but without a severity it raises no alert
            payload.pop("severity", None)
            payload["staff"] = True
        self._events.append(Event(type_, self._ts, camera_id or self._cam_id, subject, payload))

    def _sweep(self) -> None:
        ts, cfg = self._ts, self.cfg
        if self._swept is not None and ts - self._swept < 1000:  # housekeeping once a second
            return
        self._swept, keep = ts, cfg.history_s * 1000
        self.ledger.expire(ts, cfg.record_ttl_s * 1000)
        for pid, p in self._people.items():
            while p.hist and ts - p.hist[0][0] > keep:
                p.hist.popleft()
            for cam_id, cs in p.cams.items():  # a hand in a shelf that was never seen again
                stale = [k for k, (_, last) in cs.reach.items() if ts - last > cfg.zone_gap_ms]
                if stale:
                    self._reach_ended(pid, cam_id, cs, [(k, *cs.reach.pop(k)) for k in stale])
            p.cams = {c: cs for c, cs in p.cams.items() if ts - cs.last_ts <= keep}
        gone = [pid for pid, p in self._people.items() if ts - p.last_ts > cfg.person_ttl_s * 1000]
        for pid in gone:
            del self._people[pid]
        if gone:
            self._alias = {k: v for k, v in self._alias.items() if v in self._people}
        for states in self._products.values():
            for k in [k for k, st in states.items() if ts - st.last_ts > keep]:
                del states[k]


def _stay(spans: dict, seen: dict, ts: int, gap: int) -> list:
    """Track how long each key stays true; returns the stays that ended as (key, start, last)."""
    ended = []
    for k, inside in seen.items():
        s = spans.get(k)
        if s and (not inside or ts - s[1] > gap):
            ended.append((k, *spans.pop(k)))
            s = None
        if inside:
            if s:
                s[1] = ts
            else:
                spans[k] = [ts, ts]
    return ended


def _coords(b: BBox) -> list[float]:
    return [float(b.x1), float(b.y1), float(b.x2), float(b.y2)]


def _dist(a, b) -> float:
    return math.hypot(a[0] - b[0], a[1] - b[1])


def _mean(pts) -> tuple[float, float]:
    return sum(p[0] for p in pts) / len(pts), sum(p[1] for p in pts) / len(pts)


def _angle(a, o, b) -> float:
    """Angle a-o-b in degrees."""
    v1, v2 = (a[0] - o[0], a[1] - o[1]), (b[0] - o[0], b[1] - o[1])
    n = math.hypot(*v1) * math.hypot(*v2)
    return math.degrees(math.acos(max(-1.0, min(1.0, (v1[0] * v2[0] + v1[1] * v2[1]) / n)))) if n else 180.0


def _in_box(p, b: BBox) -> bool:
    return b.x1 <= p[0] <= b.x2 and b.y1 <= p[1] <= b.y2


def _pt_box(p, b: BBox) -> float:
    return math.hypot(max(b.x1 - p[0], 0.0, p[0] - b.x2), max(b.y1 - p[1], 0.0, p[1] - b.y2))


def _box_box(a: BBox, b: BBox) -> float:
    return math.hypot(max(a.x1 - b.x2, 0.0, b.x1 - a.x2), max(a.y1 - b.y2, 0.0, b.y1 - a.y2))


def _grow(b: BBox, g: float) -> BBox:
    return BBox(b.x1 - g, b.y1 - g, b.x2 + g, b.y2 + g)
