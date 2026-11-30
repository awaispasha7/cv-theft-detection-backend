from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import linear_sum_assignment

from core.types import BBox, Detection, Frame, Track
from core.vision.interfaces import Tracker

# Kalman noise weights from ByteTrack / DeepSORT.
_WP, _WV = 1.0 / 20, 1.0 / 160


@dataclass(eq=False)
class _T:
    id: int
    class_id: int
    mean: np.ndarray  # (cx, cy, aspect, h, vcx, vcy, va, vh)
    cov: np.ndarray  # (8, 8)
    last_ts: int
    score: float
    confirmed: bool
    lost: bool = False


@dataclass
class _Cam:
    last_ts: int | None = None
    tracks: list[_T] = field(default_factory=list)


def _xyah(b: BBox) -> np.ndarray:
    h = max(b.height(), 1e-6)
    return np.array([(b.x1 + b.x2) / 2, (b.y1 + b.y2) / 2, b.width() / h, h])


def _xyxy(m: np.ndarray) -> np.ndarray:
    w = m[..., 2] * m[..., 3]
    h = m[..., 3]
    return np.stack([m[..., 0] - w / 2, m[..., 1] - h / 2, m[..., 0] + w / 2, m[..., 1] + h / 2], -1)


def _predict(tracks: list[_T], dt: float) -> None:
    if not tracks:
        return
    for t in tracks:
        if t.lost:
            t.mean[7] = 0.0  # a lost box must not keep growing or shrinking
    m = np.stack([t.mean for t in tracks])
    p = np.stack([t.cov for t in tracks])
    h = m[:, 3]
    std = np.stack([_WP * h, _WP * h, np.full_like(h, 1e-2), _WP * h,
                    _WV * h, _WV * h, np.full_like(h, 1e-5), _WV * h], 1)
    f = np.eye(8)
    f[:4, 4:] = np.eye(4) * dt
    m = m @ f.T
    p = f @ p @ f.T + np.einsum("ni,ij->nij", std**2 * dt, np.eye(8))  # noise variance grows with elapsed time
    for t, mi, pi in zip(tracks, m, p):
        t.mean, t.cov = mi, pi


def _correct(pairs: list[tuple[_T, Detection]]) -> None:
    if not pairs:
        return
    m = np.stack([t.mean for t, _ in pairs])
    p = np.stack([t.cov for t, _ in pairs])
    z = np.stack([_xyah(d.bbox) for _, d in pairs])
    h = m[:, 3]
    r = np.einsum("ni,ij->nij", np.stack([_WP * h, _WP * h, np.full_like(h, 1e-1), _WP * h], 1) ** 2, np.eye(4))
    s = p[:, :4, :4] + r
    hp = p[:, :4, :]  # H P
    k = np.linalg.solve(s, hp).transpose(0, 2, 1)  # P H^T S^-1 (S symmetric)
    m = m + np.einsum("nij,nj->ni", k, z - m[:, :4])
    p = p - k @ hp
    for (t, _), mi, pi in zip(pairs, m, p):
        t.mean, t.cov = mi, pi


def _associate(tracks: list[_T], dets: list[Detection], thresh: float):
    """Hungarian on 1 - IoU. Returns (matches as (track_idx, det_idx), unmatched track idx, unmatched det idx)."""
    if not tracks or not dets:
        return [], list(range(len(tracks))), list(range(len(dets)))
    a = _xyxy(np.stack([t.mean[:4] for t in tracks]))
    b = np.array([[d.bbox.x1, d.bbox.y1, d.bbox.x2, d.bbox.y2] for d in dets])
    lt = np.maximum(a[:, None, :2], b[None, :, :2])
    rb = np.minimum(a[:, None, 2:], b[None, :, 2:])
    inter = np.prod(np.clip(rb - lt, 0, None), -1)
    area = lambda x: np.prod(np.clip(x[:, 2:] - x[:, :2], 0, None), -1)  # noqa: E731
    union = area(a)[:, None] + area(b)[None, :] - inter
    cost = 1.0 - np.where(union > 0, inter / np.maximum(union, 1e-9), 0.0)
    same = np.array([t.class_id for t in tracks])[:, None] == np.array([d.class_id for d in dets])[None, :]
    cost = np.where(same, cost, 2.0)  # different class: never matches
    rows, cols = linear_sum_assignment(cost)
    ok = cost[rows, cols] <= thresh
    matches = list(zip(rows[ok].tolist(), cols[ok].tolist()))
    ut = sorted(set(range(len(tracks))) - {r for r, _ in matches})
    ud = sorted(set(range(len(dets))) - {c for _, c in matches})
    return matches, ut, ud


class ByteTrackTracker(Tracker):
    """ByteTrack (Zhang et al. 2022): Kalman + two-stage IoU association, state kept per camera."""

    def __init__(
        self,
        track_thresh: float = 0.35,
        low_thresh: float = 0.1,
        match_thresh: float = 0.8,
        new_track_thresh: float | None = None,
        track_buffer_s: float = 3.0,
    ):
        self.track_thresh = float(track_thresh)
        self.low_thresh = float(low_thresh)
        self.match_thresh = float(match_thresh)
        self.new_track_thresh = self.track_thresh + 0.1 if new_track_thresh is None else float(new_track_thresh)
        self.buffer_ms = track_buffer_s * 1000.0
        self._next_id = 1  # one counter: ids are unique across cameras
        self._cams: dict[str, _Cam] = {}

    def update(self, frame: Frame, detections: list[Detection]) -> list[Track]:
        first = frame.camera_id not in self._cams
        cam = self._cams.setdefault(frame.camera_id, _Cam())
        ts = frame.ts_ms
        dt = 0.0 if cam.last_ts is None else max(0.0, (ts - cam.last_ts) / 1000.0 * 30.0)  # 1/30 s units
        cam.last_ts = ts if cam.last_ts is None else max(cam.last_ts, ts)

        high = [d for d in detections if d.score >= self.track_thresh]
        low = [d for d in detections if self.low_thresh <= d.score < self.track_thresh]
        cam.tracks = [t for t in cam.tracks if ts - t.last_ts <= self.buffer_ms]  # expire before matching
        pool = [t for t in cam.tracks if t.confirmed]
        unconf = [t for t in cam.tracks if not t.confirmed]
        _predict(cam.tracks, dt)

        pairs: list[tuple[_T, Detection]] = []
        m1, ut1, ud1 = _associate(pool, high, self.match_thresh)
        pairs += [(pool[i], high[j]) for i, j in m1]

        left = [pool[i] for i in ut1 if not pool[i].lost]
        m2, ut2, _ = _associate(left, low, 0.5)
        pairs += [(left[i], low[j]) for i, j in m2]
        for i in ut2:
            left[i].lost = True

        rem = [high[j] for j in ud1]
        m3, ut3, ud3 = _associate(unconf, rem, 0.7)
        pairs += [(unconf[i], rem[j]) for i, j in m3]
        dead = {id(unconf[i]) for i in ut3}

        _correct(pairs)
        out: list[Track] = []
        for t, d in pairs:
            t.lost, t.confirmed, t.last_ts, t.score = False, True, ts, d.score
            out.append(self._out(frame, t))

        for j in ud3:
            d = rem[j]
            if d.score < self.new_track_thresh:
                continue
            mean = np.concatenate([_xyah(d.bbox), np.zeros(4)])
            h = mean[3]
            std = np.array([2 * _WP * h] * 2 + [1e-2, 2 * _WP * h] + [10 * _WV * h] * 2 + [1e-5, 10 * _WV * h])
            t = _T(self._next_id, d.class_id, mean, np.diag(std**2), ts, d.score, confirmed=first)
            self._next_id += 1
            cam.tracks.append(t)
            if first:
                out.append(self._out(frame, t))

        cam.tracks = [t for t in cam.tracks if id(t) not in dead and not (t.lost and ts - t.last_ts > self.buffer_ms)]
        return out

    @staticmethod
    def _out(frame: Frame, t: _T) -> Track:
        x1, y1, x2, y2 = _xyxy(t.mean[:4]).tolist()
        return Track(frame.camera_id, t.id, t.class_id, BBox(x1, y1, x2, y2), t.score, frame.ts_ms)
