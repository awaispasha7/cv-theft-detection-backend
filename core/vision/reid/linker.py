from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import numpy as np
from scipy.optimize import linear_sum_assignment

from core.config import CameraConfig
from core.types import BBox, Frame, ReIdLink, Track
from core.vision.interfaces import ReIdModel
from core.vision.reid.osnet import OsNetEmbedder


@dataclass(frozen=True)
class ReIdConfigRuntime:
    onnx_path: str
    input_size: tuple[int, int]  # (w,h)
    similarity_threshold: float
    gallery_ttl_s: float = 600.0  # identities are forgotten this long after they were last seen
    margin: float = 0.05  # best similarity within this of the threshold -> wait for more crops
    max_crops: int = 5  # crops averaged at most before a borderline track is decided anyway
    bank_size: int = 20  # recent embeddings kept per identity
    top_k: int = 3  # similarity to an identity = mean of its top-k cosine similarities
    refresh_s: float = 1.0  # a bound track adds an embedding to its identity at most this often
    min_crop_h: float = 64.0  # pixels, after clipping the box to the frame
    min_aspect: float = 1.0  # crop height / width
    max_aspect: float = 5.0
    max_overlap: float = 0.3  # max fraction of the box covered by another person box
    binding_keep_s: float = 10.0  # a track absent this long is over (keep above the tracker's buffer)


@dataclass
class _Identity:
    bank: deque
    last_seen_ms: int
    camera_id: str  # where it was last seen


@dataclass
class _Binding:
    gid: str
    similarity: float
    refreshed_ms: int
    seen_ms: int


class IdentityLinker(ReIdModel):
    """Gives every person track one sticky global id, shared across tracks and cameras.

    `embedder.embed(frame, boxes) -> (N, D)` with L2-normalised rows.
    """

    def __init__(self, embedder, cfg: ReIdConfigRuntime, person_class_ids: set[int] | None = None,
                 cameras: list[CameraConfig] | None = None):
        self._embedder = embedder
        self._cfg = cfg
        self._person_class_ids = person_class_ids
        self._neighbors = {c.id: list(c.neighbor_cameras) for c in cameras or []}
        self._ids: dict[str, _Identity] = {}
        self._bound: dict[tuple[str, int], _Binding] = {}
        self._pending: dict[tuple[str, int], list[np.ndarray]] = {}  # crops of undecided tracks
        self._next_id = 1

    def link(self, frame: Frame, tracks: list[Track]) -> list[ReIdLink]:
        if self._embedder is None:
            return []
        cfg, now, cam = self._cfg, frame.ts_ms, frame.camera_id
        self._forget(now)
        persons = [t for t in tracks if self._person_class_ids is None or t.class_id in self._person_class_ids]
        present = {(cam, t.track_id) for t in persons}
        # ponytail: an undecided track that misses a frame restarts its crop average, keep crops by age if that bites
        self._pending = {k: v for k, v in self._pending.items() if k[0] != cam or k in present}

        h, w = frame.image.shape[:2]
        due = []
        for t in persons:
            b = self._bound.get((cam, t.track_id))
            if b is not None:
                ident = self._ids[b.gid]
                ident.last_seen_ms, ident.camera_id, b.seen_ms = now, cam, now
            if (b is None or now - b.refreshed_ms >= cfg.refresh_s * 1000) and self._good_crop(t, persons, w, h):
                due.append(t)

        undecided = []
        embs = self._embedder.embed(frame, [t.bbox for t in due]) if due else []
        for t, e in zip(due, embs):
            b = self._bound.get((cam, t.track_id))
            if b is not None:
                ident = self._ids[b.gid]
                b.refreshed_ms = now  # rate-limits attempts too, so a rejected crop is not retried every frame
                # A crop that does not look like the identity (tracker id switch) must not enter its bank.
                if self._similarity(e, ident) >= cfg.similarity_threshold - cfg.margin:
                    ident.bank.append(e)
            else:
                self._pending.setdefault((cam, t.track_id), []).append(e)
                undecided.append(t)
        if undecided:
            self._decide(cam, now, sorted(undecided, key=lambda t: t.track_id), persons)

        return [
            ReIdLink(camera_id=cam, track_id=t.track_id, global_person_id=b.gid, similarity=b.similarity)
            for t in persons
            if (b := self._bound.get((cam, t.track_id))) is not None
        ]

    def _decide(self, cam: str, now: int, tracks: list[Track], persons: list[Track]) -> None:
        cfg, thr = self._cfg, self._cfg.similarity_threshold
        # An identity whose track is visible on this camera right now cannot go to a second track here.
        visible = [b.gid for t in persons if (b := self._bound.get((cam, t.track_id))) is not None]
        gids = [g for g, i in self._ids.items() if g not in visible and self._reachable(i.camera_id, cam)]
        queries = [_unit(np.mean(self._pending[(cam, t.track_id)], axis=0)) for t in tracks]
        sims = np.array([[self._similarity(q, self._ids[g]) for g in gids] for q in queries])
        sims = sims.reshape(len(tracks), len(gids))
        choice: dict[int, int] = {}
        if gids:
            # Joint assignment; pairs clearly below the threshold count as equally bad.
            rows, cols = linear_sum_assignment(np.where(sims >= thr - cfg.margin, sims, -1.0), maximize=True)
            choice = dict(zip(rows.tolist(), cols.tolist()))

        for r, t in enumerate(tracks):
            key = (cam, t.track_id)
            crops = self._pending[key]
            s = float(sims[r, choice[r]]) if r in choice else -1.0
            if abs(s - thr) < cfg.margin and len(crops) < cfg.max_crops:
                continue  # borderline: average more crops first
            if s >= thr:
                gid = gids[choice[r]]
            else:
                gid, s = f"p_{self._next_id:06d}", 1.0
                self._next_id += 1
                self._ids[gid] = _Identity(deque(maxlen=cfg.bank_size), now, cam)
            ident = self._ids[gid]
            ident.bank.extend(crops)
            ident.last_seen_ms, ident.camera_id = now, cam
            self._bound[key] = _Binding(gid, s, now, now)
            del self._pending[key]

    def _similarity(self, q: np.ndarray, ident: _Identity) -> float:
        return float(np.sort(np.asarray(ident.bank) @ q)[-self._cfg.top_k :].mean())

    def _reachable(self, last_cam: str, cam: str) -> bool:
        nb = self._neighbors.get(last_cam)
        return last_cam == cam or not nb or cam in nb

    def _good_crop(self, t: Track, persons: list[Track], w: int, h: int) -> bool:
        c, b = self._cfg, t.bbox
        bw, bh = min(b.x2, w) - max(b.x1, 0), min(b.y2, h) - max(b.y1, 0)
        if bh < c.min_crop_h or bw <= 0 or not c.min_aspect <= bh / bw <= c.max_aspect:
            return False
        return all(_intersection(b, o.bbox) <= c.max_overlap * b.area() for o in persons if o is not t)

    def _forget(self, now: int) -> None:
        ttl_ms, keep_ms = self._cfg.gallery_ttl_s * 1000, self._cfg.binding_keep_s * 1000
        for g in [g for g, i in self._ids.items() if now - i.last_seen_ms > ttl_ms]:
            del self._ids[g]
        self._bound = {k: b for k, b in self._bound.items() if b.gid in self._ids and now - b.seen_ms <= keep_ms}


def _unit(v: np.ndarray) -> np.ndarray:
    return v / (np.linalg.norm(v) + 1e-12)


def _intersection(a: BBox, b: BBox) -> float:
    return max(0.0, min(a.x2, b.x2) - max(a.x1, b.x1)) * max(0.0, min(a.y2, b.y2) - max(a.y1, b.y1))


def build_reid_model(cfg: ReIdConfigRuntime, person_class_ids: set[int],
                     cameras: list[CameraConfig] | None = None) -> ReIdModel:
    embedder = OsNetEmbedder(cfg.onnx_path, cfg.input_size) if cfg.onnx_path else None
    return IdentityLinker(embedder, cfg, person_class_ids, cameras)


class CrossCameraReId(ReIdModel):
    """Kept for callers; the identity logic lives in `IdentityLinker`."""

    def __init__(self, base: ReIdModel):
        self._base = base

    def link(self, frame: Frame, tracks: list[Track]) -> list[ReIdLink]:
        return self._base.link(frame, tracks)
