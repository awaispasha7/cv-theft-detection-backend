from __future__ import annotations

from dataclasses import dataclass

from core.types import BBox, Detection, Frame, Track
from core.vision.interfaces import Tracker


@dataclass
class _SimpleTrackState:
    track_id: int
    class_id: int
    bbox: BBox
    score: float
    last_ts_ms: int
    missed: int = 0


class ByteTrackTracker(Tracker):
    """
    MVP placeholder for ByteTrack:
    - Provides stable-ish IDs with a simple IOU association.
    - Keeps the Tracker interface compatible so we can swap in real ByteTrack later.
    """

    def __init__(self, iou_threshold: float = 0.3, max_missed: int = 15):
        self.iou_threshold = float(iou_threshold)
        self.max_missed = int(max_missed)
        self._next_id = 1
        self._tracks: dict[int, _SimpleTrackState] = {}

    def update(self, frame: Frame, detections: list[Detection]) -> list[Track]:
        # increment missed
        for t in self._tracks.values():
            t.missed += 1

        assigned_tracks: set[int] = set()
        out: list[Track] = []

        for det in detections:
            best_id = None
            best_iou = 0.0
            for tid, st in self._tracks.items():
                if st.class_id != det.class_id:
                    continue
                iou = _iou(st.bbox, det.bbox)
                if iou > best_iou:
                    best_iou = iou
                    best_id = tid

            if best_id is not None and best_iou >= self.iou_threshold:
                st = self._tracks[best_id]
                st.bbox = det.bbox
                st.score = det.score
                st.last_ts_ms = frame.ts_ms
                st.missed = 0
                assigned_tracks.add(best_id)
                out.append(
                    Track(
                        camera_id=frame.camera_id,
                        track_id=best_id,
                        class_id=det.class_id,
                        bbox=det.bbox,
                        score=det.score,
                        ts_ms=frame.ts_ms,
                    )
                )
            else:
                tid = self._next_id
                self._next_id += 1
                self._tracks[tid] = _SimpleTrackState(
                    track_id=tid,
                    class_id=det.class_id,
                    bbox=det.bbox,
                    score=det.score,
                    last_ts_ms=frame.ts_ms,
                    missed=0,
                )
                assigned_tracks.add(tid)
                out.append(
                    Track(
                        camera_id=frame.camera_id,
                        track_id=tid,
                        class_id=det.class_id,
                        bbox=det.bbox,
                        score=det.score,
                        ts_ms=frame.ts_ms,
                    )
                )

        # prune stale
        to_del = [tid for tid, st in self._tracks.items() if st.missed > self.max_missed]
        for tid in to_del:
            del self._tracks[tid]

        return out


def _iou(a: BBox, b: BBox) -> float:
    ix1 = max(a.x1, b.x1)
    iy1 = max(a.y1, b.y1)
    ix2 = min(a.x2, b.x2)
    iy2 = min(a.y2, b.y2)
    iw = max(0.0, ix2 - ix1)
    ih = max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    ua = a.area() + b.area() - inter
    return float(inter / ua) if ua > 0 else 0.0


