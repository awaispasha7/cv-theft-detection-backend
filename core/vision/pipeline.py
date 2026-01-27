from __future__ import annotations

from dataclasses import dataclass

from core.types import Frame, ReIdLink, Track
from core.vision.interfaces import Detector, ReIdModel, Tracker


@dataclass(frozen=True)
class VisionResult:
    tracks: list[Track]
    reid_links: list[ReIdLink]


class VisionPipeline:
    def __init__(self, detector: Detector, tracker: Tracker, reid: ReIdModel | None = None):
        self._detector = detector
        self._tracker = tracker
        self._reid = reid

    def process(self, frame: Frame) -> VisionResult:
        detections = self._detector.detect(frame)
        tracks = self._tracker.update(frame, detections)
        links: list[ReIdLink] = []
        if self._reid is not None:
            links = self._reid.link(frame, tracks)
            if links:
                # apply returned links to tracks (copy-on-write)
                link_map = {(l.camera_id, l.track_id): l for l in links}
                tracks = [
                    (
                        t
                        if (t.camera_id, t.track_id) not in link_map
                        else Track(
                            camera_id=t.camera_id,
                            track_id=t.track_id,
                            class_id=t.class_id,
                            bbox=t.bbox,
                            score=t.score,
                            ts_ms=t.ts_ms,
                            global_person_id=link_map[(t.camera_id, t.track_id)].global_person_id,
                            global_object_id=t.global_object_id,
                        )
                    )
                    for t in tracks
                ]
        return VisionResult(tracks=tracks, reid_links=links)


