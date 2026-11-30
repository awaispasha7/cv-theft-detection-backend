from core.config import load_config
from core.events.engine import EventPlugin
from core.runtime.processor import Processor
from core.types import BBox, Detection, Event, Frame, ReIdLink, Track
from core.vision.detectors.rtdetr import RtDetrDetector
from core.vision.interfaces import Detector, ReIdModel, Tracker
from core.vision.reid.linker import CrossCameraReId

CFG = """
site: {id: t, timezone: UTC}
runtime: {target_fps: 10, max_queue_frames: 5}
storage: {postgres_dsn: "x", redis_url: "y"}
models:
  detector: {type: rtdetr, engine_path: "", onnx_path: "", conf_threshold: 0.4, iou_threshold: 0.5,
             classes: {person: 0, product: [39, 40, 41]}}
  reid: {type: osnet_onnx, onnx_path: "", input_size: [128, 256], similarity_threshold: 0.7}
tracker: {low_thresh: 0.2}
cameras:
  - {id: a, rtsp_url: "rtsp://h/a"}
  - {id: b, rtsp_url: "rtsp://h/b"}
  - {id: c, rtsp_url: "rtsp://h/c"}
"""


def _cfg(tmp_path):
    p = tmp_path / "site.yaml"
    p.write_text(CFG, encoding="utf-8")
    return load_config(p)


class FakeDetector(Detector):
    def __init__(self):
        self.batches: list[list[str]] = []

    def detect(self, frame):
        raise AssertionError("Processor must use detect_batch")

    def detect_batch(self, frames):
        self.batches.append([f.camera_id for f in frames])
        return [[Detection(class_id=0, score=0.9, bbox=BBox(0, 0, 10, 10 + i))] for i, _ in enumerate(frames)]


class OneTrackPerDetection(Tracker):
    def update(self, frame, detections):
        return [
            Track(camera_id=frame.camera_id, track_id=i + 1, class_id=d.class_id, bbox=d.bbox, score=d.score, ts_ms=frame.ts_ms)
            for i, d in enumerate(detections)
        ]


class Seen(EventPlugin):
    def on_tracks(self, frame, tracks):
        yield Event(type="seen", ts_ms=frame.ts_ms, camera_id=frame.camera_id, subject_id=tracks[0].global_person_id,
                    payload={"h": tracks[0].bbox.y2})


class LinkCamB(ReIdModel):
    def link(self, frame, tracks):
        return [ReIdLink(frame.camera_id, t.track_id, "g7", 0.9) for t in tracks if frame.camera_id == "b"]


def _frames(cams, ts=100):
    return [Frame(camera_id=c, frame_id=0, ts_ms=ts, image=None) for c in cams]


def test_one_batch_per_process_results_in_input_order(tmp_path):
    det = FakeDetector()
    p = Processor(_cfg(tmp_path), detector=det, tracker=OneTrackPerDetection(), reid=False, plugins=[Seen()])
    results = p.process(_frames(["c", "a", "b"]))
    assert det.batches == [["c", "a", "b"]]
    assert [r.frame.camera_id for r in results] == ["c", "a", "b"]
    assert [r.tracks[0].bbox.y2 for r in results] == [10, 11, 12]  # each frame got its own detections
    assert [(e.camera_id, e.payload["h"]) for r in results for e in r.events] == [("c", 10), ("a", 11), ("b", 12)]
    assert all(r.tracks[0].global_person_id is None for r in results)
    assert p.label_map == {0: "person", 39: "product", 40: "product", 41: "product"}


def test_reid_links_are_applied_to_tracks_before_rules(tmp_path):
    p = Processor(_cfg(tmp_path), detector=FakeDetector(), tracker=OneTrackPerDetection(), reid=LinkCamB(), plugins=[Seen()])
    results = p.process(_frames(["a", "b"]))
    assert [r.tracks[0].global_person_id for r in results] == [None, "g7"]
    assert [r.events[0].subject_id for r in results] == [None, "g7"]


def test_default_build_gives_detector_the_tracker_low_threshold(tmp_path):
    p = Processor(_cfg(tmp_path), plugins=[])  # no model files -> noop detector, reid without embedder
    assert isinstance(p.detector, RtDetrDetector) and p.detector.conf_threshold == 0.2
    assert isinstance(p.reid, CrossCameraReId)
    assert p.tracker.track_thresh == 0.4 and p.tracker.low_thresh == 0.2
    assert [r.tracks for r in p.process(_frames(["a"]))] == [[]]
