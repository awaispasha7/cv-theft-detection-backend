from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field, replace

from apps.theft_detection.behavior import BehaviorConfig, BehaviorRules
from apps.theft_detection.ledger import PickLedger
from core.alerts.evidence import EvidenceRecorder
from core.alerts.manager import AlertManager, AlertsConfig
from core.config import AppConfig
from core.events.engine import EventEngine
from core.types import Alert, Event, Frame, Observation, Pose, Track
from core.vision.detectors.rtdetr import RtDetrDetector
from core.vision.detectors.yolo_onnx import YoloOnnxDetector
from core.vision.pose.rtmpose import RtmPoseEstimator
from core.vision.reid.linker import CrossCameraReId, ReIdConfigRuntime, build_reid_model
from core.vision.shelf_change import ShelfChangeConfig, ShelfChangeDetector
from core.vision.trackers.bytetrack import ByteTrackTracker


@dataclass(frozen=True)
class FrameResult:
    frame: Frame
    tracks: list[Track]
    events: list[Event]
    poses: dict[int, Pose] = field(default_factory=dict)
    alerts: list[Alert] = field(default_factory=list)  # new or escalated in this frame


def person_id(t: Track) -> str:
    """Same rule as the behaviour rules: cross-camera id when known, else a per-track id."""
    return t.global_person_id or f"{t.camera_id}:{t.track_id}"


class Processor:
    """Detector -> tracker -> reid -> pose -> shelf change -> behaviour rules -> alerts, for a batch of frames.

    Shared by the live API and offline replay. Arguments left as None are built from cfg;
    pass False to switch reid / pose / shelf off, or an object to inject one (tests).
    """

    def __init__(
        self,
        cfg: AppConfig,
        *,
        detector=None,
        tracker=None,
        reid=None,
        pose=None,
        shelf=None,
        plugins=None,
        evidence: EvidenceRecorder | None = None,
        ledger_sink: Callable[[dict], None] | None = None,
    ):
        person_class = int(cfg.detector.classes.get("person", 0))
        product_ids_raw = cfg.detector.classes.get("product", [])
        product_class_ids = {int(p) for p in (product_ids_raw if isinstance(product_ids_raw, list) else [product_ids_raw])}
        self.label_map: dict[int, str] = {person_class: "person", **dict.fromkeys(product_class_ids, "product")}
        self._person_ids = {person_class}

        behavior_cfg = BehaviorConfig(**cfg.section("behavior"))
        self._watch_ms = behavior_cfg.conceal_window_ms
        # The model may know many more classes (COCO has 80); only these are tracked.
        self._wanted = self._person_ids | product_class_ids | set(behavior_cfg.bag_class_ids)

        tracker_kw = {"track_thresh": cfg.detector.conf_threshold, **cfg.section("tracker")}
        if detector is None:
            # ByteTrack needs the low-score boxes too; the tracker does the real thresholding.
            det_kw = dict(
                onnx_path=cfg.detector.onnx_path,
                conf_threshold=tracker_kw.get("low_thresh", 0.1),
                iou_threshold=cfg.detector.iou_threshold,
                label_map=self.label_map,
            )
            if cfg.detector.type == "yolo11":
                detector = YoloOnnxDetector(**det_kw)
            else:
                detector = RtDetrDetector(
                    engine_path=cfg.detector.engine_path,
                    tensorrt=cfg.runtime.tensorrt,
                    trt_cache_dir=cfg.runtime.trt_cache_dir,
                    trt_fp16=cfg.runtime.trt_fp16,
                    **det_kw,
                )
        if tracker is None:
            tracker = ByteTrackTracker(**tracker_kw)
        if reid is None:
            reid_cfg = ReIdConfigRuntime(
                onnx_path=cfg.reid.onnx_path,
                input_size=cfg.reid.input_size,
                similarity_threshold=cfg.reid.similarity_threshold,
                **cfg.section("reid"),
            )
            reid = CrossCameraReId(build_reid_model(reid_cfg, person_class_ids=self._person_ids, cameras=cfg.cameras))
        if pose is None and cfg.section("pose").get("onnx_path"):
            pose = RtmPoseEstimator(**cfg.section("pose"))
        if shelf is None:
            shelf = ShelfChangeDetector(cfg.cameras, ShelfChangeConfig(**cfg.section("shelf_change")))

        self.ledger = PickLedger(sink=ledger_sink)
        if plugins is None:
            plugins = [BehaviorRules(cfg.cameras, self._person_ids, product_class_ids, behavior_cfg, self.ledger)]

        self.detector = detector
        self.tracker = tracker
        self.reid = reid or None
        self.pose = pose or None
        self.shelf = shelf or None
        self.events = EventEngine(plugins=plugins)
        self.alerts = AlertManager(AlertsConfig(**cfg.section("alerts")))
        self.evidence = evidence
        # Bounding rectangle of every shelf zone, per camera: pose only runs for people near one.
        self._shelf_rects = {
            c.id: [(min(x for x, _ in s.polygon), min(y for _, y in s.polygon),
                    max(x for x, _ in s.polygon), max(y for _, y in s.polygon)) for s in c.shelves]
            for c in cfg.cameras
        }

    def process(self, frames: list[Frame]) -> list[FrameResult]:
        out: list[FrameResult] = []
        for frame, detections in zip(frames, self.detector.detect_batch(frames), strict=True):
            tracks = self.tracker.update(frame, [d for d in detections if d.class_id in self._wanted])
            if self.reid is not None:
                gid = {(l.camera_id, l.track_id): l.global_person_id for l in self.reid.link(frame, tracks)}
                tracks = [
                    replace(t, global_person_id=gid[(t.camera_id, t.track_id)]) if (t.camera_id, t.track_id) in gid else t
                    for t in tracks
                ]
            people = [t for t in tracks if t.class_id in self._person_ids]
            if self.evidence is not None:
                self.evidence.push(frame, [(person_id(t), t.track_id, t.bbox) for t in people])
            poses = self.pose.estimate(frame, self._worth_a_pose(frame, people)) if self.pose is not None else {}
            changes = self.shelf.update(frame, [t.bbox for t in people]) if self.shelf is not None else []
            events = self.events.process_observation(
                Observation(frame=frame, tracks=tracks, poses=poses, shelf_changes=changes)
            )
            alerts: list[Alert] = []
            for e in events:
                alert = self.alerts.offer(e)
                if alert is None:
                    continue
                boxes = [t.bbox for t in people if person_id(t) == e.subject_id]
                if alert.count == 1 and boxes:  # new alert: every box of the subject at the alert frame (a split box has two)
                    alert.payload["person_boxes"] = [[round(float(v), 1) for v in (b.x1, b.y1, b.x2, b.y2)] for b in boxes]
                if self.evidence is not None and not alert.evidence:
                    self.evidence.record(alert, boxes)
                alerts.append(alert)
            out.append(FrameResult(frame=frame, tracks=tracks, events=events, poses=poses, alerts=alerts))
        return out

    def _worth_a_pose(self, frame: Frame, people: list[Track]) -> list[Track]:
        """People at a shelf (hand may reach in) or who picked something moments ago (hand may hide it)."""
        rects = self._shelf_rects.get(frame.camera_id, [])
        out = []
        for t in people:
            b, m = t.bbox, 0.15 * t.bbox.height()
            at_shelf = any(b.x1 - m < x2 and b.x2 + m > x1 and b.y1 - m < y2 and b.y2 + m > y1 for x1, y1, x2, y2 in rects)
            if at_shelf or any(frame.ts_ms - r.ts_ms <= self._watch_ms for r in self.ledger.open_records(person_id(t))):
                out.append(t)
        return out
