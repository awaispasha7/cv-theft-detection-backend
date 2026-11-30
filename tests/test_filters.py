"""False-alert filters: staff zones, too-small people; the alert's person boxes."""
import numpy as np

from apps.theft_detection.behavior import BehaviorConfig, BehaviorRules
from core.config import CameraConfig, Roi, load_config
from core.events.engine import EventPlugin
from core.runtime.processor import Processor
from core.types import BBox, Detection, Event, Frame, ReIdLink, Track
from core.vision.interfaces import Detector, ReIdModel, Tracker
from tests.test_behavior import (
    AT_DOOR, BOTTLE, DOOR, PERSON, S2, SHELF, TILL, change, hand, known_pick, person, stay, step, types,
)

BEHIND = Roi("behind", [[200, 200], [300, 200], [300, 260], [200, 260]])  # holds the AT_SHELF foot point (250, 240)


def rules(staff=(BEHIND,), **kw):
    cams = [CameraConfig("cam", "x.mp4", True, [], [SHELF, S2], [DOOR], [TILL], staff=list(staff)),
            CameraConfig("cam_b", "y.mp4", True, [], [], [DOOR], [])]
    return BehaviorRules(cams, {PERSON}, {BOTTLE}, BehaviorConfig(**kw))


def exit_risk(ev):
    return [e.payload for e in ev if e.type == "exit_risk"]


def test_staff_zone_dwell_logs_exit_risk_without_alert_and_one_staff_event():
    r = rules()
    known_pick(r)
    ev = stay(r, 600, 3600)  # foot point in the staff zone for 3.6 s in all
    assert [(e.type, e.ts_ms, e.payload["zone_id"], e.payload["dwell_ms"], e.payload["track_id"])
            for e in ev if e.type == "staff"] == [("staff", 3000, "behind", 3000, 1)]
    [p] = exit_risk(stay(r, 4000, 4500, at=AT_DOOR))
    assert p["staff"] is True and "severity" not in p and p["cart_size"] == 1
    [p] = exit_risk(known_pick(r) + stay(r, 5000, 5500, at=AT_DOOR, tid=3, cam="cam_b"))  # on a camera without zones
    assert "severity" not in p


def test_short_dwell_or_no_zone_or_off_is_a_customer():
    for r, until in ((rules(), 2500), (rules(staff=()), 3600), (rules(staff_s=0), 3600)):
        known_pick(r)
        stay(r, 600, until)
        [p] = exit_risk(stay(r, 4000, 4500, at=AT_DOOR))
        assert p["severity"] == "high" and "staff" not in p


def test_staff_follows_the_person_id():
    r = rules()
    stay(r, 0, 3000, gid=None)  # "cam:1" is staff, then re-id links the track to a new id p7
    ev = stay(r, 3100, 3500, at=AT_DOOR, gid="p7")
    assert [(e.type, e.subject_id, e.payload.get("staff")) for e in ev] == [("exit", "p7", True)]


def test_staff_flag_merged_into_an_existing_id_is_logged():
    r = rules()
    stay(r, 0, 500, at=AT_DOOR, tid=2, gid="p7")  # p7 exists, a customer
    stay(r, 600, 3600, tid=1, gid=None)  # "cam:1" becomes staff
    ev = step(r, 3700, [person(tid=1, gid="p7")])  # re-id links that track to p7
    assert [(e.type, e.subject_id, e.payload) for e in ev] == [("staff", "p7", {"merged_from": "cam:1"})]
    known_pick(r, gid="p7")
    [p] = exit_risk(stay(r, 4000, 4500, at=AT_DOOR, gid="p7"))
    assert p["staff"] is True and "severity" not in p


def test_staff_dwell_counts_when_the_box_is_cut_off_by_the_bottom_edge():
    img = np.zeros((240, 640, 3), np.uint8)
    floor = Roi("floor", [[200, 200], [300, 200], [300, 240], [200, 240]])  # drawn down to the bottom edge
    r = rules(staff=(floor,))
    ev = []
    for ts in range(0, 3001, 100):
        ev += step(r, ts, [person((250, 239))], image=img)  # box bottom on the frame's last line: cut off
    assert types(ev) == ["staff"]


def _two_people(r, small_h, pick_ts=1000):  # p1 (small box) reaches into the shelf by hand; p2 (200 px) stands near
    ev = []
    small = Track("cam", 1, PERSON, BBox(100, 150, 130, 150 + small_h), 0.9, 0, global_person_id="p1")
    for ts in range(0, 501, 100):
        ev += step(r, ts, [small, person(tid=2, gid="p2")], hand(100, 100))
    for ts in range(600, 2501, 100):
        ev += step(r, ts, [small, person(tid=2, gid="p2")], changes=[change(5, pick_ts, 0)] if ts == pick_ts else [])
    return [(e.type, e.subject_id) for e in ev if e.type in ("unknown_product_pick", "shelf_change")]


def test_too_small_person_gives_the_pickup_to_nobody_not_to_the_next_person():
    assert _two_people(rules(), 50) == [("shelf_change", None)]  # 50 px < 60: nobody, not p2 by box
    assert _two_people(rules(min_person_h=0), 50) == [("unknown_product_pick", "p1")]
    assert _two_people(rules(), 70) == [("unknown_product_pick", "p1")]
    assert [e for e in known_pick(rules(min_person_h=250)) if e.type == "pick"] == []  # the 200 px picker is too small
    assert BehaviorConfig().min_person_h == 60  # on by default, in frame pixels at any resolution


def test_a_person_crouching_at_the_shelf_is_judged_on_their_tallest_recent_box():
    r, ev = rules(), []
    tall, low = BBox(210, 40, 290, 240), BBox(210, 190, 290, 240)  # 200 px standing, 50 px crouched
    for ts in range(0, 301, 100):
        ev += step(r, ts, [Track("cam", 1, PERSON, tall, 0.9, 0, global_person_id="p1")])
    for ts in range(400, 2901, 100):
        ev += step(r, ts, [Track("cam", 1, PERSON, low, 0.9, 0, global_person_id="p1")],
                   hand(100, 100) if ts <= 900 else None, changes=[change(5, 1400, 400)] if ts == 1400 else [])
    assert ("unknown_product_pick", "p1") in [(e.type, e.subject_id) for e in ev]


def test_staff_zones_are_read_from_the_config(tmp_path):
    p = tmp_path / "c.yaml"
    p.write_text("""
site: {id: t, timezone: UTC}
runtime: {target_fps: 10, max_queue_frames: 5}
storage: {postgres_dsn: "x", redis_url: "y"}
models:
  detector: {type: rtdetr, engine_path: "", onnx_path: "", conf_threshold: 0.4, iou_threshold: 0.5, classes: {person: 0}}
  reid: {type: osnet_onnx, onnx_path: "", input_size: [128, 256], similarity_threshold: 0.7}
cameras:
  - {id: a, rtsp_url: "rtsp://h/a", rois: {staff: [{id: till, polygon: [[0,0],[9,0],[9,9]]}]}}
  - {id: b, rtsp_url: "rtsp://h/b", rois: {staff: null}}
  - {id: c, rtsp_url: "rtsp://h/c"}
""", encoding="utf-8")
    assert [c.staff for c in load_config(p).cameras] == [[Roi("till", [[0, 0], [9, 0], [9, 9]])], [], []]


class _Two(Detector):
    def detect(self, frame):
        raise AssertionError

    def detect_batch(self, frames):
        return [[Detection(0, 0.9, BBox(0, 0, 10, 30)), Detection(0, 0.9, BBox(5, 0, 15, 40))] for _ in frames]


class _Each(Tracker):
    def update(self, frame, detections):
        return [Track(frame.camera_id, i + 1, d.class_id, d.bbox, d.score, frame.ts_ms) for i, d in enumerate(detections)]


class _OneId(ReIdModel):  # a split box: both tracks carry one id
    def link(self, frame, tracks):
        return [ReIdLink(frame.camera_id, t.track_id, "g1", 0.9) for t in tracks]


class _Alerts(EventPlugin):
    def on_tracks(self, frame, tracks):
        for subject, typ in (("g1", "exit_risk"), ("ghost", "concealment_suspected")):
            yield Event(typ, frame.ts_ms, frame.camera_id, subject, {"severity": "high"})


def test_alert_carries_every_box_of_its_subject_and_none_without_one(tmp_path):
    p = tmp_path / "c.yaml"
    p.write_text("""
site: {id: t, timezone: UTC}
runtime: {target_fps: 10, max_queue_frames: 5}
storage: {postgres_dsn: "x", redis_url: "y"}
models:
  detector: {type: rtdetr, engine_path: "", onnx_path: "", conf_threshold: 0.4, iou_threshold: 0.5, classes: {person: 0}}
  reid: {type: osnet_onnx, onnx_path: "", input_size: [128, 256], similarity_threshold: 0.7}
cameras: [{id: a, rtsp_url: "rtsp://h/a"}]
""", encoding="utf-8")
    proc = Processor(load_config(p), detector=_Two(), tracker=_Each(), reid=_OneId(), pose=False, shelf=False, plugins=[_Alerts()])
    [res] = proc.process([Frame("a", 0, 0, None)])
    assert [a.payload.get("person_boxes") for a in res.alerts] == [[[0.0, 0.0, 10.0, 30.0], [5.0, 0.0, 15.0, 40.0]], None]
