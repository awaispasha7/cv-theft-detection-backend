"""The whole chain behind the detector, on scripted detections: tracker -> rules -> alert -> evidence files."""
import json

import numpy as np

from core.alerts.evidence import EvidenceConfig, EvidenceRecorder
from core.config import load_config
from core.runtime.processor import Processor
from core.types import BBox, Detection, Frame
from core.vision.interfaces import Detector

CFG = """
site: {id: t, timezone: UTC}
runtime: {target_fps: 10, max_queue_frames: 5}
storage: {postgres_dsn: "x", redis_url: "y"}
models:
  detector: {type: rtdetr, engine_path: "", onnx_path: "", conf_threshold: 0.35, iou_threshold: 0.5, classes: {person: 0, product: [39]}}
  reid: {type: osnet_onnx, onnx_path: "", input_size: [128, 256], similarity_threshold: 0.7}
alerts: {cooldown_s: 60}
cameras:
  - id: cam
    rtsp_url: "rtsp://x/y"
    rois:
      shelves: [{id: shelf, polygon: [[0,0],[100,0],[100,200],[0,200]]}]
      exits: [{id: door, polygon: [[400,0],[640,0],[640,360],[400,360]]}]
"""


class Scripted(Detector):
    """A shopper stands at the shelf, walks off with a bottle, hides it on the way, and reaches the door."""

    def detect(self, frame):
        raise AssertionError("the processor must use detect_batch")

    def detect_batch(self, frames):
        out = []
        for f in frames:
            t = f.ts_ms / 1000
            dx = max(0.0, t - 2) * 80  # both stand still for 2 s, then move right at 80 px/s
            px = min(40 + dx, 480)
            dets = [
                Detection(0, 0.9, BBox(px, 60, px + 80, 300)),
                Detection(56, 0.9, BBox(300, 300, 360, 350)),  # a chair: not a wanted class
            ]
            if t < 3.5:  # the bottle is carried inside the person's box, then never seen again
                dets.append(Detection(39, 0.8, BBox(60 + dx, 100, 100 + dx, 150)))
            out.append(dets)
        return out


def run(tmp_path, evidence):
    p = tmp_path / "site.yaml"
    p.write_text(CFG, encoding="utf-8")
    rows = []
    proc = Processor(load_config(p), detector=Scripted(), reid=False, evidence=evidence, ledger_sink=rows.append)
    img = np.zeros((360, 640, 3), np.uint8)
    results = [proc.process([Frame("cam", n, n * 100, img)])[0] for n in range(120)]
    return proc, results, rows


def test_hidden_product_still_raises_one_exit_alert_with_evidence(tmp_path):
    rec = EvidenceRecorder(EvidenceConfig(dir=str(tmp_path / "ev"), pre_s=2, post_s=1), threaded=False)
    proc, results, rows = run(tmp_path, rec)
    rec.close()

    types = [e.type for r in results for e in r.events]
    assert [t for t in types if t != "exit"] == ["pick", "concealment_suspected", "exit_risk"]
    assert all(t.class_id in (0, 39) for r in results for t in r.tracks)  # the chair never reaches the tracker

    alerts = proc.alerts.recent()
    assert [(a.type, a.severity) for a in alerts] == [("concealment_suspected", "medium"), ("exit_risk", "high")]
    exit_alert = alerts[-1]
    assert exit_alert.payload["cart_size"] == 1 and exit_alert.payload["concealed"] is True
    assert sum(len(r.alerts) for r in results) == len(alerts)  # each alert surfaced once
    at = next(r for r in results if exit_alert in r.alerts)  # the subject's box at the alert frame
    b = next(t.bbox for t in at.tracks if t.class_id == 0)
    assert exit_alert.payload["person_boxes"] == [[round(v, 1) for v in (b.x1, b.y1, b.x2, b.y2)]]
    for kind in ("snapshot", "clip"):
        assert (tmp_path / "ev" / exit_alert.evidence[kind]).stat().st_size > 0

    actions = [r["action"] for r in rows]
    assert actions[0] == "add" and "close" in actions  # pick recorded, later closed as exited
    json.dumps(rows)  # the ledger rows are plain data


def test_same_run_twice_is_identical(tmp_path):
    def summary():
        _, results, rows = run(tmp_path, None)
        return [(e.type, e.ts_ms, e.subject_id) for r in results for e in r.events], rows

    assert summary() == summary()
