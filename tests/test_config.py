from pathlib import Path

from core.config import load_config
from core.events.engine import EventEngine, EventPlugin
from core.types import Event, Frame

ROOT = Path(__file__).parents[1]

NEW_STYLE = """
site: {id: t, timezone: UTC}
runtime: {target_fps: 10, max_queue_frames: 5}
storage: {postgres_dsn: "x", redis_url: "y"}
models:
  detector: {type: rtdetr, engine_path: "", onnx_path: "", conf_threshold: 0.35, iou_threshold: 0.5, classes: {person: 0}}
  reid: {type: osnet_onnx, onnx_path: "", input_size: [128, 256], similarity_threshold: 0.7}
tracker: {low_thresh: 0.1}
cameras:
  - id: a
    source: "D:/footage/ch1.mp4"
    start_offset_s: 2.5
    rois:
      checkouts: [{id: till, polygon: [[0,0],[1,0],[1,1]]}]
  - id: b
    rtsp_url: "rtsp://user:pass@host/stream"
"""


# The sample config exactly as it was before the optional keys existed.
OLD_STYLE = """
site: {id: demo_site, timezone: UTC}
runtime: {target_fps: 10, max_queue_frames: 5}
storage: {postgres_dsn: "postgresql+psycopg2://cv:cv@localhost:5432/cv", redis_url: "redis://localhost:6379/0"}
models:
  detector: {type: rtdetr, engine_path: "", onnx_path: "", conf_threshold: 0.35, iou_threshold: 0.5, classes: {person: 0, product: [39, 40, 41]}}
  reid: {type: osnet_onnx, onnx_path: "", input_size: [128, 256], similarity_threshold: 0.55}
cameras:
  - id: cam_1
    rtsp_url: "rtsp://user:pass@ip/stream"
    enabled: true
    neighbor_cameras: [cam_2]
    rois:
      shelves: [{id: shelf_a, polygon: [[100,200],[500,200],[500,400],[100,400]]}]
      exits: [{id: exit_a, polygon: [[900,0],[1280,0],[1280,720],[900,720]]}]
"""


def test_old_config_still_loads(tmp_path):
    p = tmp_path / "old.yaml"
    p.write_text(OLD_STYLE, encoding="utf-8")
    cfg = load_config(p)
    cam = cfg.cameras[0]
    assert cam.shelves[0].id == "shelf_a" and cam.exits[0].id == "exit_a"
    assert cam.checkouts == [] and cam.start_offset_s == 0.0 and not cam.is_file
    assert cfg.runtime.tensorrt is False and cfg.section("tracker") == {}


def test_shipped_sample_configs_load():
    for name in ("site.sample.yaml", "replay.sample.yaml"):
        cfg = load_config(ROOT / "configs" / name)
        assert cfg.cameras and all(c.id for c in cfg.cameras)
    replay = load_config(ROOT / "configs" / "replay.sample.yaml")
    assert all(c.is_file for c in replay.cameras)
    assert replay.cameras[-1].checkouts[0].id == "demo_till"


def test_new_optional_keys(tmp_path):
    p = tmp_path / "site.yaml"
    p.write_text(NEW_STYLE, encoding="utf-8")
    cfg = load_config(p)
    a, b = cfg.cameras
    assert a.is_file and a.start_offset_s == 2.5 and a.checkouts[0].id == "till"
    assert not b.is_file and b.enabled
    assert cfg.section("tracker") == {"low_thresh": 0.1}


def test_unknown_section_is_named_known_ones_are_quiet(tmp_path, capsys):
    p = tmp_path / "site.yaml"
    p.write_text(NEW_STYLE + "behaviour: {checkout_min_dwell_s: 9}\n", encoding="utf-8")
    load_config(p)
    for name in ("site.sample.yaml", "replay.sample.yaml"):
        load_config(ROOT / "configs" / name)
    assert capsys.readouterr().out == "WARNING: unknown config section 'behaviour' (ignored)\n"


def test_tracks_only_plugin_still_works_through_the_engine():
    class P(EventPlugin):
        def on_tracks(self, frame, tracks):
            yield Event(type="seen", ts_ms=frame.ts_ms, camera_id=frame.camera_id, subject_id=None, payload={})

    frame = Frame(camera_id="a", frame_id=0, ts_ms=5, image=None)
    assert [e.type for e in EventEngine([P()]).process(frame, [])] == ["seen"]


def test_env_vars_in_camera_urls_are_expanded_and_masked(tmp_path, monkeypatch):
    from core.config import mask_urls

    monkeypatch.setenv("DVR_USER", "u")
    monkeypatch.setenv("DVR_PASS", "s3cret")
    text = (Path(__file__).parents[1] / "configs" / "site.sample.yaml").read_text(encoding="utf-8")
    p = tmp_path / "site.yaml"
    p.write_text(text, encoding="utf-8")
    url = load_config(p).cameras[0].rtsp_url
    assert url.startswith("rtsp://u:s3cret@192.0.2.10:554/")
    assert "s3cret" not in mask_urls(url) and mask_urls(url).startswith("rtsp://u:***@")


def test_only_braced_vars_are_expanded(tmp_path, monkeypatch):
    monkeypatch.setenv("X", "BAD")
    monkeypatch.setenv("DVR_PASS", "s3cret")
    text = (Path(__file__).parents[1] / "configs" / "site.sample.yaml").read_text(encoding="utf-8")
    text = text.replace("${DVR_USER}:${DVR_PASS}", "u:pa$word%X%${DVR_PASS}", 1)
    p = tmp_path / "site.yaml"
    p.write_text(text, encoding="utf-8")
    assert load_config(p).cameras[0].rtsp_url.startswith("rtsp://u:pa$word%X%s3cret@")
