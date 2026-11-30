import itertools
import time
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import av
import numpy as np
import pytest

import core.ingest.multi as multi
import core.ingest.replay as replay
from core.config import CameraConfig, RuntimeConfig, load_config
from core.ingest.multi import MultiCameraIngest
from core.ingest.replay import FileStream, ReplayClock, iter_frames
from core.runtime.processor import Processor
from core.types import BBox, Detection, Track
from core.vision.interfaces import Detector, Tracker
from scripts.replay_offline import run_offline

ROOT = Path(__file__).parents[1]
MEDIA = Path("D:/CV-Theft-Detection/test-media")


def _video(path, fps, n):
    """Tiny flat-gray video; frame i has brightness 20 + 5*i so tests can tell frames apart."""
    with av.open(str(path), "w") as c:
        s = c.add_stream("mpeg4", rate=fps)
        s.width, s.height, s.pix_fmt = 64, 48, "yuv420p"
        s.options = {"qscale": "2"}
        for i in range(n):
            img = np.full((48, 64, 3), 20 + 5 * i, np.uint8)
            for pk in s.encode(av.VideoFrame.from_ndarray(img, format="bgr24")):
                c.mux(pk)
        for pk in s.encode():
            c.mux(pk)
    return str(path)


def _idx(img):
    return round((float(img.mean()) - 18) / 5)


def test_iter_frames_samples_by_presentation_time(tmp_path):
    v = _video(tmp_path / "v.mp4", 30, 45)  # 1.5 s
    got = list(iter_frames(v, 0.0, 10))
    assert [round(p, 3) for p, _ in got] == [round(k / 10, 3) for k in range(15)]
    assert [_idx(img) for _, img in got] == list(range(0, 45, 3))
    # lower file fps than requested: every frame once, none repeated
    assert [_idx(img) for _, img in iter_frames(v, 0.0, 60)] == list(range(45))


def test_iter_frames_skips_the_offset_and_is_deterministic(tmp_path):
    v = _video(tmp_path / "v.mp4", 30, 45)
    got = list(iter_frames(v, 0.55, 10))  # first frame at/after 0.55 s is frame 17 (0.567 s)
    assert _idx(got[0][1]) == 17 and abs(got[0][0] - (17 / 30 - 0.55)) < 1e-9
    assert all(p >= 0 for p, _ in got)
    again = list(iter_frames(v, 0.55, 10))
    assert [p for p, _ in got] == [p for p, _ in again]
    assert all(np.array_equal(a, b) for (_, a), (_, b) in zip(got, again))


def _cams(tmp_path):
    a = _video(tmp_path / "a.mp4", 20, 40)  # 2.0 s, offset 0.5 -> 1.5 s on the timeline
    b = _video(tmp_path / "b.mp4", 30, 36)  # 1.2 s
    cams = [
        CameraConfig(id="a", rtsp_url=a, enabled=True, neighbor_cameras=[], shelves=[], exits=[], start_offset_s=0.5),
        CameraConfig(id="b", rtsp_url=b, enabled=True, neighbor_cameras=[], shelves=[], exits=[]),
    ]
    scene_s = {"a": lambda img: _idx(img) / 20 - 0.5, "b": lambda img: _idx(img) / 30}
    return cams, scene_s


RT = RuntimeConfig(target_fps=10, max_queue_frames=200)
# Speed 2 keeps these tests short while a thread would have to stall 250 ms (0.5 footage s) to lose a frame.


def test_file_streams_share_one_timeline_and_loop_together(tmp_path):
    cams, scene_s = _cams(tmp_path)
    ing = MultiCameraIngest(cams, RT, {"speed": 2, "loop": True, "start_ms": 1000})
    ing.start()
    time.sleep(2.0)  # 4 s of footage: two full loops of the 1.5 s period, part of a third
    assert not ing.finished()
    ing.stop()
    frames = {"a": [], "b": []}
    # not timeout_s=0: poll() can then return None without looking (15.6 ms time.time() tick between its two reads)
    while (f := ing.poll(timeout_s=0.05)) is not None:
        frames[f.camera_id].append(f)

    for cam, fs in frames.items():
        ts = [f.ts_ms for f in fs]
        assert all(0 < d <= 400 for d in np.diff(ts)), (cam, ts)  # strictly increasing, continuous over loops
        assert 2500 in ts and 4000 in ts  # both restart together at start_ms + k * period
    pairs = 0
    for fa in frames["a"]:
        for fb in frames["b"]:
            same_moment = abs(scene_s["a"](fa.image) - scene_s["b"](fb.image)) < 0.01
            if same_moment and abs(fa.ts_ms - fb.ts_ms) < 750:
                assert abs(fa.ts_ms - fb.ts_ms) <= 100
                pairs += 1
    assert pairs >= 24


def test_unsynced_files_loop_on_their_own_length(tmp_path):
    cams, _ = _cams(tmp_path)  # a: 1.5 s after its offset, b: 1.2 s
    synced = MultiCameraIngest(cams, RT, {"loop": True})
    free = MultiCameraIngest(cams, RT, {"loop": True, "sync": False})
    assert [round(synced._streams[c].period_s, 2) for c in "ab"] == [1.5, 1.5]
    assert [round(free._streams[c].period_s, 2) for c in "ab"] == [1.5, 1.2]


def test_without_loop_streams_finish(tmp_path):
    cams, _ = _cams(tmp_path)
    ing = MultiCameraIngest(cams, RT, {"speed": 2, "loop": False, "start_ms": 0})
    ing.start()
    got = {"a": [], "b": []}
    deadline = time.monotonic() + 5
    while not ing.finished() and time.monotonic() < deadline:
        if (f := ing.poll(timeout_s=0.02)) is not None:
            got[f.camera_id].append(f.ts_ms)
    ing.stop()
    assert ing.finished()
    assert got == {"a": list(range(0, 1500, 100)), "b": list(range(0, 1200, 100))}


def test_poll_with_zero_timeout_returns_a_queued_frame(tmp_path, monkeypatch):
    cams, _ = _cams(tmp_path)
    ing = MultiCameraIngest(cams[:1], RT, {"speed": 2, "loop": False, "start_ms": 0})
    ing.start()
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline and ing.status()[0].stats.frames_emitted == 0:
        time.sleep(0.01)
    ing.stop()
    # a wall clock that has always moved on by the next read (what a 15.6 ms tick does now and then)
    ticks = itertools.count()
    monkeypatch.setattr(multi, "time", SimpleNamespace(time=lambda: float(next(ticks)), sleep=time.sleep))
    assert ing.poll(timeout_s=0.0) is not None


def test_poll_batch_returns_newest_frame_per_camera(tmp_path):
    cams, _ = _cams(tmp_path)
    ing = MultiCameraIngest(cams, RT, {"speed": 2, "loop": False, "start_ms": 0})
    ing.start()
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline and [s.stats.frames_emitted for s in ing.status()] != [15, 12]:
        time.sleep(0.02)
    batch = ing.poll_batch(timeout_s=0.1)
    assert [(f.camera_id, f.ts_ms) for f in batch] == [("a", 1400), ("b", 1100)]
    assert ing.poll_batch(timeout_s=0.05) == []  # older queued frames were dropped
    ing.stop()


def _file_cam(cid, path, offset=0.0):
    return CameraConfig(id=cid, rtsp_url=path, enabled=True, neighbor_cameras=[], shelves=[], exits=[],
                        start_offset_s=offset)


def test_poll_batch_gathers_cameras_whose_frames_land_a_few_ms_apart(tmp_path):
    a = _video(tmp_path / "a.mp4", 10, 20)
    b = _video(tmp_path / "b.mp4", 10, 20)
    # offset 0.08: b's frames sit at 0.02, 0.12, ... on the timeline, so they arrive 20 ms after a's
    ing = MultiCameraIngest([_file_cam("a", a), _file_cam("b", b, 0.08)], RT, {"speed": 1, "loop": False})
    ing.start()
    time.sleep(0.3)
    ing.poll_batch(timeout_s=0.2)  # drain
    batches = [ing.poll_batch(timeout_s=0.2) for _ in range(6)]
    ing.stop()
    pairs = [bt for bt in batches if [f.camera_id for f in bt] == ["a", "b"]]
    assert len(pairs) >= 4, [[(f.camera_id, f.ts_ms) for f in bt] for bt in batches]  # ungathered: 0
    assert all(fb.ts_ms - fa.ts_ms == 20 for fa, fb in pairs)


def test_poll_batch_waits_half_an_interval_for_a_silent_camera_then_stops_waiting(tmp_path):
    a = _video(tmp_path / "a.mp4", 10, 30)  # 3 s: the loop period
    b = _video(tmp_path / "b.mp4", 10, 5)  # 0.5 s, then silent until the loop restarts at 3 s
    ing = MultiCameraIngest([_file_cam("a", a), _file_cam("b", b)], RT, {"speed": 1, "loop": True})
    ing.start()
    time.sleep(0.55)
    assert [f.camera_id for f in ing.poll_batch(timeout_s=0.2)] == ["a", "b"]  # b delivered just now

    time.sleep(0.12)  # a has a new frame queued, b is silent but was live within the last second
    t0 = time.perf_counter()
    batch = ing.poll_batch(timeout_s=1.0)
    dt = time.perf_counter() - t0
    assert [f.camera_id for f in batch] == ["a"] and 0.045 <= dt < 0.3  # half of 100 ms, not timeout_s

    time.sleep(1.0)  # b silent for over a second: no longer waited for
    t0 = time.perf_counter()
    batch = ing.poll_batch(timeout_s=1.0)
    dt = time.perf_counter() - t0
    ing.stop()
    assert [f.camera_id for f in batch] == ["a"] and dt < 0.03


class _FarBehind(ReplayClock):
    def now_s(self):
        return 1e6  # every frame is late


def test_a_stream_that_is_always_late_keeps_two_frames_per_footage_second(tmp_path):
    v = _video(tmp_path / "v.mp4", 10, 40)  # 4 s
    clock = _FarBehind(loop=False, start_ms=0)
    clock.start()
    s = FileStream("a", v, 0.0, 10, 200, clock, period_s=4.0)
    s.start()
    got = []
    deadline = time.monotonic() + 5
    while not s.finished() and time.monotonic() < deadline:
        if (f := s.read(timeout_s=0.02)) is not None:
            got.append(f)
    s.stop()
    assert [f.ts_ms for f in got] == list(range(0, 4000, 500))  # still footage-based, so cameras stay in sync
    assert [_idx(f.image) for f in got] == list(range(0, 40, 5))
    assert s.stats().frames_decoded == 40


def test_stop_is_prompt_while_a_stream_lags(monkeypatch):
    img = np.zeros((4, 4, 3), np.uint8)

    def endless(path, start_offset_s, fps):  # a long file that decodes slower than the clock
        n = 0
        while True:
            time.sleep(0.001)
            yield n / fps, img
            n += 1

    monkeypatch.setattr(replay, "iter_frames", endless)
    clock = _FarBehind(loop=True, start_ms=0)
    clock.start()
    s = FileStream("a", "endless.mp4", 0.0, 10, 1000, clock, period_s=1e9)
    s.start()
    time.sleep(0.2)
    t0 = time.monotonic()
    s.stop()
    assert time.monotonic() - t0 < 0.5  # not the 2 s join timeout
    decoded = s.stats().frames_decoded
    time.sleep(0.1)
    assert s.stats().frames_decoded == decoded  # the thread really ended
    assert 0 < s.stats().frames_emitted < decoded


class ScriptedDetector(Detector):
    """A person next to a product that is on the top-half shelf, off it for 0.7 s of footage, then back for good.

    The footage time comes from the frame content (brightness = file frame number), per camera.
    """

    def __init__(self, scene_s):
        self.scene_s = scene_s  # camera_id -> image -> footage seconds

    def detect(self, frame):
        y = 36 if 0.25 <= self.scene_s[frame.camera_id](frame.image) < 0.95 else 10
        return [
            Detection(class_id=0, score=0.9, bbox=BBox(30, 10, 40, 46)),
            Detection(class_id=39, score=0.9, bbox=BBox(20, y - 4, 28, y + 4)),
        ]


class ClassTracker(Tracker):
    def update(self, frame, detections):
        return [
            Track(camera_id=frame.camera_id, track_id=d.class_id + 1, class_id=d.class_id, bbox=d.bbox, score=d.score,
                  ts_ms=frame.ts_ms)
            for d in detections
        ]


def _replay_cfg(tmp_path, cams, models="", reid=""):
    lines = [
        "site: {id: t, timezone: UTC}",
        "runtime: {target_fps: 10, max_queue_frames: 5}",
        'storage: {postgres_dsn: "x", redis_url: "y"}',
        "models:",
        f'  detector: {{type: rtdetr, engine_path: "", onnx_path: "{models}", conf_threshold: 0.35, iou_threshold: 0.5,'
        " classes: {person: 0, product: [39, 40, 41]}}",
        f'  reid: {{type: osnet_onnx, onnx_path: "{reid}", input_size: [128, 256], similarity_threshold: 0.7}}',
        "cameras:",
    ]
    for cid, path, off in cams:
        lines.append(f'  - {{id: {cid}, rtsp_url: "{Path(path).as_posix()}", start_offset_s: {off},'
                     " rois: {shelves: [{id: s, polygon: [[0,0],[64,0],[64,24],[0,24]]}]}}")
    p = tmp_path / "site.yaml"
    p.write_text("\n".join(lines), encoding="utf-8")
    return load_config(p)


def test_offline_replay_is_deterministic(tmp_path):
    # Off the shelf 0.3-0.9 s, back on from 1.0 s: longer than BehaviorRules' pick (300 ms) and return (500 ms)
    # dwell, and the footage runs on well past 1.8 s, so the run holds a real pick and a real return.
    a = _video(tmp_path / "a.mp4", 10, 40)  # 4 s, offset 0.5 -> 3.5 s on the timeline
    b = _video(tmp_path / "b.mp4", 15, 36)  # 2.4 s
    cfg = _replay_cfg(tmp_path, [("a", a, 0.5), ("b", b, 0)])
    cfg = replace(cfg, raw={**cfg.raw, "behavior": {"min_person_h": 0}})  # 48-line frames: the 36 px person is not small
    scene_s = {"a": lambda img: _idx(img) / 10 - 0.5, "b": lambda img: _idx(img) / 15}

    def processor():
        return Processor(cfg, detector=ScriptedDetector(scene_s), tracker=ClassTracker(), reid=False)

    r1, r2 = list(run_offline(cfg, processor(), fps=10, start_ms=5000)), list(run_offline(cfg, processor(), fps=10, start_ms=5000))
    events = [e for r in r1 for e in r.events]
    assert events == [e for r in r2 for e in r.events]
    assert {"pick", "return"} <= {e.type for e in events}
    assert [(r.frame.camera_id, r.frame.ts_ms) for r in r1][:4] == [("a", 5000), ("b", 5000), ("a", 5100), ("b", 5100)]
    assert sum(r.frame.camera_id == "a" for r in r1) == 35 and sum(r.frame.camera_id == "b" for r in r1) == 24
    assert len(list(run_offline(cfg, processor(), fps=10, seconds=0.5))) == 10


def test_offline_smoke_with_real_models(tmp_path):
    det, reid = ROOT / "models" / "rtdetr_r50vd.onnx", ROOT / "models" / "osnet_x1_0.onnx"
    vids = [MEDIA / f"{n}-detection.mp4" for n in ("bottle", "people", "store-aisle")]
    if not (det.exists() and reid.exists() and all(v.exists() for v in vids)):
        pytest.skip("models/ or test-media/ missing")
    import onnxruntime as ort

    if "CUDAExecutionProvider" not in ort.get_available_providers():
        pytest.skip("no CUDA provider (rtdetr_r50vd.onnx only loads on the GPU)")
    cfg = _replay_cfg(tmp_path, [(f"cam_{i}", v, 0) for i, v in enumerate(vids, 1)], det.as_posix(), reid.as_posix())
    p = Processor(cfg)
    results = list(run_offline(cfg, p, fps=10, seconds=3))
    assert len(results) == 30 * len(vids)
    assert sum(len(r.tracks) for r in results) > 0
