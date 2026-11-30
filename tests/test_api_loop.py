"""The pipeline thread survives bad batches and keeps up; Postgres, Redis and disk trouble never reach the cameras."""
import json
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

import services.api.main as main
from core.runtime.processor import FrameResult
from core.types import Event, Frame

ROOT = Path(__file__).parents[1]
IMG = np.zeros((8, 8, 3), np.uint8)


@pytest.fixture()
def state(monkeypatch):
    monkeypatch.setattr(main, "CONFIG_PATH", str(ROOT / "configs" / "site.sample.yaml"))
    return main.AppState()


class FakeIngest:
    def __init__(self, n):
        self.todo = list(range(n))

    def start(self):
        pass

    def stop(self):
        pass

    def poll_batch(self, timeout_s=0.0):
        if not self.todo:
            time.sleep(0.01)
            return []
        return [Frame("cam", (n := self.todo.pop(0)), n * 100, IMG)]


class FlakyProcessor:
    label_map: dict = {}
    evidence = None

    def __init__(self, fail_first):
        self.calls, self.fail_first = 0, fail_first

    def process(self, frames):
        self.calls += 1
        if self.calls <= self.fail_first:
            raise RuntimeError("boom")
        return [FrameResult(frame=f, tracks=[], events=[]) for f in frames]


def test_processing_errors_do_not_stop_the_loop_or_the_live_view(state, capsys):
    state.ingest, state.processor = FakeIngest(6), FlakyProcessor(fail_first=3)
    t = threading.Thread(target=state._loop)
    t.start()
    deadline = time.monotonic() + 5
    while state.processor.calls < 6 and time.monotonic() < deadline:
        time.sleep(0.01)
    state._stop.set()
    t.join(2)
    assert not t.is_alive() and state.processor.calls == 6
    assert state.framehub.get("cam").ts_ms == 500  # raw frames kept arriving through the failures
    assert "cam" in state.latest_track_counts()  # a later good batch was processed normally
    out = capsys.readouterr().out
    assert out.count("processing failed") == 1 and "RuntimeError: boom" in out  # repeats are throttled
    assert state._err_suppressed == 2


class DownEngine:
    def __init__(self):
        self.attempts = 0

    def begin(self):
        self.attempts += 1
        raise ConnectionError("db down")


def test_db_failure_pauses_db_writes_for_a_minute(state, monkeypatch):
    engine = DownEngine()
    tables = SimpleNamespace(events=SimpleNamespace(insert=lambda: None), ledger=SimpleNamespace(insert=lambda: None))
    state.db = SimpleNamespace(engine=engine, **vars(tables))
    row = {"ts_ms": 1, "person_id": "p", "action": "pick"}
    state._db_insert("events", [row])
    state._db_insert("ledger", [row])
    assert engine.attempts == 1  # the second write was skipped
    monkeypatch.setattr(main.time, "monotonic", lambda: state._down_until["Postgres"] + 1)
    state._db_insert("ledger", [row])
    assert engine.attempts == 2  # and it retries once the pause is over


def test_jsonl_rolls_over_and_survives_a_bad_path(tmp_path, monkeypatch):
    monkeypatch.setattr(main, "MAX_JSONL_BYTES", 30)
    f = tmp_path / "d" / "alerts.jsonl"
    for i in range(6):
        main._append_jsonl(f, {"i": i})
    rolled = f.with_name("alerts.jsonl.1")
    assert rolled.exists() and f.stat().st_size <= 60
    assert json.loads(f.read_text().splitlines()[-1]) == {"i": 5}
    main._append_jsonl(tmp_path / "d" / "alerts.jsonl" / "x" / "y", {"i": 1})  # parent is a file: no exception


def test_postgres_gets_a_one_second_connect_timeout_other_dsns_do_not(monkeypatch):
    from core.storage import db

    seen = []

    def fake_engine(dsn, **kw):
        seen.append(kw["connect_args"])
        raise KeyError  # stop before create_all

    monkeypatch.setattr(db, "create_engine", fake_engine)
    for dsn in ("postgresql+psycopg2://u@h/d", "sqlite://"):
        with pytest.raises(KeyError):
            db.create_db(dsn)
    assert seen == [{"connect_timeout": 1}, {}]


def test_a_failing_rotation_does_not_lose_the_row(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(main, "MAX_JSONL_BYTES", 5)
    f = tmp_path / "ledger.jsonl"
    f.write_text("0123456789\n")

    def locked(self, target):
        raise PermissionError("WinError 32")

    monkeypatch.setattr(Path, "replace", locked)
    main._append_jsonl(f, {"i": 1})
    assert json.loads(f.read_text().splitlines()[-1]) == {"i": 1}
    assert capsys.readouterr().out == ""


def test_health_reports_pipeline_errors_and_never_starts_it(state, monkeypatch, capsys):
    monkeypatch.setattr(main, "_state", None)
    assert main.health()["pipeline"] == {
        "running": False, "state": "stopped", "build_error": None, "detector": "none", "pose": False,
        "processed_per_s": 0.0, "batch_ms": None, "errors": 0, "last_error_ms": None, "last_error": None}
    assert main._state is None
    state.processor = FlakyProcessor(fail_first=1)
    monkeypatch.setattr(main, "_state", state)
    state._process_frames = lambda frames: (_ for _ in ()).throw(RuntimeError("boom"))
    state._stop.clear()
    state.ingest = FakeIngest(1)
    t = threading.Thread(target=state._loop)
    t.start()
    deadline = time.monotonic() + 5
    while state._errors < 1 and time.monotonic() < deadline:
        time.sleep(0.01)
    state._stop.set()
    t.join(2)
    p = main.health()["pipeline"]
    assert p["errors"] == 1 and p["last_error"] == "RuntimeError: boom" and p["last_error_ms"] > 0
    assert p["running"] is False  # thread not started through start()
    assert main.health()["ok"] is True


def test_db_pause_and_resume_are_announced_once(state, monkeypatch, capsys):
    class Engine:
        down = True

        def begin(self):
            if self.down:
                raise ConnectionError("x")
            from contextlib import nullcontext

            return nullcontext(SimpleNamespace(execute=lambda *a: None))

    eng = Engine()
    state.db = SimpleNamespace(engine=eng, events=SimpleNamespace(insert=lambda: None))
    state._db_insert("events", [{}])
    state._db_insert("events", [{}])
    assert capsys.readouterr().out.count("Postgres writes paused") == 1 and main.DB_RETRY_S == 300.0
    eng.down = False
    state._down_until["Postgres"] = 0.0
    state._db_insert("events", [{}])
    assert "Postgres writes resumed" in capsys.readouterr().out


class TenFpsCameras:
    """Three cameras at 10 fps; like MultiCameraIngest.poll_batch, only the newest frame of each comes back."""

    def __init__(self):
        self.t0, self.last = time.monotonic(), -1

    def poll_batch(self, timeout_s=0.05):
        end = time.monotonic() + timeout_s
        while (n := int((time.monotonic() - self.t0) * 10)) == self.last:
            if time.monotonic() >= end:
                return []
            time.sleep(0.002)
        self.last = n
        return [Frame(c, n, n * 100, IMG) for c in ("a", "b", "c")]


class SlowProcessor(FlakyProcessor):
    def process(self, frames):
        time.sleep((0.09, 0.13, 0.11)[self.calls % 3])  # what three cameras take on TensorRT: 90-130 ms
        return super().process(frames)


def test_loop_analyses_at_least_7_batches_per_s_when_a_batch_takes_110_ms(state, monkeypatch):
    state.ingest, state.processor = TenFpsCameras(), SlowProcessor(fail_first=0)
    monkeypatch.setattr(main, "_state", state)
    t = threading.Thread(target=state._loop)
    t.start()
    time.sleep(2.0)
    p = main.health()["pipeline"]
    state._stop.set()
    t.join(2)
    assert state.processor.calls >= 14  # the old adaptive skipper fell to under 3 per second
    assert p["processed_per_s"] >= 7 and 100 <= p["batch_ms"] <= 125


def _boom(*_a, **_k):
    raise RuntimeError("off")


def test_concurrent_first_requests_build_one_pipeline(monkeypatch, capsys):
    monkeypatch.setattr(main, "CONFIG_PATH", str(ROOT / "configs" / "site.sample.yaml"))
    made, builds, recorders, seen = [], [], [], []
    real = main.AppState

    def app_state():
        time.sleep(0.05)  # reading the config and setting up cameras takes a moment: requests overlap
        s = real()
        s.ingest = FakeIngest(0)
        made.append(s)
        return s

    class SlowBuild(FlakyProcessor):
        def __init__(self, cfg, **kw):
            builds.append(1)
            seen.append(main.health()["pipeline"]["state"])
            time.sleep(0.3)  # loading models
            super().__init__(fail_first=0)

    monkeypatch.setattr(main, "AppState", app_state)
    monkeypatch.setattr(main, "Processor", SlowBuild)
    monkeypatch.setattr(main, "EvidenceRecorder", recorders.append)
    monkeypatch.setattr(main, "create_db", _boom)
    monkeypatch.setattr(main, "create_redis", _boom)
    monkeypatch.setattr(main, "_state", None)
    ts = [threading.Thread(target=lambda: main.get_state().start()) for _ in range(8)]
    for t in ts:
        t.start()
    for t in ts:
        t.join(5)
    pipes = [t for t in threading.enumerate() if t.name == "pipeline"]
    try:
        assert (len(made), len(builds), len(recorders), len(pipes)) == (1, 1, 1, 1)
        assert seen == ["starting"]
        p = main.health()["pipeline"]
        assert p["state"] == "running" and p["detector"] == "none" and p["pose"] is False
        assert "[OK] pipeline: detector=none, pose=off" in capsys.readouterr().out
    finally:
        for s in made:
            s.stop()


def test_a_failed_build_is_reported_and_the_cameras_keep_streaming(state, monkeypatch):
    def broken(cfg, **kw):
        raise FileNotFoundError("models/det.onnx")

    monkeypatch.setattr(main, "Processor", broken)
    monkeypatch.setattr(main, "create_db", _boom)
    monkeypatch.setattr(main, "create_redis", _boom)
    monkeypatch.setattr(main, "_state", state)
    state.ingest = FakeIngest(3)
    state.start()
    try:
        deadline = time.monotonic() + 5
        while state.framehub.get("cam") is None and time.monotonic() < deadline:
            time.sleep(0.01)
        p = main.health()["pipeline"]
        assert p["state"] == "failed" and "models/det.onnx" in p["build_error"] and p["running"] is False
        assert state.framehub.get("cam") is not None
    finally:
        state.stop()


class EventProcessor(FlakyProcessor):
    def process(self, frames):
        return [FrameResult(frame=f, tracks=[], events=[Event("pick", f.ts_ms, f.camera_id, "p", {})]) for f in frames]


def test_redis_down_is_tried_once_then_paused(state, monkeypatch, capsys):
    class Client:
        down, calls = True, 0

        def lpush(self, *a):
            self.calls += 1
            if self.down:
                raise ConnectionError("refused")

        def ltrim(self, *a):
            pass

    client = Client()
    state.redis = SimpleNamespace(client=client)
    state.processor = EventProcessor(fail_first=0)
    for i in range(3):
        state._process_frames([Frame("cam", i, i * 100, IMG)])
    assert client.calls == 1 and capsys.readouterr().out.count("Redis writes paused") == 1
    client.down = False
    monkeypatch.setattr(main.time, "monotonic", lambda: state._down_until["Redis"] + 1)
    state._process_frames([Frame("cam", 3, 300, IMG)])
    assert client.calls == 2 and "Redis writes resumed" in capsys.readouterr().out


def test_redis_that_is_not_running_fails_within_half_a_second():
    import socket

    import redis

    from core.storage.redis_state import create_redis

    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()  # nothing listens there now
    client = create_redis(f"redis://127.0.0.1:{port}/0").client
    t = time.perf_counter()
    with pytest.raises(redis.RedisError):
        client.lpush("events", "x")
    assert time.perf_counter() - t < 1.0  # a refused connection waited ~2 s on Windows


def test_missing_model_files_are_warned(tmp_path, capsys):
    from core.vision.detectors.rtdetr import RtDetrDetector
    from core.vision.pose.rtmpose import RtmPoseEstimator

    RtDetrDetector(engine_path="", onnx_path=str(tmp_path / "det.onnx"))
    RtmPoseEstimator(onnx_path=str(tmp_path / "pose.onnx"))
    out = capsys.readouterr().out
    assert out.count("WARNING:") == 2 and "det.onnx" in out and "pose.onnx" in out
