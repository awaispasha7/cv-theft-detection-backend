"""The API module imports and serves the endpoints that need no cameras or models."""
import os
import time
import warnings
from pathlib import Path

import pytest

with warnings.catch_warnings():  # starlette's TestClient import trips an anyio deprecation (third party)
    warnings.filterwarnings("ignore", message="The anyio.abc.BlockingPortal", category=DeprecationWarning)
    from fastapi.testclient import TestClient

ROOT = Path(__file__).parents[1]
KEY = "test-key-123"


@pytest.fixture()
def client(tmp_path, monkeypatch):
    cfg = (ROOT / "configs" / "site.sample.yaml").read_text(encoding="utf-8")
    cfg += f'\nevidence:\n  dir: "{(tmp_path / "ev").as_posix()}"\n'
    p = tmp_path / "site.yaml"
    p.write_text(cfg, encoding="utf-8")
    monkeypatch.setenv("CONFIG_PATH", str(p))
    monkeypatch.setenv("CV_AUTOSTART", "0")  # no cameras, models or threads at app start-up
    monkeypatch.setenv("API_TOKEN", KEY)

    import services.api.main as main

    monkeypatch.setattr(main, "CONFIG_PATH", str(p))
    monkeypatch.setattr(main, "_state", None)
    monkeypatch.setattr(main, "_API_TOKEN", None)
    (tmp_path / "ev" / "20260101").mkdir(parents=True)
    (tmp_path / "ev" / "20260101" / "1_a_000001_cam.jpg").write_bytes(b"jpegbytes")
    (tmp_path / "secret.txt").write_text("no", encoding="utf-8")
    return TestClient(main.app, headers={"Authorization": f"Bearer {KEY}"})


def test_health_and_root_list_the_endpoints(client):
    assert client.get("/health").json()["ok"] is True
    assert client.get("/").json()["endpoints"]["alerts"] == "/alerts/recent"


def test_evidence_files_are_served(client):
    r = client.get("/evidence/20260101/1_a_000001_cam.jpg")
    assert r.status_code == 200 and r.content == b"jpegbytes"
    assert client.get("/evidence/20260101/missing.mp4").status_code == 404


@pytest.mark.parametrize(
    "path",
    ["../secret.txt", "..%2Fsecret.txt", "%2e%2e/secret.txt", "20260101/../../secret.txt", "..\\secret.txt",
     os.path.splitdrive(str(ROOT))[0] + "/Windows/win.ini", "/etc/passwd"],
)
def test_evidence_cannot_leave_its_folder(client, path):
    r = client.get(f"/evidence/{path}")
    assert r.status_code == 404 and b"no" != r.content


@pytest.mark.parametrize(
    "path",
    ["//host/share/x.jpg", "%5C%5Chost%5Cshare%5Cx.jpg", "%5C%5Chost%5Cshare%5Cx.jpg".replace("%5C", "\\"),
     "C:/Windows/win.ini", "C:%5Cwin.ini", "20260101/../../secret.txt", "..%5Csecret.txt", "%5Cwin.ini"],
)
def test_evidence_rejects_unc_drive_and_dotdot_before_any_filesystem_call(client, monkeypatch, path):
    def boom(*_a, **_k):
        raise AssertionError("filesystem reached")

    monkeypatch.setattr(Path, "resolve", boom)
    assert client.get(f"/evidence/{path}").status_code == 404


def _serve(main, monkeypatch, processor):
    state = main.AppState()
    state.start = lambda: None  # no cameras, models or threads in tests
    state.processor = processor
    monkeypatch.setattr(main, "_state", state)


def test_alerts_recent_is_newest_first(client, monkeypatch):
    from types import SimpleNamespace

    import services.api.main as main
    from core.alerts.manager import AlertManager
    from core.types import Event

    alerts = AlertManager()
    for i, subject in enumerate(["p1", "p2", "p3"]):
        alerts.offer(Event("exit_unpaid", i * 1000, "cam", subject, {"severity": "high"}))
    _serve(main, monkeypatch, SimpleNamespace(alerts=alerts))
    got = client.get("/alerts/recent").json()
    assert [a["subject_id"] for a in got] == ["p3", "p2", "p1"]
    assert len(client.get("/alerts/recent?limit=2").json()) == 2


def test_snapshot_is_the_latest_annotated_frame_else_raw_else_404(client, monkeypatch):
    import io

    import numpy as np
    from PIL import Image

    import services.api.main as main

    _serve(main, monkeypatch, None)
    assert client.get("/cameras/cam1/snapshot.jpg").status_code == 404
    main._state.framehub.set("cam1", 1, np.zeros((24, 32, 3), np.uint8))  # raw only: black
    r = client.get("/cameras/cam1/snapshot.jpg")
    assert r.status_code == 200 and r.headers["content-type"] == "image/jpeg"
    assert Image.open(io.BytesIO(r.content)).size == (32, 24)
    main._state.ann_framehub.set("cam1", 2, np.full((24, 32, 3), 255, np.uint8))  # annotated wins: white
    px = np.asarray(Image.open(io.BytesIO(client.get("/cameras/cam1/snapshot.jpg").content)))
    assert px.mean() > 200
    assert client.get("/cameras/cam1/snapshot.jpg", headers={"Authorization": ""}).status_code == 401


def test_alerts_recent_is_empty_without_a_processor(client, monkeypatch):
    import services.api.main as main

    _serve(main, monkeypatch, None)
    assert client.get("/alerts/recent").json() == []


def test_evidence_nul_byte_in_path_is_404_not_500(client):
    assert client.get("/evidence/a%00b").status_code == 404


class _Cameras:
    def __init__(self, *_a):
        pass

    def start(self):
        pass

    def stop(self):
        pass

    def poll_batch(self, timeout_s=0.05):
        time.sleep(timeout_s)
        return []


def test_pipeline_starts_with_the_app_in_the_background(client, monkeypatch):
    import services.api.main as main

    class SlowModels:  # model loading
        evidence = None

        def __init__(self, cfg, **kw):
            time.sleep(0.5)

    monkeypatch.setattr(main, "MultiCameraIngest", _Cameras)
    monkeypatch.setattr(main, "Processor", SlowModels)
    monkeypatch.setattr(main, "EvidenceRecorder", lambda cfg: None)
    monkeypatch.setattr(main, "create_db", lambda dsn: None)
    monkeypatch.setattr(main, "create_redis", lambda url: None)
    with client:  # CV_AUTOSTART=0: nothing starts
        assert main._state is None and client.get("/health").json()["pipeline"]["state"] == "stopped"
    monkeypatch.delenv("CV_AUTOSTART")
    with client:
        t = time.monotonic()
        assert client.get("/health").json()["pipeline"]["state"] == "starting"  # answers while models load
        assert time.monotonic() - t < 0.3
        while client.get("/health").json()["pipeline"]["state"] != "running" and time.monotonic() - t < 5:
            time.sleep(0.02)
        assert client.get("/health").json()["pipeline"]["state"] == "running"
        loop = main._state._thread
    assert not loop.is_alive()  # stopped with the app


def test_health_errors_hide_url_passwords():
    import threading

    import services.api.main as main

    class S:  # only what pipeline_status reads
        processor = None
        _thread = None
        _start_lock = threading.Lock()
        _build_error = "open rtsp://u:SECRETPW@10.0.0.5/x failed"
        _loop_t0 = time.monotonic()
        _batch_end = []
        _batch_ms = []
        _errors = 1
        _last_error = (5.0, "bad rtsp://u:SECRETPW@10.0.0.5/x")

    out = main.AppState.pipeline_status(S())
    assert "SECRETPW" not in str(out) and "***" in out["build_error"] and "***" in out["last_error"]
