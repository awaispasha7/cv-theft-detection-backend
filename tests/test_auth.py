"""API key, masked / validated /config, ${VAR} expansion (the client fixture sends the key by default)."""
import pytest

from tests.test_api import KEY, ROOT, TestClient, client  # noqa: F401  (client is a fixture)

EV = "/evidence/20260101/1_a_000001_cam.jpg"
PROTECTED = ["/cameras/status", "/events/recent", "/events/stream", "/alerts/recent", "/config",
             "/debug/tracks/c", "/cameras/c/mjpeg", EV]


@pytest.fixture()
def anon(client):
    return TestClient(client.app)


@pytest.mark.parametrize("path", PROTECTED)
def test_401_without_or_with_wrong_key(anon, path):
    for r in (anon.get(path), anon.get(path, headers={"Authorization": "Bearer nope"}), anon.get(path + "?token=nope")):
        assert r.status_code == 401 and r.headers["www-authenticate"] == "Bearer"


def test_put_config_401_without_key(anon):
    assert anon.put("/config", json={"yaml": "a: 1"}).status_code == 401


def test_header_and_get_query_token_work(anon, client):
    assert client.get(EV).status_code == 200
    r = anon.get(f"{EV}?token={KEY}")
    assert r.status_code == 200 and r.content == b"jpegbytes"


def test_query_token_is_refused_on_put(anon, client):
    body = {"yaml": (ROOT / "configs" / "site.sample.yaml").read_text(encoding="utf-8")}
    assert anon.put(f"/config?token={KEY}", json=body).status_code == 401
    assert client.put("/config", json=body).status_code == 200


def test_root_and_health_are_open_and_hold_no_secret(anon):
    assert anon.get("/").status_code == 200
    r = anon.get("/health")
    assert r.status_code == 200 and KEY not in r.text and "config_path" not in r.text


def test_get_config_masks_every_password(client):
    import services.api.main as main

    yaml = main.Path(main.CONFIG_PATH).read_text(encoding="utf-8")
    main.Path(main.CONFIG_PATH).write_text(
        yaml + "\n# rtsp://a:Zq9pw1@h/x http://b:Xk@7pw@h2/y\n", encoding="utf-8")
    got = client.get("/config").json()["yaml"]
    assert "Zq9pw1" not in got and "Xk@7pw" not in got and "rtsp://a:***@h/x" in got and "http://b:***@h2/y" in got


def test_put_config_refusals_write_nothing(client):
    import services.api.main as main

    path = main.Path(main.CONFIG_PATH)
    before = path.read_text(encoding="utf-8")
    good = (ROOT / "configs" / "site.sample.yaml").read_text(encoding="utf-8")
    for bad in ["a: [unclosed", "site: {id: x}", good.replace("${DVR_PASS}", "***", 1).replace("${DVR_USER}:***", "u:***", 1)]:
        assert client.put("/config", json={"yaml": bad}).status_code == 400
    assert client.put("/config", content="plain text", headers={"content-type": "text/plain"}).status_code == 422
    assert path.read_text(encoding="utf-8") == before
    assert client.put("/config", json={"yaml": good}).status_code == 200
    assert path.read_text(encoding="utf-8") == good


def test_limits_are_bounded(client):
    assert client.get("/alerts/recent?limit=0").status_code == 422
    assert client.get("/events/recent?limit=100000").status_code == 422


def test_key_file_is_created_once_and_reused(tmp_path, monkeypatch):
    import services.api.main as main

    monkeypatch.delenv("API_TOKEN", raising=False)
    monkeypatch.setattr(main, "DATA_DIR", tmp_path / "d")
    monkeypatch.setattr(main, "_API_TOKEN", None)
    k = main.api_token()
    f = tmp_path / "d" / "api_token.txt"
    assert len(k) >= 40 and f.read_text(encoding="utf-8").strip() == k
    monkeypatch.setattr(main, "_API_TOKEN", None)  # a restart
    assert main.api_token() == k
    monkeypatch.setenv("API_TOKEN", "from-env")
    monkeypatch.setattr(main, "_API_TOKEN", None)
    assert main.api_token() == "from-env"


def test_key_is_never_logged(tmp_path, monkeypatch, capsys):
    import services.api.main as main

    monkeypatch.delenv("API_TOKEN", raising=False)
    monkeypatch.setattr(main, "DATA_DIR", tmp_path)
    monkeypatch.setattr(main, "_API_TOKEN", None)
    k = main.api_token()
    out = capsys.readouterr().out
    assert "api_token.txt" in out and k not in out


def test_key_file_exists_after_startup_without_a_request(tmp_path, monkeypatch, client):
    import services.api.main as main

    monkeypatch.delenv("API_TOKEN", raising=False)
    monkeypatch.setattr(main, "DATA_DIR", tmp_path / "d2")
    monkeypatch.setattr(main, "_API_TOKEN", None)
    with TestClient(main.app):
        f = tmp_path / "d2" / "api_token.txt"
        assert f.exists()
        k = f.read_text(encoding="utf-8").strip()
    monkeypatch.setattr(main, "_API_TOKEN", None)
    assert main.api_token() == k  # a second resolution reads the same file


def test_access_log_masks_the_token():
    import logging

    import services.api.main as main

    rec = logging.LogRecord("uvicorn.access", logging.INFO, "", 0, '%s - "%s %s HTTP/%s" %d',
                            ("1.2.3.4:5", "GET", f"/evidence/a.jpg?x=1&token={KEY}&y=2", "1.1", 200), None)
    for f in logging.getLogger("uvicorn.access").filters:
        f.filter(rec)
    out = rec.getMessage()
    assert KEY not in out and "token=***&y=2" in out and main.api_token  # other params kept
