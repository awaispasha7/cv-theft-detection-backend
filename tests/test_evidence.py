import json
import os
import threading
from dataclasses import replace

import av
import cv2
import numpy as np

from core.alerts.evidence import EvidenceConfig, EvidenceRecorder
from core.types import Alert, BBox, Frame

PRE, POST = 2, 1


def rec(tmp_path, **kw):
    cfg = EvidenceConfig(dir=str(tmp_path), pre_s=PRE, post_s=POST, **kw)
    return EvidenceRecorder(cfg, threaded=False)


def frame(n, cam="c1", step=100, w=64, h=48):
    return Frame(cam, n, 1_700_000_000_000 + n * step, np.full((h, w, 3), 20 + 2 * n, np.uint8))


def alert(n=0, cam="c1", aid="a_000001"):
    return Alert(aid, "theft", "high", 1_700_000_000_000 + n * 100, 0, cam, "p1")


def read(path):
    with av.open(str(path)) as c:
        s = c.streams.video[0]
        fr = [f.to_ndarray(format="bgr24")[0, 0, 0] for f in c.decode(s)]
        return s.codec_context.name, fr, float(c.duration) / 1e6


def test_ring_keeps_only_pre(tmp_path):
    r = rec(tmp_path)
    for n in range(50):
        r.push(frame(n))
    assert len(r._ring["c1"]) == 20


def test_snapshot_clip_frames_and_duration(tmp_path):
    r = rec(tmp_path)
    for n in range(30):
        r.push(frame(n))
    a = alert(29)
    ev = r.record(a, [BBox(10, 10, 30, 30)])
    assert a.evidence == ev and ev["clip"].endswith("_a_000001_c1.mp4") and "\\" not in ev["clip"]
    snap = cv2.imread(str(tmp_path / ev["snapshot"]))
    assert snap[10, 10].tolist()[2] > 200 and snap[40, 60, 0] in range(70, 85)  # red box, newest frame (n=29)
    assert not (tmp_path / ev["clip"]).exists()
    for n in range(30, 45):
        r.push(frame(n))
    codec, fr, dur = read(tmp_path / ev["clip"])
    assert codec == "h264" and len(fr) == 20 + 10
    assert fr == sorted(fr) and abs(dur - 3.0) < 0.3


def test_irregular_gaps_keep_real_duration(tmp_path):
    r = rec(tmp_path)
    t = 1_700_000_000_000
    for i, dt in enumerate([0, 100, 700, 100, 900, 100]):  # 1.9 s span
        t += dt
        r.push(Frame("c1", i, t, np.full((48, 64, 3), 20 + 2 * i, np.uint8)))
    ev = r.record(alert(0))
    r.flush()
    _, fr, dur = read(tmp_path / ev["clip"])
    assert len(fr) == 6 and abs(dur - 1.9) < 0.3


def test_flush_unknown_camera_and_duplicate(tmp_path):
    r = rec(tmp_path)
    assert r.record(alert(cam="nope")) == {}
    for n in range(5):
        r.push(frame(n))
    a = alert(4)
    ev = r.record(a)
    assert r.record(a) == ev
    r.flush()
    assert len(read(tmp_path / ev["clip"])[1]) == 5
    assert len(list(tmp_path.rglob("*.mp4"))) == 1


def test_disk_cap_deletes_oldest(tmp_path):
    r = rec(tmp_path)
    clips = []
    for k in range(3):
        for n in range(k * 40, k * 40 + 15):
            r.push(frame(n, w=320, h=240))
        if k == 2:  # cap below what 3 clips need
            r.cfg = replace(r.cfg, max_gb=sum(p.stat().st_size for p in tmp_path.rglob("*.*")) * 0.9 / 1e9)
        clips.append(r.record(alert(k * 40 + 14, aid=f"a_{k}"))["clip"])
        r.flush()
    assert not (tmp_path / clips[0]).exists() and (tmp_path / clips[2]).exists()


def test_disk_cap_ignores_files_it_did_not_write(tmp_path):
    foreign = [tmp_path / "export.mp4", tmp_path / "20260101" / "ch1.mp4", tmp_path / "a" / "b" / "1_a_1_c1.mp4"]
    for f in foreign:  # e.g. evidence.dir pointed at a folder that also holds old exports
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_bytes(b"x" * 1_000_000)
        os.utime(f, (1_000_000_000, 1_000_000_000))  # older than any evidence
    r = rec(tmp_path, max_gb=0.0005)  # 0.5 MB: below the foreign files, above one small clip
    for n in range(15):
        r.push(frame(n))
    ev = r.record(alert(14))
    r.flush()
    assert all(f.exists() for f in foreign)  # not deleted
    assert (tmp_path / ev["clip"]).exists() and (tmp_path / ev["snapshot"]).exists()  # and not counted


def test_threaded(tmp_path):
    r = EvidenceRecorder(EvidenceConfig(dir=str(tmp_path), pre_s=PRE, post_s=POST), threaded=True)
    for n in range(20):
        r.push(frame(n))
    ev = r.record(alert(19))
    for n in range(20, 25):
        r.push(frame(n))
    r.close()
    assert len(read(tmp_path / ev["clip"])[1]) >= 15
    assert (tmp_path / ev["snapshot"]).exists()


def _bounded(fn, timeout=5):
    t = threading.Thread(target=fn, daemon=True)
    t.start()
    t.join(timeout)
    assert not t.is_alive(), "call blocked"


def test_worker_survives_failed_write(tmp_path):
    bad = tmp_path / "file"
    bad.write_text("x")  # a file where the evidence dir should be -> mkdir fails
    r = EvidenceRecorder(EvidenceConfig(dir=str(bad / "sub"), pre_s=PRE, post_s=POST), threaded=True)
    for n in range(5):
        r.push(frame(n))
    r.record(alert(4, aid="a_bad"))
    _bounded(r.flush)
    r.cfg = EvidenceConfig(dir=str(tmp_path / "ok"), pre_s=PRE, post_s=POST)
    ev = r.record(alert(4, aid="a_good"))
    _bounded(r.close)
    assert len(read(tmp_path / "ok" / ev["clip"])[1]) == 5


def test_record_never_blocks_nor_is_lost_when_queue_full(tmp_path):
    r = EvidenceRecorder(EvidenceConfig(dir=str(tmp_path), pre_s=PRE, post_s=POST), threaded=True)
    gate, real = threading.Event(), r._do
    r._do = lambda item: (gate.wait(), real(item))[1]
    out = {}

    def work():
        for n in range(400):
            r.push(frame(n % 30))
        out["ev"] = r.record(alert(0))

    _bounded(work)
    assert sum(i[0] == "push" for i in r._items) <= 64
    gate.set()
    _bounded(r.close)
    assert (tmp_path / out["ev"]["clip"]).exists()


def test_queued_frames_are_downscaled(tmp_path):
    r = EvidenceRecorder(EvidenceConfig(dir=str(tmp_path), max_width=100), threaded=True)
    gate, real = threading.Event(), r._do
    r._do = lambda item: (gate.wait(), real(item))[1]
    r.push(frame(0, w=300, h=200))
    r.push(frame(1, w=300, h=200))
    assert all(i[3].shape[1] <= 100 for i in r._items if i[0] == "push")
    gate.set()
    r.close()


def test_close_idempotent(tmp_path):
    r = EvidenceRecorder(EvidenceConfig(dir=str(tmp_path)), threaded=True)
    r.close()
    _bounded(r.close)


def test_unsafe_camera_id(tmp_path):
    r = rec(tmp_path)
    r.push(frame(0, cam="cam?:1"))
    ev = r.record(alert(0, cam="cam?:1"))
    r.flush()
    assert "?" not in ev["clip"] and ":" not in ev["clip"] and (tmp_path / ev["clip"]).exists()


def test_clip_closes_when_other_camera_passes_end(tmp_path):
    r = rec(tmp_path)
    for n in range(10):
        r.push(frame(n))
    ev = r.record(alert(9))
    r.push(frame(30, cam="c2"))  # c1 went silent; c2 is 2 s later
    assert (tmp_path / ev["clip"]).exists()


def test_failed_clip_leaves_no_file(tmp_path, monkeypatch):
    r = rec(tmp_path)
    for n in range(5):
        r.push(frame(n))
    r.record(alert(4))
    monkeypatch.setattr(cv2, "imdecode", lambda *a: 1 / 0)
    r.flush()
    assert [p for p in tmp_path.rglob("*") if p.is_file() and p.suffix != ".jpg"] == []


def test_pre_zero_post_negative(tmp_path):
    r = EvidenceRecorder(EvidenceConfig(dir=str(tmp_path), pre_s=0, post_s=-1), threaded=False)
    for n in range(3):
        r.push(frame(n))
    ev = r.record(alert(2))
    r.flush()
    assert (tmp_path / ev["clip"]).exists()


def test_boxes_sidecar_follows_the_subject_frame_by_frame(tmp_path):
    r = rec(tmp_path, max_width=32)  # frames are 64 px wide: clip and boxes at half scale
    for n in range(25):
        p1 = ("p1" if n >= 10 else "c1:7", 7, BBox(2 * n, 4, 2 * n + 10, 30))  # track 7 is linked to p1 at frame 10
        people = [("p2", 8, BBox(40, 0, 60, 20))] + ([p1] if n not in (21, 22) else [])  # p1 not seen at 21, 22
        r.push(frame(n), people)
        if n == 19:
            ev = r.record(alert(19), [p1[2]])
    r.flush()
    rows = json.loads((tmp_path / ev["clip"]).with_suffix(".boxes.json").read_text(encoding="utf-8"))
    assert len(rows) == len(read(tmp_path / ev["clip"])[1]) == 25  # one row per clip frame, in clip order
    assert [t for t, _ in rows] == [frame(n).ts_ms for n in range(25)]
    by = dict(rows)
    assert by[frame(5).ts_ms] == [[5.0, 2.0, 10.0, 15.0]]  # before the link: found by the track id
    assert by[frame(19).ts_ms] == [[19.0, 2.0, 24.0, 15.0]] and by[frame(21).ts_ms] == []


def test_boxes_sidecar_of_the_whole_chain_matches_the_alert_box(tmp_path):
    from tests.test_pipeline import run
    r = EvidenceRecorder(EvidenceConfig(dir=str(tmp_path / "ev"), pre_s=2, post_s=1), threaded=False)
    proc, _, _ = run(tmp_path, r)
    r.close()
    for a in proc.alerts.recent():
        clip = tmp_path / "ev" / a.evidence["clip"]
        rows = json.loads(clip.with_suffix(".boxes.json").read_text(encoding="utf-8"))
        assert len(rows) == len(read(clip)[1]) and dict(rows)[a.ts_ms] == a.payload["person_boxes"]
        assert all(len(b) == 1 for _, b in rows)  # one shopper, tracked on every frame


def test_failed_sidecar_write_leaves_no_sidecar_and_skips_nothing_else(tmp_path, monkeypatch):
    r = rec(tmp_path)
    caps = []
    monkeypatch.setattr(r, "_enforce_cap", lambda: caps.append(1))
    for n in range(30):
        r.push(frame(n), [("p1", 1, BBox(1, 1, 9, 9))])
        if n == 9:
            a = r.record(alert(9, aid="a_1"))
            (tmp_path / a["clip"]).with_suffix(".boxes.json.part").mkdir()  # the sidecar's .part cannot be written
        if n == 14:
            b = r.record(alert(14, aid="a_2"))
    # a closes at frame 20 (sidecar fails), b keeps collecting: 15 ring frames + frames 15..24
    assert (tmp_path / a["clip"]).exists() and not (tmp_path / a["clip"]).with_suffix(".boxes.json").exists()
    assert len(read(tmp_path / b["clip"])[1]) == 25 and (tmp_path / b["clip"]).with_suffix(".boxes.json").exists()
    assert caps == [1, 1]  # the disk cap ran after both clips


def test_no_frames_for_camera_is_harmless(tmp_path):
    r = rec(tmp_path)
    r._cams.add("c1")  # as if every pushed frame had been dropped
    r.record(alert(0))
    r.flush()
    assert list(tmp_path.rglob("*.*")) == []
