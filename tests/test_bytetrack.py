import time

from core.types import BBox, Detection, Frame
from core.vision.trackers.bytetrack import ByteTrackTracker


def det(x, y, score=0.9, cls=0, w=40, h=80):
    return Detection(class_id=cls, score=score, bbox=BBox(x, y, x + w, y + h))


def step(tr, ts, dets, cam="c"):
    return tr.update(Frame(camera_id=cam, frame_id=ts, ts_ms=ts, image=None), dets)


def run_line(tr, n=15, start=0, dt=33, speed=3.0):
    ids = set()
    for i in range(n):
        out = step(tr, start + i * dt, [det(100 + i * speed, 100)])
        ids |= {t.track_id for t in out}
    return ids


def test_moving_object_keeps_id():
    assert run_line(ByteTrackTracker(), n=40) == {1}


def test_crossing_objects_keep_ids():
    tr = ByteTrackTracker()
    seen = {}
    for i in range(30):
        out = step(tr, i * 33, [det(50 + i * 8, 100, cls=0), det(290 - i * 8, 110, cls=0)])
        for t in out:
            seen.setdefault(t.track_id, []).append(t.bbox.x1)
    assert len(seen) == 2 and all(len(v) == 30 for v in seen.values())
    for v in seen.values():  # a swap at the crossing would reverse direction
        d = [b - a for a, b in zip(v, v[1:])]
        assert all(x > 0 for x in d) or all(x < 0 for x in d)


def test_gap_shorter_than_buffer_recovers_id():
    tr = ByteTrackTracker()
    ids = run_line(tr, n=10)
    for i in range(10, 40):  # about 1 s with no detections
        assert step(tr, i * 33, []) == []
    out = step(tr, 40 * 33, [det(100 + 40 * 3, 100)])
    assert {t.track_id for t in out} == ids


def test_low_score_dip_keeps_track_and_output():
    tr = ByteTrackTracker()
    ids = set()
    for i in range(30):
        s = 0.2 if 10 <= i < 16 else 0.9
        out = step(tr, i * 33, [det(100 + i * 3, 100, score=s)])
        assert len(out) == 1
        ids.add(out[0].track_id)
    assert ids == {1}


def test_only_low_score_never_tracked():
    tr = ByteTrackTracker()
    for i in range(20):
        assert step(tr, i * 33, [det(100, 100, score=0.2)]) == []


def test_cameras_are_independent():
    tr = ByteTrackTracker()
    a = step(tr, 0, [det(100, 100)], cam="a")
    b = step(tr, 0, [det(100, 100)], cam="b")
    assert a[0].track_id != b[0].track_id
    a = step(tr, 33, [det(101, 100)], cam="a")
    b = step(tr, 33, [det(101, 100)], cam="b")
    assert (a[0].track_id, b[0].track_id) == (1, 2)


def test_classes_never_swap():
    tr = ByteTrackTracker()
    cls_of = {}
    for i in range(10):
        for t in step(tr, i * 33, [det(100, 100, cls=0), det(400, 100, cls=1)]):
            cls_of[t.track_id] = t.class_id
    assert cls_of == {1: 0, 2: 1}
    for i in range(10, 20):  # only a class-1 detection, sitting exactly on the class-0 track's box
        for t in step(tr, i * 33, [det(100, 100, cls=1)]):
            assert t.track_id != 1 and cls_of.setdefault(t.track_id, t.class_id) == t.class_id


def test_irregular_intervals_keep_id():
    tr = ByteTrackTracker()
    ts, x, ids = 0, 100.0, set()
    for i in range(40):
        dt = (33, 100, 250)[i % 3]
        ts += dt
        x += 0.09 * dt  # constant velocity in time
        ids |= {t.track_id for t in step(tr, ts, [det(x, 100)])}
    assert ids == {1}


def test_gone_past_buffer_gets_new_id():
    tr = ByteTrackTracker(track_buffer_s=1.0)
    run_line(tr, n=10, speed=0)
    step(tr, 10 * 33, [])
    step(tr, 10 * 33 + 1500, [det(100, 100)])
    assert 1 not in [t.id for t in tr._cams["c"].tracks]  # expired and dropped from memory
    step(tr, 10 * 33 + 1533, [det(100, 100)])
    out = step(tr, 10 * 33 + 1566, [det(100, 100)])
    assert [t.track_id for t in out] == [2]


def test_gap_within_buffer_keeps_id_stationary():
    tr = ByteTrackTracker(track_buffer_s=1.0)
    run_line(tr, n=10, speed=0)
    out = step(tr, 10 * 33 + 500, [det(100, 100)])
    assert [t.track_id for t in out] == [1]


def test_timestamp_going_backwards_keeps_ids():
    tr = ByteTrackTracker()
    step(tr, 1000, [det(100, 100)])
    step(tr, 1033, [det(100, 100)])
    out = step(tr, 1000, [det(100, 100)])
    assert [t.track_id for t in out] == [1]
    assert [t.track_id for t in step(tr, 1066, [det(100, 100)])] == [1]


def test_new_object_confirmed_on_second_frame():
    tr = ByteTrackTracker()
    step(tr, 0, [det(100, 100)])
    assert [t.track_id for t in step(tr, 33, [det(100, 100), det(400, 100)])] == [1]
    out = step(tr, 66, [det(100, 100), det(400, 100)])
    assert sorted(t.track_id for t in out) == [1, 2]


def test_update_speed():
    tr = ByteTrackTracker()
    for i in range(5):
        step(tr, i * 33, [det(30 * k + i, 100, w=20) for k in range(30)])
    n = 100
    t0 = time.perf_counter()
    for i in range(5, 5 + n):
        out = step(tr, i * 33, [det(30 * k + i, 100, w=20) for k in range(30)])
    per = (time.perf_counter() - t0) / n
    assert len(out) == 30
    assert per < 0.005  # target 2 ms; loose bound so a busy machine does not flake
