import cv2
import numpy as np

from core.config import CameraConfig, Roi
from core.types import BBox, Frame
from core.vision.shelf_change import ShelfChangeConfig, ShelfChangeDetector

W, H = 320, 240
SHELF = [[40, 40], [280, 40], [280, 184], [40, 184]]  # 10 x 6 cells of 24 px
BG = cv2.resize(np.random.default_rng(0).uniform(60, 180, (H // 8, W // 8)), (W, H), interpolation=cv2.INTER_NEAREST)
ITEM = np.where(np.arange(48) // 6 % 2 == 0, 40.0, 200.0)[None, :].repeat(48, 0)  # striped 48x48 item


def put(img, x, y, patch):
    img = img.copy()
    view = img[y : y + patch.shape[0], x : x + patch.shape[1]]
    view[:] = patch[: view.shape[0], : view.shape[1]]
    return img


FULL = put(BG, 100, 70, ITEM)  # item spans x 100..148, y 70..118, off the cell grid


def cam(cid, shelves=True):
    return CameraConfig(cid, f"{cid}.mp4", True, [], [Roi("s1", SHELF)] if shelves else [], [])


def frame(img, ts, rng, cam_id="c1"):
    g = np.clip(img + rng.normal(0, 3, img.shape), 0, 255).astype(np.uint8)
    return Frame(cam_id, ts, ts, cv2.merge([g, g, g]))


def play(det, scene, t1, step=100, boxes=lambda ts: []):
    rng = np.random.default_rng(1)
    return [c for ts in range(0, t1, step) for c in det.update(frame(scene(ts), ts, rng), boxes(ts))]


def covers(b, x1, y1, x2, y2):  # cell precision; an item edge under a quarter cell (6 px) may stay out
    assert b.x1 <= x1 + 6 and b.y1 <= y1 + 6 and b.x2 >= x2 - 6 and b.y2 >= y2 - 6
    assert b.x1 > x1 - 24 and b.y1 > y1 - 24 and b.x2 < x2 + 24 and b.y2 < y2 + 24


def test_static_noise_never_changes():
    assert play(ShelfChangeDetector([cam("c1")]), lambda ts: FULL, 60_000) == []


def test_removal_reported_once_after_stable_ms():
    ch = play(ShelfChangeDetector([cam("c1")]), lambda ts: FULL if ts < 2000 else BG, 8000)
    assert len(ch) == 1
    c = ch[0]
    assert 2500 <= c.ts_ms <= 2700 and c.since_ts_ms == 1900
    assert (c.camera_id, c.shelf_id, c.change_id, c.restores) == ("c1", "s1", 1, None)
    assert 0 < c.score <= 1
    covers(c.bbox, 100, 70, 148, 118)


def test_put_back_restores_first_change():
    ch = play(ShelfChangeDetector([cam("c1")]), lambda ts: BG if 2000 <= ts < 5000 else FULL, 9000)
    assert [(c.change_id, c.restores) for c in ch] == [(1, None), (2, 1)]
    covers(ch[1].bbox, 100, 70, 148, 118)


def test_different_item_put_back_is_not_a_restore():
    other = put(BG, 100, 70, 240 - ITEM)
    ch = play(ShelfChangeDetector([cam("c1")]), lambda ts: FULL if ts < 2000 else BG if ts < 5000 else other, 9000)
    assert [(c.change_id, c.restores) for c in ch] == [(1, None), (2, None)]


def test_brightness_steps_no_change():
    scene = lambda ts: FULL if ts < 2000 else FULL * 1.2 if ts < 4000 else FULL * 0.8
    assert play(ShelfChangeDetector([cam("c1")]), scene, 8000) == []


def test_slow_drift_no_change():
    ramp = np.linspace(0, 40, W)[None, :]  # one side brightens by up to 40 grey levels
    scene = lambda ts: FULL * (1 - 0.15 * ts / 300_000) + ramp * ts / 300_000
    assert play(ShelfChangeDetector([cam("c1")]), scene, 300_000, step=200) == []


def test_lights_off_relearns_then_finds_removal():
    dim = np.select([np.arange(W) < 150, np.arange(W) < 200], [1.0, 0.55], 0.2)[None, :]  # two of three lamps off
    scene = lambda ts: FULL if ts < 2000 else FULL * dim if ts < 5000 else BG * dim
    ch = play(ShelfChangeDetector([cam("c1")]), scene, 9000)
    assert len(ch) == 1 and ch[0].ts_ms >= 5500
    covers(ch[0].bbox, 100, 70, 148, 118)
    # without the scene rule the dimming itself would be reported, so the rule is what holds it back
    no_rule = ShelfChangeDetector([cam("c1")], ShelfChangeConfig(scene_frac=1.0))
    assert [c for c in play(no_rule, scene, 5000) if c.ts_ms < 5000]


def test_moving_hand_is_not_a_change():
    hand = cv2.resize(np.random.default_rng(2).uniform(50, 220, (15, 10)), (40, 60), interpolation=cv2.INTER_NEAREST)

    def scene(ts):  # slow enough to cover a cell for longer than stable_ms, never still
        f = ts // 33
        x = 2 * (f % 160) if f // 160 % 2 == 0 else 318 - 2 * (f % 160)  # sweeps right, then back left
        return put(FULL, x, 60, hand) if f < 320 else FULL

    assert play(ShelfChangeDetector([cam("c1")]), scene, 14_000, step=33) == []


def test_change_behind_person_reported_after_person_leaves():
    person = BBox(80, 20, 170, 200)

    def scene(ts):
        img = FULL if ts < 3000 else BG
        return put(img, 90, 30, np.full((160, 70), 90.0)) if 2000 <= ts < 6000 else img

    ch = play(ShelfChangeDetector([cam("c1")]), scene, 9000, boxes=lambda ts: [person] if 2000 <= ts < 6000 else [])
    assert len(ch) == 1
    assert ch[0].ts_ms >= 6500 and ch[0].since_ts_ms <= 2000
    covers(ch[0].bbox, 100, 70, 148, 118)


def test_two_removals_give_two_changes():
    both = put(FULL, 210, 120, ITEM)
    ch = play(ShelfChangeDetector([cam("c1")]), lambda ts: both if ts < 2000 else BG, 6000)
    assert len(ch) == 2 and ch[0].ts_ms == ch[1].ts_ms
    assert {c.change_id for c in ch} == {1, 2}
    a, b = sorted((c.bbox for c in ch), key=lambda b: b.x1)
    covers(a, 100, 70, 148, 118)
    covers(b, 210, 120, 258, 168)


def test_plain_item_on_plain_background_found():
    plain = np.full((H, W), 100.0)
    for dx, dy in [(0, 0), (0, 12), (6, 8), (3, 3), (4, 4), (15, 15)]:  # one cell big, aligned and the worst offsets
        x, y = 112 + dx, 88 + dy
        item = put(plain, x, y, np.full((24, 24), 125.0))
        ch = play(ShelfChangeDetector([cam("c1")]), lambda ts: item if ts < 2000 else plain, 6000)
        assert len(ch) == 1, (dx, dy)
        b = ch[0].bbox  # holds at least the quarter of the item that falls in one cell
        assert (min(b.x2, x + 24) - max(b.x1, x)) * (min(b.y2, y + 24) - max(b.y1, y)) >= 24 * 24 / 4, (dx, dy)


def test_cameras_keep_separate_state():
    det = ShelfChangeDetector([cam("c1"), cam("c2"), cam("c3", shelves=False)])
    rng = np.random.default_rng(1)
    out = []
    for ts in range(0, 8000, 100):
        out += det.update(frame(FULL if ts < 2000 else BG, ts, rng, "c1"), [])
        out += det.update(frame(FULL if ts < 4000 else BG, ts, rng, "c2"), [])
        assert det.update(frame(BG if ts % 200 else FULL, ts, rng, "c3"), []) == []
        assert det.update(frame(FULL, ts, rng, "unknown"), []) == []
    assert [(c.camera_id, c.change_id) for c in out] == [("c1", 1), ("c2", 2)]
    assert out[0].ts_ms < 4000 <= out[1].ts_ms


def test_scene_rule_keeps_references_behind_a_person():
    # the item goes behind a person at 3 s; at 4 s one frame of an elbow / passing cart covers every visible cell
    for person, rest in [(BBox(20, 0, 210, 240), [(232, 280)]), (BBox(94, 0, 154, 240), [(40, 88), (160, 280)])]:

        def scene(ts, person=person, rest=rest):
            img = FULL if ts < 3000 else BG
            if 2000 <= ts < 6000:
                img = put(img, int(person.x1), 0, np.full((240, int(person.width())), 90.0))
            for x1, x2 in rest if ts == 4000 else []:
                img = put(img, x1, 40, np.full((144, x2 - x1), 70.0))
            return img

        det = ShelfChangeDetector([cam("c1")])
        ch = play(det, scene, 9000, boxes=lambda ts, person=person: [person] if 2000 <= ts < 6000 else [])
        assert len(ch) == 1 and ch[0].ts_ms >= 6500, person
        covers(ch[0].bbox, 100, 70, 148, 118)


def test_elbow_over_the_few_visible_cells_is_not_a_scene_change():
    person = BBox(20, 0, 210, 240)  # hides 8 of 10 columns; the item sits in the 2 visible ones, x 232..280

    def scene(ts):
        img = put(BG, 232, 64, ITEM) if ts < 3000 else BG
        if 2000 <= ts < 6000:
            img = put(img, 20, 0, np.full((240, 190), 90.0))
        return put(img, 232, 40, np.full((144, 48), 70.0)) if ts == 3200 else img  # elbow while the change settles

    ch = play(ShelfChangeDetector([cam("c1")]), scene, 9000, boxes=lambda ts: [person] if 2000 <= ts < 6000 else [])
    assert len(ch) == 1 and ch[0].ts_ms < 6000
    covers(ch[0].bbox, 232, 64, 280, 112)


def test_put_back_in_two_pieces_both_restore():
    tall = ITEM[:1].repeat(72, 0)  # 48 x 72 striped item on whole cells: x 112..160, y 64..136
    full, low = put(BG, 112, 64, tall), put(BG, 112, 112, tall[48:])  # the bottom third goes back 2 s before the rest
    scene = lambda ts: full if ts < 2000 else BG if ts < 5000 else low if ts < 7000 else full
    ch = play(ShelfChangeDetector([cam("c1")]), scene, 10_000)
    assert [(c.change_id, c.restores) for c in ch] == [(1, None), (2, 1), (3, 1)]


def test_memory_keeps_only_changed_cells_and_honours_memory_max():
    det = ShelfChangeDetector([cam("c1")])
    play(det, lambda ts: FULL if ts < 2000 else BG, 4000)
    (past,) = det._shelves["c1"][0].past
    assert past.look.shape == (past.cells.sum(), 16)
    scene = lambda ts: BG if 2000 <= ts < 5000 else FULL
    ch = play(ShelfChangeDetector([cam("c1")], ShelfChangeConfig(memory_max=0)), scene, 9000)
    assert [c.restores for c in ch] == [None, None]


def test_resolution_change_rebuilds_grid(capsys):
    shelf = Roi("s1", [[360, 300], [600, 300], [600, 444], [360, 444]])  # drawn for 640x480
    det = ShelfChangeDetector([CameraConfig("c1", "c1.mp4", True, [], [shelf], [])])
    big, big_bg = cv2.resize(put(BG, 220, 180, ITEM), (640, 480)), cv2.resize(BG, (640, 480))
    rng = np.random.default_rng(1)
    for ts in range(0, 2000, 100):
        assert det.update(frame(big, ts, rng), []) == []
    for ts in range(2000, 4000, 100):  # the stream comes back at 320x240: the shelf lies outside, no crash
        assert det.update(frame(FULL, ts, rng), []) == []
    ch = [c for ts in range(4000, 9000, 100) for c in det.update(frame(big if ts < 6000 else big_bg, ts, rng), [])]
    assert len(ch) == 1 and ch[0].ts_ms >= 6500  # back at 640x480: a fresh grid finds the removal
    out = capsys.readouterr().out
    assert out.count("WARNING") == 1 and "c1" in out and "s1" in out and "320x240" in out


def test_shelf_partly_outside_frame_warns_once(capsys):
    shelf = Roi("s1", [[200, 100], [400, 100], [400, 200], [200, 200]])  # x up to 400 on a 320 wide frame
    det = ShelfChangeDetector([CameraConfig("c1", "c1.mp4", True, [], [shelf], [])])
    ch = play(det, lambda ts: put(BG, 230, 120, ITEM) if ts < 2000 else BG, 5000)
    assert len(ch) == 1  # the part inside the frame still works
    out = capsys.readouterr().out
    assert out.count("WARNING") == 1 and "partly" in out and "320x240" in out
