import json

import numpy as np

from apps.theft_detection.behavior import BehaviorConfig, BehaviorRules
from apps.theft_detection.ledger import PickLedger
from core.config import CameraConfig, Roi
from core.types import (
    KP_L_HIP, KP_L_SHOULDER, KP_L_WRIST, KP_R_HIP, KP_R_SHOULDER, KP_R_WRIST,
    BBox, Frame, Observation, Pose, ShelfChange, Track,
)

PERSON, BOTTLE, BAG = 0, 39, 24
KP_L_ELBOW, KP_R_ELBOW = 7, 8
SHELF = Roi("s1", [[0, 0], [200, 0], [200, 200], [0, 200]])
S2 = Roi("s2", [[300, 0], [450, 0], [450, 200], [300, 200]])  # another shelf, on the way to the door
TILL = Roi("till", [[300, 300], [450, 300], [450, 480], [300, 480]])
DOOR = Roi("door", [[500, 300], [700, 300], [700, 480], [500, 480]])
AT_SHELF, AT_TILL, AT_DOOR, AWAY = (250, 240), (375, 400), (600, 400), (250, 470)  # foot points

# Person at the shelf (box 210..290 x 40..240); keypoints as a camera sees a person facing it.
BODY = {KP_L_SHOULDER: (270, 80), KP_R_SHOULDER: (230, 80), KP_L_HIP: (268, 150), KP_R_HIP: (232, 150)}


def rules(ledger=None, **kw):
    cams = [CameraConfig(c, "x.mp4", True, [], [SHELF, S2], [DOOR], [TILL]) for c in ("cam", "cam_b")]
    return BehaviorRules(cams, {PERSON}, {BOTTLE}, BehaviorConfig(**kw), ledger)


def person(at=AT_SHELF, tid=1, gid="p1", cam="cam"):
    x, y = at
    return Track(cam, tid, PERSON, BBox(x - 40, y - 200, x + 40, y), 0.9, 0, global_person_id=gid)


def bottle(x, y, tid=10):
    return Track("cam", tid, BOTTLE, BBox(x - 10, y - 15, x + 10, y + 15), 0.9, 0)


def pose(pts, tid=1):
    kp, sc = np.zeros((17, 2), np.float32), np.zeros(17, np.float32)
    for i, xy in pts.items():
        kp[i], sc[i] = xy, 0.9
    return {tid: Pose(tid, kp, sc)}


def hand(x, y):  # wrist only: the hand point is the wrist itself
    return pose({KP_R_WRIST: (x, y)})


def arm(elbow, wrist):
    return pose({**BODY, KP_R_ELBOW: elbow, KP_R_WRIST: wrist})


def resting(right_wrist):  # left hand resting on the belly (~(251, 113)), right wrist free
    return pose({**BODY, KP_L_ELBOW: (285, 120), KP_L_WRIST: (260, 115), KP_R_WRIST: right_wrist})


TORSO = arm((215, 120), (240, 115))  # hand point ~(249, 113), inside the torso
POCKET = arm((205, 120), (226, 143))  # hand at the right hip, elbow bent ~106 deg
STRAIGHT = arm((227, 110), (224.3, 137))  # arm hanging straight, hand ~9 px from the hip


def step(r, ts, tracks, poses=None, changes=(), cam="cam", image=None):
    return list(r.on_observation(Observation(Frame(cam, ts, ts, image), tracks, poses or {}, list(changes))))


def stay(r, t0, t1, at=AT_SHELF, poses=None, dt=100, tid=1, gid="p1", cam="cam"):
    ev = []
    for ts in range(t0, t1 + 1, dt):
        ev += step(r, ts, [person(at, tid, gid, cam)], poses, cam=cam)
    return ev


def change(cid, ts, since, box=(80, 80, 120, 120), restores=None):
    return ShelfChange("cam", "s1", cid, ts, since, BBox(*box), 0.8, restores)


def types(ev):
    return [e.type for e in ev]


def concealments(ev):
    return [(e.ts_ms, e.payload["where"], e.payload["severity"]) for e in ev if e.type == "concealment_suspected"]


def known_pick(r, gid="p1"):  # leaves the shelf at 200, confirmed pick_min_ms later (500)
    ev = step(r, 0, [person(gid=gid), bottle(150, 100)])
    ev += step(r, 100, [person(gid=gid), bottle(150, 100)], hand(150, 100))
    for ts in range(200, 501, 100):  # carried inside the person's box
        ev += step(r, ts, [person(gid=gid), bottle(230, 120)], hand(232, 120))
    return ev


def reach_and_change(r, restore_at=None):  # hand in the shelf 0..500, the shelf looks different at 1000
    ev = []
    for ts in range(0, 501, 100):
        ev += step(r, ts, [person()], hand(100, 100))
    ev += step(r, 600, [person()], hand(250, 150))
    for ts in range(1000, 2501, 100):  # the unknown pick is confirmed unknown_confirm_ms later (2500)
        ch = [change(5, 1000, 0)] if ts == 1000 else [change(6, ts, 1100, restores=5)] if ts == restore_at else []
        ev += step(r, ts, [person()], changes=ch)
    return ev


def test_known_pick_opens_record():
    r = rules()
    picks = [e for e in known_pick(r) if e.type == "pick"]
    assert len(picks) == 1 and (picks[0].subject_id, picks[0].ts_ms) == ("p1", 500)
    assert picks[0].payload == {"record_id": 1, "product_key": "cam:10", "product_track_id": 10,
                                "class_id": BOTTLE, "shelf_id": "s1"}
    [rec] = r.ledger.open_records("p1")
    assert rec.kind == "known" and rec.origin == BBox(140, 85, 160, 115)
    assert rec.ts_ms == 200  # the pick time is when it first left the shelf


def test_same_track_back_on_shelf_is_return():
    r = rules()
    known_pick(r)
    ev = []
    for ts in range(600, 1101, 100):
        ev += step(r, ts, [person(), bottle(150, 100)])
    assert [(e.ts_ms, e.type, e.payload) for e in ev] == [
        (1100, "return", {"record_id": 1, "kind": "known", "product_key": "cam:10"})]
    assert r.ledger.get(1).status == "returned"


def test_hidden_product_stays_in_ledger_until_exit():
    r = rules()
    known_pick(r)
    stay(r, 1000, 300_000, dt=1000)  # five minutes, the product is never seen again
    assert r.ledger.get(1).status == "open"
    risk = [e for e in stay(r, 301_000, 302_000, at=AT_DOOR) if e.type == "exit_risk"]
    assert len(risk) == 1 and risk[0].payload["cart_size"] == 1 and risk[0].payload["record_ids"] == [1]
    assert r.ledger.get(1).status == "exited"


def test_product_vanishing_under_hand():
    r = rules()
    step(r, 0, [person(), bottle(150, 100)])
    step(r, 100, [person(), bottle(150, 100)], hand(150, 100))
    ev = step(r, 200, [person()], hand(150, 100)) + stay(r, 300, 1500)
    assert "pick" not in types(ev)  # still inside the grace time
    ev = step(r, 1600, [person()])
    assert types(ev) == ["pick"] and r.ledger.get(1).ts_ms == 100
    for again in (bottle(150, 100), bottle(151, 100, tid=11)):  # same track / a new track at that place
        r = rules()
        step(r, 0, [person(), bottle(150, 100)])
        step(r, 100, [person(), bottle(150, 100)], hand(150, 100))
        step(r, 200, [person()], hand(150, 100))
        ev = step(r, 1000, [person(), again]) + stay(r, 1100, 4000)
        assert ev == [] and r.ledger.all() == []


def test_same_class_at_origin_is_return():
    r = rules()
    known_pick(r)
    stay(r, 600, 5000)
    ev = step(r, 5100, [person(), bottle(152, 101, tid=11)])  # put back by the picker, standing at the shelf
    assert [(e.type, e.payload["record_id"]) for e in ev] == [("return", 1)]


def test_reach_needs_min_duration():
    r = rules()
    ev = step(r, 0, [person()], hand(150, 100)) + step(r, 100, [person()], hand(150, 100))
    ev += step(r, 200, [person()], hand(250, 150))
    for ts in (1000, 1100, 1200, 1300):
        ev += step(r, ts, [person()], hand(150, 100))
    assert ev == []
    ev = step(r, 1400, [person()], hand(250, 150))
    assert [(e.type, e.payload) for e in ev] == [("reach", {"shelf_id": "s1", "duration_ms": 300})]


def test_reach_and_shelf_change_is_unknown_pick():
    r = rules()
    ev = reach_and_change(r)
    assert types(ev) == ["reach", "unknown_product_pick"]
    assert (ev[-1].subject_id, ev[-1].ts_ms, r.ledger.get(1).ts_ms) == ("p1", 2500, 0)  # held, timed from the reach
    assert ev[-1].payload == {"record_id": 1, "shelf_id": "s1", "change_id": 5, "bbox": [80.0, 80.0, 120.0, 120.0]}
    assert (r.ledger.get(1).kind, r.ledger.get(1).status) == ("unknown", "open")
    ev = step(r, 5000, [person()], changes=[change(6, 5000, 4000, restores=5)])
    assert [(e.type, e.payload) for e in ev] == [("return", {"record_id": 1, "kind": "unknown"})]
    assert r.ledger.get(1).status == "returned"


def test_shelf_change_with_nobody_near():
    r = rules()
    ev = step(r, 1000, [person(AWAY)], changes=[change(5, 1000, 0)])
    assert [(e.type, e.subject_id) for e in ev] == [("shelf_change", None)] and r.ledger.all() == []


def test_known_pick_and_shelf_change_are_one_record():
    r = rules()
    known_pick(r)
    box = (135, 80, 165, 120)
    assert step(r, 1000, [person()], changes=[change(7, 1000, 50, box)]) == []
    assert len(r.ledger.all()) == 1 and r.ledger.get(1).change_id == 7
    ev = step(r, 1500, [person()], changes=[change(8, 1500, 1200, box, restores=7)])
    assert [(e.type, e.payload["record_id"]) for e in ev] == [("return", 1)]


def test_concealment_when_product_vanishes_inside_person():
    r = rules()
    known_pick(r)
    assert concealments(stay(r, 600, 6000)) == [(2500, "vanished", "medium")]  # last seen at 500
    assert r.ledger.get(1).concealed

    r = rules()
    known_pick(r)
    ev = []
    for ts in range(600, 3001, 100):  # the person (with the product) left the view
        ev += step(r, ts, [])
    ev += stay(r, 5000, 9000)
    assert "concealment_suspected" not in types(ev)


def test_concealment_by_hand_position():
    def run(poses, t0=2600, t1=3200, extra=()):
        r = rules(bag_class_ids=frozenset({BAG}))
        reach_and_change(r)  # unknown pick, record time 0
        ev = []
        for ts in range(t0, t1 + 1, 100):
            ev += step(r, ts, [person(), *extra], poses)
        return concealments(ev)

    assert run(TORSO) == [(3000, "torso", "low")]
    assert run(POCKET) == [(3000, "pocket", "low")]
    assert run(STRAIGHT) == []
    assert run(hand(285, 175), extra=[Track("cam", 30, BAG, BBox(270, 150, 300, 200), 0.9, 0)]) == [(3000, "bag", "low")]
    assert run(TORSO, 7000, 8000) == []  # after the window
    assert "concealment_suspected" not in types(stay(rules(), 0, 1000, poses=TORSO))  # no open record


def test_checkout_closes_records():
    r = rules()
    known_pick(r)
    ev = stay(r, 1000, 4000, at=AT_TILL) + stay(r, 4100, 5000, at=AWAY) + stay(r, 5100, 7500, at=AT_TILL)
    co = [e for e in ev if e.type == "checkout"]
    assert len(co) == 1 and co[0].ts_ms == 7100 and co[0].payload == {"checkout_id": "till", "items": 1}
    assert r.ledger.get(1).status == "checked_out"
    assert [t for t in types(stay(r, 8000, 9000, at=AT_DOOR)) if t.startswith("exit")] == ["exit"]

    r = rules()
    known_pick(r)
    ev = stay(r, 1000, 3000, at=AT_TILL) + stay(r, 3100, 6000, at=AWAY) + stay(r, 6100, 7000, at=AT_DOOR)
    assert "checkout" not in types(ev) and types(ev).count("exit_risk") == 1


def test_exit_risk_once_per_visit():
    r = rules()
    known_pick(r)
    ev = [e for e in stay(r, 1000, 5000, at=AT_DOOR) if e.type.startswith("exit")]
    assert types(ev) == ["exit_risk"]
    assert ev[0].payload == {"exit_id": "door", "cart_size": 1, "concealed": False, "record_ids": [1], "severity": "high"}
    ev = stay(r, 5100, 8000, at=AWAY) + stay(r, 8100, 9000, at=AT_DOOR)
    assert [t for t in types(ev) if t.startswith("exit")] == ["exit"]


def test_pick_on_one_camera_exit_on_another():
    r = rules()
    known_pick(r)
    risk = [e for e in stay(r, 1000, 1500, at=AT_DOOR, tid=5, cam="cam_b") if e.type == "exit_risk"]
    assert len(risk) == 1 and (risk[0].camera_id, risk[0].subject_id) == ("cam_b", "p1")


def test_record_follows_person_to_global_id():
    r = rules()
    assert [e.subject_id for e in known_pick(r, gid=None) if e.type == "pick"] == ["cam:1"]
    step(r, 600, [person(gid="p7")])
    assert [x.person_id for x in r.ledger.all()] == ["p7"]
    risk = [e for e in stay(r, 700, 900, at=AT_DOOR, gid="p7") if e.type == "exit_risk"]
    assert len(risk) == 1 and risk[0].subject_id == "p7" and risk[0].payload["cart_size"] == 1


def test_works_without_poses():
    r = rules()
    step(r, 0, [person(), bottle(150, 100)])
    ev = []
    for ts in range(100, 401, 100):
        ev += step(r, ts, [person(), bottle(215, 100)])  # off the shelf, inside the person's box
    assert [(e.ts_ms, e.type) for e in ev] == [(400, "pick")]
    assert types(stay(r, 500, 900, at=AT_DOOR)).count("exit_risk") == 1


def test_same_script_same_events_and_only_alerts_have_severity():
    def script():
        rows = []
        r = rules(ledger=PickLedger(rows.append))
        ev = known_pick(r) + stay(r, 600, 3000)
        ev += step(r, 3100, [person()], changes=[change(5, 3100, 0, box=(20, 150, 50, 190))])
        return ev + stay(r, 3200, 4000, at=AT_DOOR), rows

    (a, rows_a), (b, rows_b) = script(), script()
    assert a == b and rows_a == rows_b
    json.dumps(rows_a)
    json.dumps([e.payload for e in a])
    assert types(a) == ["pick", "concealment_suspected", "shelf_change", "exit_risk"]
    assert [e.type for e in a if "severity" in e.payload] == ["concealment_suspected", "exit_risk"]


# --- fix round 1 ---------------------------------------------------------------------------------

def test_product_jittering_at_shelf_edge_is_not_a_pick():
    r = rules()
    step(r, 0, [person(), bottle(195, 100)])
    ev = []
    for i in range(1, 21):  # centre jitters +-5 px across the shelf edge, hand next to it
        x = 205 if i % 2 else 195
        ev += step(r, i * 100, [person(), bottle(x, 100)], hand(x + 2, 100))
    assert ev == [] and r.ledger.all() == []


def test_carried_across_another_shelf_is_not_a_return():
    r = rules()
    known_pick(r)
    for ts, x in ((600, 330), (700, 380), (800, 430), (900, 480)):  # crosses s2 in 300 ms
        step(r, ts, [person(), bottle(x, 120)])
    ev = stay(r, 1000, 1500, at=AT_DOOR)
    assert "return" not in types(ev) and types(ev).count("exit_risk") == 1

    r = rules()
    known_pick(r)
    ev = []
    for ts in range(600, 1101, 100):  # left on another shelf: that is a return
        ev += step(r, ts, [person(), bottle(380, 120)])
    assert [(e.ts_ms, e.type) for e in ev] == [(1100, "return")]


def test_identical_product_revealed_behind_a_pick_is_not_a_return():
    r = rules()
    known_pick(r)  # picked at 200, then hidden
    ev = step(r, 700, [person(), bottle(150, 100, tid=11)])  # the one behind it comes into view
    assert "return" not in types(ev) and r.ledger.get(1).status == "open"

    r = rules()
    known_pick(r)
    stay(r, 600, 8000, at=AWAY)  # the picker has been away from the shelf for more than owner_near_ms
    ev = step(r, 8100, [person(AWAY), bottle(150, 100, tid=11)])
    assert "return" not in types(ev)
    assert types(stay(r, 8200, 8500, at=AT_DOOR)).count("exit_risk") == 1


def test_hand_already_on_torso_before_the_pick_is_not_concealment():
    r = rules()
    ev = []
    for ts in range(0, 201, 100):
        ev += step(r, ts, [person()], resting((295, 230)))
    for ts in range(300, 601, 100):  # right hand into the shelf: unknown pick at 300
        ev += step(r, ts, [person()], resting((100, 100)))
    for ts in range(700, 3001, 100):
        ev += step(r, ts, [person()], resting((295, 230)), changes=[change(5, 1000, 0)] if ts == 1000 else ())
    assert "unknown_product_pick" in types(ev) and "concealment_suspected" not in types(ev)


def test_hand_concealment_is_low_and_escalates_to_medium_once():
    r = rules()
    known_pick(r)
    ev = []
    for ts in range(600, 1001, 100):  # hand at the torso while still carrying it
        ev += step(r, ts, [person(), bottle(230, 120)], TORSO)
    ev += stay(r, 1100, 6000, poses=TORSO)  # then the product is gone, the person stays
    assert concealments(ev) == [(1000, "torso", "low"), (3000, "vanished", "medium")]

    r = rules()
    known_pick(r)
    ev = stay(r, 600, 2500) + stay(r, 2600, 4000, poses=TORSO)  # medium first: no low afterwards
    assert concealments(ev) == [(2500, "vanished", "medium")]


def test_box_attribution_tie_goes_to_who_stayed_near_longest():
    r = rules()
    b = Track("cam", 2, PERSON, BBox(60, 60, 140, 260), 0.9, 0, global_person_id="pB")
    a = Track("cam", 1, PERSON, BBox(70, 60, 150, 260), 0.9, 0, global_person_id="pA")
    step(r, 0, [b])  # seen first, but only once
    for ts in range(100, 1000, 100):
        step(r, ts, [a])
    ev = step(r, 1000, [a], changes=[change(5, 1000, 0)])  # both boxes cover the change, no poses
    for ts in range(1100, 2501, 100):
        ev += step(r, ts, [a])
    assert [(e.type, e.subject_id) for e in ev] == [("unknown_product_pick", "pA")]


def test_reach_is_reported_when_the_hand_is_never_seen_again():
    r = rules()
    for ts in range(0, 301, 100):
        step(r, ts, [person()], hand(150, 100))
    ev = []
    for ts in range(400, 40_001, 500):  # the person is gone
        ev += step(r, ts, [])
    assert [(e.type, e.payload) for e in ev] == [("reach", {"shelf_id": "s1", "duration_ms": 300})]


def test_any_absorbed_change_restored_closes_the_pick():
    r = rules()
    known_pick(r)
    changes = [change(7, 1000, 50, (135, 80, 165, 120)), change(9, 1000, 50, (140, 90, 160, 110))]
    assert step(r, 1000, [person()], changes=changes) == []
    ev = step(r, 1500, [person()], changes=[change(10, 1500, 1200, (140, 90, 160, 110), restores=9)])
    assert [(e.type, e.payload["record_id"]) for e in ev] == [("return", 1)]
    assert len(r.ledger.all()) == 1 and r.ledger.get(1).change_ids == [7, 9]


# --- fix round 2 ---------------------------------------------------------------------------------

def test_quick_put_back_as_a_new_track_is_a_return():  # A1 (A)
    r = rules()
    known_pick(r)  # left the shelf at 200
    ev = step(r, 1200, [person(), bottle(150, 100, tid=11)])  # back at its place under a new track id
    assert [(e.type, e.payload["record_id"]) for e in ev] == [("return", 1)]

    r = rules()  # put back before the pick was confirmed: the new track at its place is that item
    step(r, 0, [person(), bottle(150, 100)])
    step(r, 100, [person(), bottle(150, 100)], hand(150, 100))
    step(r, 200, [person(), bottle(230, 120)], hand(232, 120))  # seen off the shelf once
    ev = []
    for ts in range(300, 1101, 100):
        ev += step(r, ts, [person()], hand(232, 120))
    for ts in range(1200, 4001, 100):
        ev += step(r, ts, [person(), bottle(150, 100, tid=11)])
    assert "pick" not in types(ev) and r.ledger.all() == []


def test_put_back_hidden_by_the_body_counts_after_the_picker_walks_off():  # A1 (B)
    r = rules()
    known_pick(r)
    stay(r, 600, 1000)  # puts it back, the body hides it
    stay(r, 1100, 3600, at=AWAY)
    ev = step(r, 3700, [person(AWAY), bottle(150, 100, tid=11)])  # re-detected once the view is clear
    assert [(e.type, e.payload["record_id"]) for e in ev] == [("return", 1)]


def test_quick_grab_without_pose_is_a_pick():  # A2
    r = rules()
    step(r, 0, [person(), bottle(150, 100)])
    ev = step(r, 100, [person(), bottle(215, 100)])  # seen leaving its shelf once, then lost
    for ts in range(200, 1701, 100):
        ev += step(r, ts, [person()])
    assert [(e.ts_ms, e.type) for e in ev] == [(1600, "pick")] and r.ledger.get(1).ts_ms == 100
    assert types(stay(r, 1800, 2000, at=AT_DOOR)).count("exit_risk") == 1


GLITCH = pose({**BODY, KP_L_ELBOW: (285, 120), KP_L_WRIST: (285, 160), KP_R_WRIST: (295, 230)})  # left hand off


def test_resting_hand_glitching_out_of_the_torso_is_not_a_new_dwell():  # A4
    r = rules()
    ev = []
    for ts in range(0, 201, 100):
        ev += step(r, ts, [person()], resting((295, 230)))
    for ts in range(300, 601, 100):  # right hand into the shelf: unknown pick at 300
        ev += step(r, ts, [person()], resting((100, 100)))
    ev += step(r, 700, [person()], GLITCH)  # one frame of pose noise
    for ts in range(800, 3001, 100):
        ev += step(r, ts, [person()], resting((295, 230)), changes=[change(5, 1000, 0)] if ts == 1000 else ())
    assert "unknown_product_pick" in types(ev) and "concealment_suspected" not in types(ev)


GRAB = pose({**BODY, KP_L_WRIST: (100, 100), KP_R_WRIST: (295, 230)})  # the resting (left) hand in the shelf


def test_hand_leaving_the_torso_into_the_shelf_starts_a_new_dwell():  # round 3
    r = rules()
    ev = []
    for ts in range(0, 1001, 100):  # left hand resting on the belly
        ev += step(r, ts, [person()], resting((295, 230)))
    for ts in range(1100, 1301, 100):  # the same hand grabs from the shelf for 300 ms (< conceal_dwell_ms)
        ev += step(r, ts, [person()], GRAB)
    for ts in range(1400, 3601, 100):  # ... and tucks it at the belly
        ev += step(r, ts, [person()], resting((295, 230)), changes=[change(5, 2000, 1000)] if ts == 2000 else ())
    assert concealments(ev) == [(3500, "torso", "low")]  # confirmed with the held unknown pick at 3500


def test_twin_revealed_behind_a_lifted_item():  # round 3
    def run(reveal_at, posed):
        h = hand if posed else (lambda x, y: None)
        r = rules()
        step(r, 0, [person(), bottle(150, 100)])
        step(r, 100, [person(), bottle(150, 100)], h(150, 100))
        step(r, 200, [person(), bottle(215, 100)], h(217, 100))  # off its shelf, then pocketed
        ev = []
        for ts in range(300, 2001, 100):
            twin = [bottle(150, 100, tid=11)] if ts >= reveal_at else []  # the identical one behind it
            ev += step(r, ts, [person(), *twin], h(250, 150))
        return types(ev + stay(r, 2100, 2400, at=AT_DOOR))

    for posed in (True, False):
        assert run(300, posed) == ["pick", "exit_risk"]  # 100 ms after it left: a reveal, the pick stands
        assert run(600, posed) == ["pick", "exit_risk"]  # 400 ms: still a reveal
        assert run(1300, posed) == ["exit"]  # 1100 ms (>= reveal_ms), the picker right there: put back


def test_static_person_is_never_a_picker():  # B1
    r = rules()
    ev = []
    for ts in range(0, 25_001, 500):  # a mannequin by the shelf; its "hand" flickers into the shelf
        ev += step(r, ts, [person()], hand(100, 100) if ts % 1500 else hand(250, 150))
    reaches = [e.ts_ms for e in ev if e.type == "reach"]
    assert reaches and max(reaches) < 20_000  # none once it has stood still for static_s
    ev = step(r, 25_500, [person()], changes=[change(5, 25_500, 21_000)])
    ev += step(r, 26_000, [person(), bottle(150, 100, tid=20)])
    for ts in range(26_500, 28_001, 500):
        ev += step(r, ts, [person(), bottle(215, 100, tid=20)], hand(217, 100))
    assert types(ev) == ["shelf_change"] and r.ledger.all() == []

    ev = []  # it moves: a normal person again
    for ts in range(28_500, 29_501, 500):
        ev += step(r, ts, [person((300, 240))], hand(100, 100))
    for ts in range(30_000, 32_001, 500):
        ev += step(r, ts, [person((300, 240))], changes=[change(6, 30_000, 28_000)] if ts == 30_000 else ())
    assert "unknown_product_pick" in types(ev)


def test_static_person_gets_no_concealment():  # B1
    r = rules()
    stay(r, 0, 14_900)  # still since 0
    for ts in range(15_000, 15_501, 100):
        step(r, ts, [person()], hand(100, 100))
    step(r, 16_000, [person()], changes=[change(5, 16_000, 15_000)])
    stay(r, 16_100, 20_000)
    assert r.ledger.get(1).status == "open"
    assert "concealment_suspected" not in types(stay(r, 20_100, 21_000, poses=TORSO))


def test_pixel_radii_scale_with_frame_height():  # B2
    def events(image):
        r = rules()
        step(r, 0, [person((380, 240)), bottle(150, 100)], image=image)
        ev = []
        for ts in range(100, 401, 100):  # off the shelf, 110 px from the only person's box
            ev += step(r, ts, [person((380, 240)), bottle(230, 100)], image=image)
        return types(ev)

    assert events(None) == ["pick"]  # no image: the 720p values
    assert events(np.zeros((360, 640, 3), np.uint8)) == []  # 360p: near_px is 60


def test_hands_seen_far_away_rule_a_person_out():  # B3
    a, b = person(tid=1, gid="pA"), person((340, 240), tid=2, gid="pB")  # B never has a pose
    r = rules()
    step(r, 0, [a, b, bottle(150, 100)])
    ev = []
    for ts in range(100, 401, 100):  # the product is inside A's box, A's hand is visible and far away
        ev += step(r, ts, [a, b, bottle(215, 100)], hand(280, 230))
    assert [(e.type, e.subject_id) for e in ev] == [("pick", "pB")]

    r = rules()
    for ts in range(0, 1000, 100):
        step(r, ts, [a, b], hand(280, 230))
    ev = step(r, 1000, [a, b], changes=[change(5, 1000, 0, box=(170, 80, 200, 120))])  # A's box is closer
    for ts in range(1100, 2501, 100):
        ev += step(r, ts, [a, b])
    assert [(e.type, e.subject_id) for e in ev] == [("unknown_product_pick", "pB")]


def test_unknown_pick_is_held_and_dropped_when_restored_quickly():  # B4
    r = rules()
    ev = reach_and_change(r, restore_at=1800)
    assert types(ev) == ["reach"] and r.ledger.all() == []

    r = rules()  # leaving while it is held: confirmed at once
    for ts in range(0, 501, 100):
        step(r, ts, [person()], hand(100, 100))
    step(r, 1000, [person()], changes=[change(5, 1000, 0)])
    ev = stay(r, 1100, 1300, at=AT_DOOR)
    assert types(ev) == ["unknown_product_pick", "exit_risk"] and ev[1].payload["record_ids"] == [1]


def test_person_cut_off_by_the_bottom_edge_has_no_foot_point():  # B5
    image = np.zeros((480, 720, 3), np.uint8)
    r = rules()
    known_pick(r)
    ev = []
    for ts in range(1000, 1501, 100):  # box bottom on the frame edge, "foot" inside the door zone
        ev += step(r, ts, [person((600, 479))], image=image)
    assert not [t for t in types(ev) if t.startswith("exit")]
    ev = []
    for ts in range(1600, 2001, 100):
        ev += step(r, ts, [person((600, 470))], image=image)
    assert types(ev).count("exit_risk") == 1


def test_both_hands_in_one_shelf_are_one_reach():  # B6
    both = pose({KP_L_WRIST: (120, 100), KP_R_WRIST: (100, 100)})
    left = pose({KP_L_WRIST: (120, 100), KP_R_WRIST: (250, 150)})
    out = pose({KP_L_WRIST: (270, 150), KP_R_WRIST: (250, 150)})
    r = rules()
    ev = []
    for ts in range(0, 501, 100):
        ev += step(r, ts, [person()], both)
    for ts in range(600, 801, 100):
        ev += step(r, ts, [person()], left)
    ev += step(r, 900, [person()], out)
    assert [(e.ts_ms, e.type, e.payload) for e in ev] == [(900, "reach", {"shelf_id": "s1", "duration_ms": 800})]
