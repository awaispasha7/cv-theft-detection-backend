import yaml
from collections import Counter

from training.behavior import build_index as bi
from training.behavior import meva_fetch as mf

ACT = """
- {'meta': 'x'}
- {'act': {'act2': {'person_picks_up_object': 1.0}, 'actors': [{'id1': 6, 'timespan': [{'tsr0': [100, 130]}]}, {'id1': 7, 'timespan': [{'tsr0': [100, 130]}]}], 'id2': 5, 'timespan': [{'tsr0': [100, 130]}]}}
- {'act': {'act2': {'person_transfers_object': 1.0}, 'actors': [{'id1': 6, 'timespan': [{'tsr0': [300, 360]}]}, {'id1': 8, 'timespan': [{'tsr0': [300, 360]}]}], 'id2': 6, 'timespan': [{'tsr0': [300, 360]}]}}
- {'act': {'act2': {'person_walks': 1.0}, 'actors': [{'id1': 6, 'timespan': [{'tsr0': [0, 500]}]}], 'id2': 7, 'timespan': [{'tsr0': [0, 500]}]}}
"""
TYPES = "- {'types': {'cset3': {'person': 1.0}, 'id1': 6}}\n- {'types': {'cset3': {'other': 1.0}, 'id1': 7}}\n- {'types': {'cset3': {'person': 1.0}, 'id1': 8}}\n"


def geom(actor, f0, f1, box="100 200 140 300"):
    return "".join(f"- {{'geom': {{'g0': '{box}', 'id1': {actor}, 'ts0': {f}}}}}\n" for f in range(f0, f1 + 1))


def test_parse_and_label_map():
    acts = mf.parse_activities(yaml.safe_load(ACT))
    assert [a["name"] for a in acts] == ["person_picks_up_object", "person_transfers_object", "person_walks"]
    assert acts[0]["actors"] == [6, 7] and (acts[0]["t0"], acts[0]["t1"]) == (100, 130)
    assert dict(mf.activity_counts(acts)) == {"pickup": 1, "handover": 1}
    assert mf.parse_types(yaml.safe_load(TYPES)) == {6: "person", 7: "other", 8: "person"}
    assert mf.LABELS["person_steals_object"] == "theft" and mf.LABELS["person_purchases"] == "pay"


def test_normal_windows_rule():
    # fps 10 -> 20-frame windows; every 2nd window, skipping any that touch a busy span
    w = mf.normal_windows({1: (0, 199)}, {1: [(45, 50)]}, 10, n_every=2)
    assert w == [(1, 0, 19), (1, 80, 99), (1, 120, 139), (1, 160, 179)]  # window 40-59 is busy
    assert w == mf.normal_windows({1: (0, 199)}, {1: [(45, 50)]}, 10, n_every=2)
    assert mf.normal_windows({1: (0, 10)}, {}, 10) == []  # shorter than one window


def test_split_rule_by_date():
    assert mf.split_of("2018-03-05") == "train" and mf.split_of("2018-03-11") == "train"
    assert mf.split_of("2018-03-12") == "val" and mf.split_of("2018-03-14") == "val"
    assert mf.split_of("2018-03-13") == "test" and mf.split_of("2018-03-15") == "test"
    assert mf.split_of("2018-04-01") is None
    dates = [d for ds in mf.SPLIT_DATES.values() for d in ds]
    assert len(dates) == len(set(dates))  # a date is in one split only


def test_clip_samples_boxes_scaled_and_actors():
    acts = mf.parse_activities(yaml.safe_load(ACT))
    types = mf.parse_types(yaml.safe_load(TYPES))
    g = mf.parse_geom(yaml.safe_load(geom(6, 0, 500) + geom(8, 300, 360) + geom(7, 100, 130)))
    info = {"fps": 10.0, "src_w": 1920, "src_h": 1080}
    pos, norm = bi.clip_samples("s", {}, info, acts, types, g)
    # actor 7 is not a person: pickup gives actor 6 only; transfer gives 6 and 8
    assert sorted((s["label"], s["actor"]) for s in pos) == [("handover", 6), ("handover", 8), ("pickup", 6)]
    b = pos[0]["boxes"][0]
    assert b[1:] == [50.0, 100.0, 70.0, 150.0]  # 1920x1080 -> 960x540 halves every coordinate
    # normal windows never overlap a busy frame of the same actor
    busy6 = [(100, 130), (300, 360)]
    for n in norm:
        if n["actor"] == 6:
            assert all(not (n["f0"] <= e and n["f1"] >= s) for s, e in busy6)
    n_every, kept = bi.pick_normal(norm, len(pos))
    assert n_every >= 1 and kept == norm[::n_every]


def test_normal_dropped_when_same_person_has_another_id_in_an_activity():
    info = {"fps": 10.0, "src_w": 960, "src_h": 540}
    types = {1: "person", 2: "person"}

    def run(box_b, span_b):
        acts = [{"name": "person_picks_up_object", "actors": [2], "spans": {2: [span_b]}, "t0": span_b[0], "t1": span_b[1]}]
        g = {1: {f: (100, 100, 140, 200) for f in range(0, 100)}, 2: {f: box_b for f in range(0, 100)}}
        c = Counter()
        _, norm = bi.clip_samples("s", {}, info, acts, types, g, same_person=c)
        return [n["actor"] for n in norm].count(1), c["n"]

    assert run((102, 100, 142, 200), (40, 60)) == (2, 3)  # overlapping B: A's 3 windows within 2 s of it go
    assert run((500, 100, 540, 200), (40, 60))[0] == 5 and run((500, 100, 540, 200), (40, 60))[1] == 0  # far away: all kept
    assert run((102, 100, 142, 200), (95, 99))[0] == 4  # B busy at 95-99: only the last window is within 2 s
