import json

from core.types import Event
from scripts.score_events import main, score


def ev(t_s, typ="pick", cam="cam_1", start_ms=0):
    return {"type": typ, "ts_ms": start_ms + round(t_s * 1000), "camera_id": cam, "subject_id": None, "payload": {}}


def row(t_s, typ="pick", cam=""):
    return {"time_s": str(t_s), "type": typ, "camera": cam}


def test_hits_misses_and_false_alarms():
    s = score([ev(10.5), ev(30), ev(50, "exit_risk")], [row(10), row(20)], tolerance_s=3)
    assert s["pick"] == {"truth": 2, "found": 1, "missed": 1, "false_alarms": 1, "recall": 0.5, "precision": 0.5}
    assert s["exit_risk"] == {"truth": 0, "found": 0, "missed": 0, "false_alarms": 1, "recall": None, "precision": 0.0}


def test_tolerance_edge_and_start_ms():
    assert score([ev(13, start_ms=7000)], [row(10)], 3, start_ms=7000)["pick"]["found"] == 1
    assert score([ev(13.001, start_ms=7000)], [row(10)], 3, start_ms=7000)["pick"]["found"] == 0
    assert score([ev(6.999)], [row(10)], 3)["pick"]["found"] == 0


def test_camera_filter_only_when_truth_names_one():
    events = [ev(10, cam="cam_2")]
    assert score(events, [row(10, cam="cam_1")])["pick"]["found"] == 0
    assert score(events, [row(10, cam="cam_2")])["pick"]["found"] == 1
    assert score(events, [row(10)])["pick"]["found"] == 1


def test_one_to_one_matching_takes_nearest_unused_event():
    # two truth rows close together, one event: only one can be found
    s = score([ev(11)], [row(10), row(12)], 3)["pick"]
    assert (s["found"], s["missed"], s["false_alarms"]) == (1, 1, 0)
    # each row takes its nearest event, none is reused
    s = score([ev(10.2), ev(11.9), ev(25)], [row(10), row(12)], 3)["pick"]
    assert (s["found"], s["missed"], s["false_alarms"]) == (2, 0, 1)
    # types never match each other
    s = score([ev(10, "return")], [row(10, "pick")], 3)
    assert s["pick"]["found"] == 0 and s["return"]["false_alarms"] == 1


def test_matching_maximises_hits_where_greedy_would_not():
    # greedy: 10 s takes 11.9 (nearest), then 12.9 has nothing left within 3 s -> 1 hit
    s = score([ev(8.0), ev(11.9)], [row(10), row(12.9)], 3)["pick"]
    assert (s["found"], s["missed"], s["false_alarms"]) == (2, 0, 0)


def test_accepts_event_objects():
    assert score([Event("pick", 10_000, "cam_1", None, {})], [row(10)])["pick"]["found"] == 1


def test_cli_reads_excel_utf8_bom_csv(tmp_path, capsys):
    events = tmp_path / "events.jsonl"
    events.write_text(json.dumps(ev(10.5)) + "\n", encoding="utf-8")
    truth = tmp_path / "truth.csv"
    truth.write_text("time_s,type,notes\n10,pick,hand\n", encoding="utf-8-sig")
    main(["--events", str(events), "--truth", str(truth), "--json"])
    assert json.loads(capsys.readouterr().out)["pick"]["found"] == 1
