import json
import time

from apps.theft_detection.ledger import PickLedger
from core.types import BBox


def test_sink_rows_for_add_close_conceal_move():
    rows = []
    led = PickLedger(sink=rows.append)
    r = led.add("cam:1", "cam", "s1", 1000, "known", class_id=39, product_key="cam:7", origin=BBox(1, 2, 3, 4))
    assert (r.record_id, r.status) == (1, "open")
    led.mark_concealed(1, "pocket", 1500)
    led.move("cam:1", "p_000001", 1600)
    led.close(1, "exited", 2000)
    assert led.close(1, "returned", 2100) is None  # a record closes once
    assert [x["action"] for x in rows] == ["add", "conceal", "move", "close"]
    assert rows[0]["ts_ms"] == 1000 and rows[0]["pick_ts_ms"] == 1000 and rows[0]["origin"] == [1, 2, 3, 4]
    assert rows[2]["person_id"] == "p_000001" and rows[2]["from_person_id"] == "cam:1"
    last = rows[3]
    assert (last["ts_ms"], last["record_id"], last["status"], last["closed_ts_ms"]) == (2000, 1, "exited", 2000)
    assert (last["concealed"], last["concealed_where"], last["product_key"]) == (True, "pocket", "cam:7")
    json.dumps(rows)


def test_open_records_and_expiry():
    led = PickLedger()
    a = led.add("p1", "c", "s", 0, "known")
    b = led.add("p1", "c", "s", 1000, "unknown")
    led.add("p2", "c", "s", 1000, "unknown")
    led.close(b.record_id, "returned", 2000)
    assert [r.record_id for r in led.open_records("p1")] == [a.record_id]
    assert led.expire(10_000, ttl_ms=20_000) == []  # time alone does not close a record before the ttl
    assert [r.record_id for r in led.expire(20_001, ttl_ms=20_000)] == [1]
    assert (a.status, a.closed_ts_ms) == ("expired", 20_001)
    assert [r.record_id for r in led.open_records("p2")] == [3]
    led.expire(100_000, ttl_ms=20_000)  # long-closed records are dropped from memory
    assert [(r.record_id, r.status) for r in led.all()] == [(3, "expired")]
    led.expire(120_001, ttl_ms=20_000)
    assert led.all() == []


def test_open_records_index_follows_close_and_move():
    led = PickLedger()
    a = led.add("tmp", "c", "s", 0, "known")
    b = led.add("p1", "c", "s", 0, "known")
    c = led.add("tmp", "c", "s", 0, "unknown", change_id=4)
    led.close(c.record_id, "returned", 1)
    led.move("tmp", "p1", 2)
    assert led.open_records("p1") == [a, b] and led.open_records("tmp") == []
    assert [r.record_id for r in led.records("p1")] == [1, 2, 3] and c.change_ids == [4]
    assert led.open_records() == [a, b]


def test_move_without_records_leaves_no_index_entry():
    led = PickLedger()
    for i in range(50):  # every new track that gets its global id is merged like this
        led.move(f"cam:{i}", f"p{i}", i)
    assert led._by_person == {}


def test_open_records_scale_with_the_persons_records():
    led = PickLedger()
    for i in range(20_000):  # other people's closed picks
        led.close(led.add(f"o{i % 500}", "c", "s", i, "known").record_id, "returned", i)
    mine = led.add("p1", "c", "s", 0, "known")
    t0 = time.perf_counter()
    for _ in range(2000):
        led.open_records("p1")
    assert time.perf_counter() - t0 < 0.25 and led.open_records("p1") == [mine]
