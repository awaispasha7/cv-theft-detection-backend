"""scripts/second_opinion.py without the model: inputs from a batch run folder, rows, CSV and the veto list."""
import csv
import json
from dataclasses import asdict

import numpy as np
import pytest
import yaml

import scripts.second_opinion as so
from core.alerts.evidence import EvidenceConfig, EvidenceRecorder
from core.types import Alert, BBox, Frame
from tests.test_replay import _video


class FakeScorer:
    """P(yes) = mean brightness of the picture / 255, so a test can tell which input it got."""

    def __init__(self):
        self.calls = []

    def p_yes(self, content, images):
        self.calls.append(content)
        return float(images[0].mean()) / 255


def test_spread_takes_first_last_and_even_steps():
    assert so.spread(list(range(10, 22))) == [10, 12, 14, 17, 19, 21]
    assert so.spread([3, 4]) == [3, 4] and so.spread([]) == []


def test_tile_crops_upscales_and_draws_the_box_after_the_upscale():
    img = np.zeros((48, 64, 3), np.uint8)
    region = so.grow([[10, 10, 20, 30]], 2)
    assert region == (8, 8, 22, 32) and so.grow([[1, 1, 5, 5]], 4)[:2] == (0, 0)  # never left of / above the image
    t = so.tile(img, [[10, 10, 20, 30]], region, 2, so.RED)
    assert t.shape == (48, 28, 3)
    assert t[4, 4].tolist() == [0, 0, 255] and t[10, 10].tolist() == [0, 0, 0]  # box corner at (10 - 8) * 2
    assert so.tile(img, [[70, 0, 80, 10]], (70, 0, 80, 10), 1, so.RED) is None  # off the image


def test_grid_is_row_major_with_gaps_and_rgb():
    g = so.grid([np.full((10, 6, 3), (i, 0, 200), np.uint8) for i in range(5)])
    assert g.shape == (24, 26, 3)
    assert g[0, 0].tolist() == [200, 0, 0] and g[0, 10, 2] == 1 and g[14, 10, 2] == 4  # BGR in, RGB out, row by row
    assert g[14, 20].tolist() == list(so.GREY)  # no sixth tile


def _evidence(tmp_path, boxed=True, aid="a_000001"):
    """A real recorder clip: frame n (brightness 10 n) has the person on track 3 at x = 100 + n; alert at frame 19."""
    r = EvidenceRecorder(EvidenceConfig(dir=str(tmp_path / "evidence"), pre_s=2, post_s=0), threaded=False)
    for n in range(20):
        r.push(Frame("cam", n, n * 100, np.full((240, 320, 3), 10 * n, np.uint8)),
               [("p_1", 3, BBox(100 + n, 50, 140 + n, 150))] if boxed else [])
    a = Alert(aid, "exit_risk", "high", 1900, 1900, "cam", "p_1")
    r.record(a, [BBox(119, 50, 159, 150)])
    r.close()
    return a


def test_alert_image_is_six_crops_of_the_boxed_person_over_the_clip(tmp_path):
    a = _evidence(tmp_path)
    img, note = so.alert_image(tmp_path / "evidence" / a.evidence["clip"], "context", 1)
    assert note == "" and img.shape == (2 * 200 + 4, 3 * 140 + 8, 3)  # 40 x 100 box + 50 px round it (top cut at 0)
    assert img[50, 70].tolist() == [255, 0, 0]  # the red box's top edge, drawn on the first tile
    frames = [float(img[y + 10:y + 20, x + 10:x + 20].mean()) / 10 for y in (0, 204) for x in (0, 144, 288)]
    assert [round(f) for f in frames] == [0, 4, 8, 11, 15, 19]  # spread over the 20 boxed frames, in time order


def test_alert_image_says_why_it_has_no_input(tmp_path):
    a = _evidence(tmp_path, boxed=False)
    clip = tmp_path / "evidence" / a.evidence["clip"]
    assert so.alert_image(clip) == (None, "subject not boxed in the clip")
    clip.with_suffix(".boxes.json").unlink()
    assert so.alert_image(clip)[1].startswith("no boxes sidecar")
    assert so.alert_image(tmp_path / "missing.mp4") == (None, "no evidence clip")


def _run(tmp_path, alerts=()):
    rd = tmp_path / "batch" / "clip1"
    rd.mkdir(parents=True)
    video = _video(tmp_path / "v.mp4", 10, 30)  # 64 x 48; frame i (ts i * 100 ms) has brightness 20 + 5 i
    cfg = {"runtime": {"target_fps": 10}, "cameras": [{"id": "cam", "rtsp_url": video}]}
    (rd / "config.used.yaml").write_text(yaml.safe_dump(cfg), encoding="utf-8")
    ev = [{"type": "unknown_product_pick", "ts_ms": 2900, "camera_id": "cam", "subject_id": "p_1",
           "payload": {"record_id": 1, "shelf_id": "s", "change_id": 1, "bbox": [20.0, 16.0, 28.0, 24.0]}},
          {"type": "pick", "ts_ms": 2950, "camera_id": "cam", "subject_id": "p_2", "payload": {"record_id": 2, "class_id": 39}},
          {"type": "reach", "ts_ms": 100, "camera_id": "cam", "subject_id": "p_1", "payload": {}}]
    led = [{"action": "add", "record_id": 1, "pick_ts_ms": 1000, "origin": [20.0, 16.0, 28.0, 24.0]},
           {"action": "add", "record_id": 2, "pick_ts_ms": 2000, "origin": [40.0, 30.0, 50.0, 40.0]}]
    for name, rows in (("events", ev), ("ledger", led), ("alerts", alerts)):
        (rd / f"{name}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    return rd


def test_pick_items_take_the_ledger_pick_time_and_spot(tmp_path):
    items = so.pick_items(_run(tmp_path))
    assert [(i["event"]["payload"]["record_id"], i["pick_ts_ms"], i["spot"]) for i in items] == [
        (1, 1000, [20.0, 16.0, 28.0, 24.0]), (2, 2000, [40.0, 30.0, 50.0, 40.0])]  # a known pick: the product's first box


def test_pick_images_are_six_source_frames_round_the_pick(tmp_path):
    rd = _run(tmp_path)
    (img, note), (img2, _) = so.pick_images(rd, so.pick_items(rd), 1)
    assert note == "" and img.shape == (2 * 32 + 4, 3 * 32 + 8, 3)  # 8 px spot + 12 px round it
    means = [float(img[y + 1:y + 6, x + 1:x + 6].mean()) for y in (0, 36) for x in (0, 36, 72)]
    assert [round((m - 20) / 25) for m in means] == [0, 1, 2, 3, 4, 5]  # frames 0, 5, .. 25 = pick -1.0 .. +1.5 s
    assert img[12, 12].tolist() == [255, 255, 0]  # the yellow spot's corner (RGB)
    assert img2.shape == (2 * 33 + 4, 3 * 39 + 8, 3)  # 4 frames (the video ends at 2.9 s), crop cut at the image edge


def test_score_batch_rows_csv_and_veto_list_without_the_model(tmp_path, capsys, monkeypatch):
    a = _evidence(tmp_path)
    rd = _run(tmp_path, [asdict(a), {**asdict(a), "alert_id": "a_000002", "evidence": {}}])
    (tmp_path / "evidence").rename(rd / "evidence")
    fake = FakeScorer()
    monkeypatch.setattr(so, "Scorer", lambda: fake)
    assert so.main([str(tmp_path / "batch"), "--picks", "--veto-below", "0.7", "--pick-veto-below", "0.4"]) == 0
    rows = list(csv.DictReader((tmp_path / "batch" / "second_opinion.csv").read_text(encoding="utf-8").splitlines()))
    assert [(r["kind"], r["id"], r["question"], r["input"]) for r in rows] == [  # defaults: the TUNING choice
        ("alert", "a_000001", "staff", "context_x2"), ("alert", "a_000002", "staff", "context_x2"),
        ("pick", "1", "pick", "spot_x1"), ("pick", "2", "pick", "spot_x1")]
    staff, none, pick = rows[:3]
    assert abs(float(staff["p_keep"]) - (1 - float(staff["p_yes"]))) < 1e-4  # "yes, an employee" counts against it
    assert (none["p_yes"], none["veto"], none["note"]) == ("", "", "no evidence clip")
    assert pick["p_keep"] == pick["p_yes"] and pick["ts_s"] == "2.9"
    assert so.QUESTIONS["staff"][0] in fake.calls[0][2]["text"] and so.QUESTIONS["pick"][0] in fake.calls[1][2]["text"]
    # fake p_keep: alert 0.635 (< 0.7), picks 0.340 (< 0.4) and 0.431
    assert [r["veto"] for r in rows] == ["yes", "", "yes", "no"]
    assert "would remove 2 of 4 rows" in capsys.readouterr().out


def _no_model():
    raise AssertionError("the model must not be loaded")


def test_missing_folder_is_one_line_and_exit_2_before_the_model(tmp_path, capsys, monkeypatch):
    monkeypatch.setattr(so, "Scorer", _no_model)
    assert so.main([str(tmp_path / "nope")]) == 2
    err = capsys.readouterr().err
    assert err.count("\n") == 1 and "nope is not a folder" in err


def test_no_alerts_says_so_and_does_not_load_the_model(tmp_path, capsys, monkeypatch):
    monkeypatch.setattr(so, "Scorer", _no_model)
    rd = _run(tmp_path)  # no alerts; two picks
    assert so.main([str(rd.parent)]) == 0 and f"no alerts found in {rd.parent}" in capsys.readouterr().out
    (rd / "events.jsonl").write_text('{"type": "reach", "ts_ms": 1, "subject_id": "p", "payload": {}}\n', encoding="utf-8")
    assert so.main([str(rd.parent), "--picks"]) == 0 and "no alerts found" in capsys.readouterr().out
    (tmp_path / "empty").mkdir()
    assert so.main([str(tmp_path / "empty")]) == 0 and not list(tmp_path.rglob("second_opinion.csv"))


def test_a_corrupt_sidecar_or_moved_video_costs_only_its_own_rows(tmp_path, capsys, monkeypatch):
    a1, a2 = _evidence(tmp_path, aid="a_000001"), _evidence(tmp_path, aid="a_000002")
    (tmp_path / "evidence" / a2.evidence["clip"]).with_suffix(".boxes.json").write_text("[[0, [[1,", encoding="utf-8")
    rd = _run(tmp_path, [asdict(a1), asdict(a2)])
    (tmp_path / "evidence").rename(rd / "evidence")
    (tmp_path / "moved").mkdir()
    (tmp_path / "v.mp4").rename(tmp_path / "moved" / "v.mp4")
    monkeypatch.setattr(so, "Scorer", FakeScorer)
    csv_rows = lambda: list(csv.DictReader((rd.parent / "second_opinion.csv").read_text(encoding="utf-8").splitlines()))  # noqa: E731

    assert so.main([str(rd.parent), "--picks"]) == 1
    ok, bad, *picks = csv_rows()
    assert ok["p_yes"] and not ok["error"]
    assert bad["p_yes"] == "" and bad["error"].startswith("JSONDecodeError")
    assert all(p["p_yes"] == "" and "v.mp4 not found" in p["error"] and "--media" in p["error"] for p in picks)
    assert "3 of 4 rows failed" in capsys.readouterr().out

    assert so.main([str(rd.parent), "--picks", "--media", str(tmp_path / "moved")]) == 1  # the video found again
    assert [bool(r["p_yes"]) for r in csv_rows()] == [True, False, True, True]


def test_a_run_folder_works_as_well_as_a_batch_folder(tmp_path):
    rd = _run(tmp_path)
    assert so.run_dirs(rd) == [rd] and so.run_dirs(rd.parent) == [rd]


@pytest.mark.parametrize("q", list(so.QUESTIONS))
def test_every_question_points_at_its_box(q):
    text = so.QUESTIONS[q][0]
    assert text.endswith("?") and ("yellow box" if q == "pick" else "red boxes") in text
