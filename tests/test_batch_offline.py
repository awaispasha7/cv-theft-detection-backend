import json
from pathlib import Path

import pytest
import yaml

from scripts import batch_offline as b
from tests.test_replay import _video

ROOT = Path(__file__).parents[1]
MEDIA = Path("D:/CV-Theft-Detection/test-media")
ZONE = {"shelves": [{"id": "s", "polygon": [[0, 0], [9, 0], [9, 9], [0, 9]]}]}


def _cfg(path, video, rois=None, offset=0, offline=None):
    cam = {"id": "c", "rtsp_url": f"../media/{video}", "start_offset_s": offset}
    if rois:
        cam["rois"] = rois
    raw = {"site": {"id": "t"}, "runtime": {"target_fps": 10}, "cameras": [cam], **({"offline": offline} if offline else {})}
    path.write_text(yaml.safe_dump(raw), encoding="utf-8")


def _base(tmp_path):
    p = tmp_path / "base.yaml"
    p.write_text(yaml.safe_dump({"site": {"id": "b"}, "runtime": {"target_fps": 7}, "models": {"x": 1},
                                 "cameras": [{"id": "z", "rtsp_url": "q.mp4"}], "replay": {"loop": True}}), encoding="utf-8")
    return p


@pytest.fixture
def world(tmp_path):
    media, cfgs = tmp_path / "media", tmp_path / "configs"
    media.mkdir(), cfgs.mkdir()
    for n in ("a", "b", "c"):
        _video(media / f"{n}.mp4", 10, 20)
    (media / "notes.txt").write_text("x")
    _cfg(cfgs / "a_1.yaml", "a.mp4", ZONE, offline={"seconds": 1})
    _cfg(cfgs / "a_2.yaml", "a.mp4", ZONE, offset=1)
    _cfg(cfgs / "b.yaml", "b.mp4", ZONE)
    _cfg(cfgs / "ghost.yaml", "ghost.mp4", ZONE)
    return media, cfgs, _base(tmp_path)


def _alert(ts_s, typ="theft_suspected", last_s=None):
    return {"ts_ms": int(ts_s * 1000), "last_ts_ms": int((last_s or ts_s) * 1000), "type": typ, "severity": "high",
            "subject_id": "p1", "camera_id": "c", "count": 1, "evidence": {"snapshot": "d/x.jpg", "clip": "d/x.mp4"}}


def fake(alerts=(), events=(), seen=None, fail=(), timeout=(), log=""):
    def runner(cfg_path, out, fps, evidence, timeout_s):
        stem = out.name
        if seen is not None:
            seen.append((stem, yaml.safe_load(cfg_path.read_text()), fps, evidence, timeout_s))
        if stem in fail:
            raise RuntimeError("boom")
        if stem in timeout:
            return {"status": "timeout", "footage_s": 0.0}
        (out / "events.jsonl").write_text("".join(json.dumps(e) + "\n" for e in events))
        (out / "alerts.jsonl").write_text("".join(json.dumps(a) + "\n" for a in alerts))
        (out / "run.log").write_text(log)
        return {"status": "ok", "footage_s": 2.0}
    return runner


def run(world, out, *extra, runner=None):
    media, cfgs, base = world
    return b.main(["--media", str(media), "--configs", str(cfgs), "--out", str(out), "--base", str(base), *extra],
                  runner=runner or fake())


def test_discovery_matches_configs_to_videos(world):
    media, cfgs, base = world
    runs, warnings = b.discover(media, cfgs, yaml.safe_load(base.read_text()))
    assert [(r["stem"], r["video"].name) for r in runs] == [("a_1", "a.mp4"), ("a_2", "a.mp4"), ("b", "b.mp4"), ("c", "c.mp4")]
    assert warnings == [f"config ghost.yaml matches no video in {media}"]
    gen = runs[-1]["raw"]  # video without a config: model sections of the base, one camera, no zones
    assert gen["models"] == {"x": 1} and "replay" not in gen and len(gen["cameras"]) == 1 and "rois" not in gen["cameras"][0]


def test_deep_merge_replaces_lists_and_scalars_merges_dicts():
    a = {"m": {"x": 1, "y": [1, 2]}, "s": 1}
    assert b.deep_merge(a, {"m": {"y": [3]}, "s": {"k": 1}}) == {"m": {"x": 1, "y": [3]}, "s": {"k": 1}}
    assert a["m"]["y"] == [1, 2]


def test_profile_and_offline_seconds_reach_the_run(world, tmp_path):
    seen = []
    prof = tmp_path / "p.yaml"
    prof.write_text("runtime: {target_fps: 3}\noffline: {seconds: 1}\n")
    out = tmp_path / "out"
    run(world, out, "--profile", str(prof), "--fps", "4", "--no-evidence", runner=fake(seen=seen))
    by = {s[0]: s for s in seen}
    assert by["a_2"][1]["runtime"]["target_fps"] == 3 and by["a_2"][1]["offline"] == {"seconds": 1}
    assert by["a_2"][2:4] == (4.0, False)
    assert by["a_1"][4] == 600.0  # the limit is at least 10 minutes
    assert yaml.safe_load((out / "a_1" / "config.used.yaml").read_text())["offline"] == {"seconds": 1}


def test_replay_reads_offline_seconds(tmp_path, monkeypatch):
    import scripts.replay_offline as ro
    from core.config import load_config
    p = tmp_path / "c.yaml"
    p.write_text(yaml.safe_dump({
        "site": {"id": "t", "timezone": "UTC"}, "runtime": {"target_fps": 10, "max_queue_frames": 5}, "storage": {"postgres_dsn": "x", "redis_url": "y"},
        "models": {"detector": {"type": "rtdetr", "engine_path": "", "onnx_path": "", "conf_threshold": 0.35, "iou_threshold": 0.5, "classes": {"person": 0, "product": [39]}},
                   "reid": {"type": "osnet_onnx", "onnx_path": "", "input_size": [128, 256], "similarity_threshold": 0.7}},
        "cameras": [{"id": "c", "rtsp_url": "v.mp4"}], "offline": {"seconds": 2.5}}))
    got = {}
    monkeypatch.setattr(ro, "Processor", lambda *a, **k: None)
    monkeypatch.setattr(ro, "run_offline", lambda cfg, proc, fps, seconds, start_ms: got.update(s=seconds, f=fps) or iter(()))
    ro.replay_to_dir(load_config(p), tmp_path / "o")
    assert got == {"s": 2.5, "f": 10}


def test_incident_scoring_window_slack_and_false_alerts():
    inc = [{"start_s": 10.0, "end_s": 12.0, "thief": "x", "note": ""}, {"start_s": 40.0, "end_s": 41.0, "thief": "", "note": ""}]
    alerts = [_alert(8.0), _alert(13), _alert(17.1), _alert(25)]  # 8.0 = start-2 and 17.0+ is past end+5
    r = b.score_incidents(alerts, inc)
    assert [i["detected"] for i in r["incidents"]] == [True, False]
    assert r["incidents"][0]["delay_s"] == -2.0 and (r["detected"], r["total"], r["false_alerts"]) == (1, 2, 2)
    assert b.score_incidents([_alert(5, last_s=11)], inc[:1])["detected"] == 1  # opened before, still updating inside
    assert b.score_incidents([_alert(5, last_s=11)], inc[:1])["false_alerts"] == 0
    assert b.score_incidents(alerts, [])["false_alerts"] == 4  # header-only file: no theft in this clip


def test_analyse_pick_like_and_truth_table(tmp_path):
    out, cfgs = tmp_path / "o", tmp_path / "c"
    out.mkdir(), cfgs.mkdir()
    ev = [{"type": "unknown_product_pick", "ts_ms": 10000, "camera_id": "c"}, {"type": "reach", "ts_ms": 30000, "camera_id": "c"}]
    (out / "events.jsonl").write_text("".join(json.dumps(e) + "\n" for e in ev))
    (cfgs / "s.truth.csv").write_text("time_s,type,camera,note\n11.0,pick,c,x\n30.0,reach,c,y\n")
    (cfgs / "s.incidents.csv").write_text("start_s,end_s,thief,note\n")
    warns = []
    a = b.analyse(out, b.load_sheet(cfgs / "s.truth.csv", "truth", warns), b.load_sheet(cfgs / "s.incidents.csv", "incidents", warns))
    assert warns == []
    assert a["truth"]["pick"]["found"] == 0 and a["pick_like"]["found"] == 1 and a["truth"]["reach"]["found"] == 1
    assert a["incident_score"]["total"] == 0


def _read(out, stem="a_1"):
    return json.loads((out / stem / "done.json").read_text())


def test_resume_force_failures_report_and_exit_code(world, tmp_path):
    out = tmp_path / "out"
    (world[1] / "a_1.incidents.csv").write_text("start_s,end_s,thief,note\n0.5,1,man,steals\n")
    seen = []
    code = run(world, out, runner=fake(alerts=[_alert(1.0), _alert(9)], seen=seen, timeout=("b",)))
    assert code == 1 and len(seen) == 4  # b timed out, the batch went on to c
    assert json.loads((out / "b" / "done.json").read_text())["status"] == "timeout"
    seen.clear()
    run(world, out, runner=fake(seen=seen))  # resume: only the not-ok run again
    assert [s[0] for s in seen] == ["b"]
    seen.clear()
    assert run(world, out, runner=fake(seen=seen, fail=("c",))) == 0 and seen == []
    run(world, out, "--force", runner=fake(seen=seen, fail=("c",)))
    assert len(seen) == 4
    s = json.loads((out / "summary.json").read_text())
    assert s["totals"]["runs"] == 4 and s["totals"]["runs_not_ok"] == 1  # c raised
    done = json.loads((out / "c" / "done.json").read_text())
    assert done["status"] == "failed" and "boom" in done["error"] and done["no_zones"]
    run(world, out, "--force", runner=fake(alerts=[_alert(1.0), _alert(9)]))
    s = json.loads((out / "summary.json").read_text())
    t = s["totals"]
    assert (t["incidents_detected"], t["incidents_total"], t["false_alerts"]) == (1, 1, 1) and t["runs_not_ok"] == 0
    text = (out / "REPORT.md").read_text()
    assert "[snapshot](a_1/evidence/d/x.jpg)" in text and "[clip](a_1/evidence/d/x.mp4)" in text
    assert "No zones drawn" in text and "ghost.yaml matches no video" in text
    assert run(world, out) == 0


def test_a_run_that_never_finished_is_not_ok(world, tmp_path):
    out = tmp_path / "out"
    run(world, out, "--only", "b")
    assert (out / "b" / "done.json").exists() and not (out / "a_1").exists()
    (out / "b" / "done.json").write_text("{broken")
    seen = []
    run(world, out, "--only", "b", runner=fake(seen=seen))
    assert [s[0] for s in seen] == ["b"]


def test_smoke_real_pipeline_three_second_window(tmp_path):
    clip = MEDIA / "Shoplifting017_x264.mp4"
    base = ROOT / "configs" / "replay.sample.yaml"
    needed = [ROOT / "models" / n for n in ("rtdetr_r50vd_dyn.onnx", "osnet_x1_0.onnx", "rtmpose_s_256x192.onnx")]
    if not (clip.exists() and base.exists() and all(m.exists() for m in needed)):
        pytest.skip("clip or models missing")
    import onnxruntime as ort
    if "CUDAExecutionProvider" not in ort.get_available_providers():
        pytest.skip("no CUDA provider")
    media = tmp_path / "media"
    media.mkdir()
    (media / clip.name).write_bytes(clip.read_bytes())
    cfgs = tmp_path / "configs"
    cfgs.mkdir()
    prof = tmp_path / "p.yaml"
    prof.write_text("offline: {seconds: 3}\nruntime: {tensorrt: false}\n")
    out = tmp_path / "out"
    code = b.main(["--media", str(media), "--configs", str(cfgs), "--out", str(out), "--base", str(base),
                   "--profile", str(prof), "--no-evidence"])
    done = json.loads((out / "Shoplifting017_x264" / "done.json").read_text())
    assert code == 0 and done["status"] == "ok" and 2.5 < done["footage_s"] < 3.5 and done["no_zones"]
    assert (out / "REPORT.md").exists()


def test_force_rerun_that_fails_leaves_no_stale_results(world, tmp_path):
    out = tmp_path / "out"
    (world[1] / "a_1.incidents.csv").write_text("start_s,end_s,thief,note\n0.5,1,man,steals\n")
    run(world, out, "--only", "a_1", runner=fake(alerts=[_alert(1.0)], events=[{"type": "reach", "ts_ms": 1, "camera_id": "c"}]))
    assert _read(out)["analysis"]["incident_score"]["detected"] == 1
    assert run(world, out, "--only", "a_1", "--force", runner=fake(fail=("a_1",))) == 1
    d = _read(out)
    assert d["status"] == "failed" and d["analysis"].get("alerts", []) == [] and not (out / "a_1" / "alerts.jsonl").exists()
    t = json.loads((out / "summary.json").read_text())["totals"]  # a failed run is not scored: no missed incident
    assert t["incidents_total"] == 0 and t["false_alerts"] == 0 and t["footage_hours"] == 0
    assert "not scored" in (out / "REPORT.md").read_text()


def test_interrupted_run_is_not_done_and_report_is_still_written(world, tmp_path):
    out = tmp_path / "out"
    run(world, out, "--only", "b")

    def ctrl_c(cfg_path, o, fps, evidence, timeout_s):
        raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        run(world, out, "--only", "b", "--force", runner=ctrl_c)
    assert not (out / "b" / "done.json").exists()
    assert "| b | - | - | - | - | - | - | - | not run |" in (out / "REPORT.md").read_text()
    seen = []
    run(world, out, "--only", "b", runner=fake(seen=seen))
    assert [x[0] for x in seen] == ["b"]


def test_bad_sheets_and_configs_do_not_stop_the_batch(world, tmp_path):
    out, cfgs = tmp_path / "out", world[1]
    (cfgs / "a_1.truth.csv").write_bytes("time_s,type,camera,note\n,,,\n5\nxx,pick,c,caf\xe9\n7,reach,c,ok\n".encode("cp1252"))
    (cfgs / "a_1.incidents.csv").write_text('start_s,end_s,thief,note\n1,2,"man, tall","a, b"\n9,3,x,end before start\nfoo,4,x,y\n', encoding="utf-8")
    (cfgs / "a_2.truth.csv").write_text("time_s,type\n3,reach\n", encoding="utf-8")
    (cfgs / "a_2.yaml").write_text(yaml.safe_dump({"cameras": [{"id": "c", "rtsp_url": "../media/a.mp4", "rois": None}]}))
    assert run(world, out, runner=fake(events=[{"type": "reach", "ts_ms": 7000, "camera_id": "c"}])) == 0
    text = (out / "REPORT.md").read_text()
    for needle in ("a_1.truth.csv line 3", "a_1.truth.csv line 4", "a_1.incidents.csv line 3", "a_1.incidents.csv line 4"):
        assert needle in text, needle
    assert _read(out)["analysis"]["truth"]["reach"]["found"] == 1
    assert _read(out)["analysis"]["incident_score"]["total"] == 1 and _read(out, "a_2")["no_zones"]


def test_analysis_that_raises_is_recorded_not_fatal(world, tmp_path):
    out = tmp_path / "out"

    def torn(cfg_path, o, fps, evidence, timeout_s):
        (o / "alerts.jsonl").write_text('{"ts_ms": 1, "ty')
        return {"status": "ok", "footage_s": 1.0}

    run(world, out, runner=torn)
    d = _read(out)
    assert d["analysis"] == {} and "analysis_error" in d and (out / "REPORT.md").exists() and (out / "c" / "done.json").exists()


def test_matched_config_replays_the_discovered_file(world, tmp_path):
    seen = []
    run(world, tmp_path / "out", runner=fake(seen=seen))
    assert {s[0]: s[1]["cameras"][0]["rtsp_url"] for s in seen}["b"] == str((world[0] / "b.mp4").resolve())


def test_relative_paths_and_case_insensitive_names(world, tmp_path, monkeypatch):
    (world[1] / "b.yaml").write_text((world[1] / "b.yaml").read_text().replace("b.mp4", "B.MP4"))
    monkeypatch.chdir(tmp_path)
    seen = []
    b.main(["--media", "media", "--configs", "configs", "--out", "rel_out", "--base", "base.yaml"], runner=fake(seen=seen))
    assert (tmp_path / "rel_out" / "REPORT.md").exists()
    assert sorted(s[0] for s in seen) == ["a_1", "a_2", "b", "c"]
    assert [x for x in seen if x[0] == "b"][0][1]["cameras"][0]["rois"] == ZONE  # B.MP4 matched b.mp4: its own config, not a generated one


def test_only_does_not_shrink_the_report(world, tmp_path):
    out = tmp_path / "out"
    run(world, out, "--only", "b")
    assert "| a_1 | - | - | - | - | - | - | - | not selected |" in (out / "REPORT.md").read_text()
    run(world, out)
    run(world, out, "--only", "b", "--force")
    text = (out / "REPORT.md").read_text()
    assert json.loads((out / "summary.json").read_text())["totals"]["runs"] == 4
    assert "| a_1 |" in text and "| not selected |" not in text


def test_changed_settings_rerun_and_unchanged_do_not(world, tmp_path):
    out, prof, seen = tmp_path / "out", tmp_path / "p.yaml", []
    run(world, out)
    run(world, out, runner=fake(seen=seen))
    assert seen == []
    prof.write_text("runtime: {target_fps: 3}\n")
    run(world, out, "--profile", str(prof), runner=fake(seen=seen))
    assert len(seen) == 4


def test_unreadable_video_is_a_failed_run_without_calling_the_runner(world, tmp_path):
    (world[0] / "bad.mp4").write_bytes(b"not a video")
    seen = []
    assert run(world, tmp_path / "out", runner=fake(seen=seen)) == 1
    assert "bad" not in [s[0] for s in seen]
    d = _read(tmp_path / "out", "bad")
    assert d["status"] == "failed" and "cannot read video" in d["error"]


def test_discovery_warnings_and_refused_profile(world, tmp_path):
    media, cfgs, base = world
    _cfg(cfgs / "c.yaml", "a.mp4", ZONE)  # same name as the generated run for c.mp4
    two = yaml.safe_load((cfgs / "b.yaml").read_text())
    two["cameras"].append(two["cameras"][0])
    (cfgs / "two.yaml").write_text(yaml.safe_dump(two))
    runs, warnings = b.discover(media, cfgs, yaml.safe_load(base.read_text()))
    assert [r["stem"] for r in runs].count("c") == 1
    assert any("c.yaml" in w and "same" in w for w in warnings) and any("two.yaml" in w and "camera" in w for w in warnings)
    prof = tmp_path / "p.yaml"
    prof.write_text("cameras: []\n")
    assert run(world, tmp_path / "out", "--profile", str(prof)) == 2 and not (tmp_path / "out" / "REPORT.md").exists()


def test_report_survives_corrupt_done_json_and_flags_missing_model_and_spaces(world, tmp_path):
    out = tmp_path / "out"
    (world[1] / "a_1.incidents.csv").write_text("start_s,end_s,thief,note\n")
    run(world, out, runner=fake(log="WARNING: no detector model file (x): nothing will be detected\n",
                                alerts=[{**_alert(1), "evidence": {"snapshot": "d/a b.jpg", "clip": None}}]))
    (out / "b" / "done.json").write_text("{broken")
    assert run(world, out, "--only", "a_1") == 1
    text = (out / "REPORT.md").read_text()
    assert "unreadable result" in text and "ran WITHOUT a detection model" in text
    assert "(<a_1/evidence/d/a b.jpg>)" in text
    assert "false alerts in" in text and "hours of footage with an incidents sheet" in text


def test_max_hours_stops_starting_runs(world, tmp_path):
    seen = []
    assert run(world, tmp_path / "out", "--max-hours", "0", runner=fake(seen=seen)) == 1
    assert seen == [] and "not run" in (tmp_path / "out" / "REPORT.md").read_text()


def test_time_limit_is_five_times_footage_but_at_least_ten_minutes():
    assert b.time_limit(30) == 600 and b.time_limit(200) == 1000


def test_cli_seconds_beats_offline_seconds(tmp_path, monkeypatch):
    import scripts.replay_offline as ro
    from core.config import load_config
    got = {}
    monkeypatch.setattr(ro, "Processor", lambda *a, **k: None)
    monkeypatch.setattr(ro, "run_offline", lambda cfg, proc, fps, seconds, start_ms: got.update(s=seconds) or iter(()))
    p = tmp_path / "c.yaml"
    p.write_text(yaml.safe_dump({
        "site": {"id": "t", "timezone": "UTC"}, "runtime": {"target_fps": 10, "max_queue_frames": 5},
        "storage": {"postgres_dsn": "x", "redis_url": "y"},
        "models": {"detector": {"type": "rtdetr", "engine_path": "", "onnx_path": "", "conf_threshold": 0.35, "iou_threshold": 0.5,
                                "classes": {"person": 0, "product": [39]}},
                   "reid": {"type": "osnet_onnx", "onnx_path": "", "input_size": [128, 256], "similarity_threshold": 0.7}},
        "cameras": [{"id": "c", "rtsp_url": "v.mp4"}], "offline": {"seconds": 2.5}}))
    ro.replay_to_dir(load_config(p), tmp_path / "o", seconds=1)
    assert got["s"] == 1


def test_run_process_timeout_kills_a_chatty_child(tmp_path, monkeypatch):
    import time
    (tmp_path / "scripts").mkdir()
    (tmp_path / "scripts" / "replay_offline.py").write_text(
        "import sys, time\nsys.stdout.write('x' * 1_000_000)\nsys.stdout.flush()\ntime.sleep(60)\n")
    monkeypatch.setattr(b, "ROOT", tmp_path)
    out = tmp_path / "o"
    out.mkdir()
    t0 = time.monotonic()
    res = b.run_process(tmp_path / "c.yaml", out, None, False, 2)
    assert res["status"] == "timeout" and time.monotonic() - t0 < 20
    assert (out / "run.log").stat().st_size >= 1_000_000


def test_real_incidents_files_parse(tmp_path):
    src = ROOT / "configs" / "samples"
    files = sorted(src.glob("*.incidents.csv"))
    if not files:
        pytest.skip("no incidents files in configs/samples")
    for f in files:
        warns = []
        b.load_sheet(f, "incidents", warns)
        assert warns == [], (f.name, warns)
    for f in sorted(src.glob("*.truth.csv")):
        warns = []
        b.load_sheet(f, "truth", warns)
        assert warns == [], (f.name, warns)


def test_ok_run_with_failed_analysis_is_rerun_on_resume(world, tmp_path):
    out = tmp_path / "out"

    def torn(cfg_path, o, fps, evidence, timeout_s):
        (o / "alerts.jsonl").write_text('{"ts_ms": 1, "ty')
        return {"status": "ok", "footage_s": 1.0}

    run(world, out, "--only", "b", runner=torn)
    seen = []
    run(world, out, "--only", "b", runner=fake(seen=seen))
    assert [x[0] for x in seen] == ["b"] and "analysis_error" not in _read(out, "b")


def test_unusable_sheet_means_not_scored_but_header_only_means_no_theft(tmp_path):
    for name, text, expect_none in (("bad_header", "a;b;c\n1;2;3\n", True), ("all_bad", "start_s,end_s,thief,note\nx,y,,\n", True),
                                    ("header_only", "start_s,end_s,thief,note\n", False)):
        f, warns = tmp_path / f"{name}.csv", []
        f.write_text(text)
        assert (b.load_sheet(f, "incidents", warns) is None) == expect_none, name
        assert bool(warns) == expect_none, name
    f = tmp_path / "t.csv"
    f.write_text("x;y\n1;2\n")
    assert b.load_sheet(f, "truth", []) is None


def test_run_with_unusable_incidents_sheet_adds_no_false_alerts(world, tmp_path):
    (world[1] / "a_1.incidents.csv").write_text("a;b;c\n1;2;3\n")
    out = tmp_path / "out"
    run(world, out, runner=fake(alerts=[_alert(1.0)]))
    assert "incident_score" not in _read(out)["analysis"]
    assert json.loads((out / "summary.json").read_text())["totals"]["false_alerts"] == 0


def _boxed(ts_s, *boxes, last_s=None):
    return {**_alert(ts_s, last_s=last_s), "payload": {"person_boxes": list(boxes)}}


def test_person_check_right_wrong_unknown_false():
    inc = [{"start_s": 10.0, "end_s": 20.0, "thief": "x", "note": ""}]
    thief = [{"time_s": 10.0, "x": 50.0, "y": 50.0, "incident": 1}, {"time_s": 12.0, "x": 70.0, "y": 50.0, "incident": 1},
             {"time_s": 30.0, "x": 0.0, "y": 0.0, "incident": 1}]
    alerts = [_boxed(11, [55, 40, 65, 60]),  # interpolated point (60, 50): right
              _boxed(12.5, [0, 0, 10, 10]),  # nearest point (12 s) is far from the box: wrong person
              _boxed(20, [55, 40, 65, 60]),  # inside the window, no point within 1.5 s: unknown
              _boxed(40, [0, 0, 10, 10]),  # outside every window
              _alert(11)]  # no box: not checkable
    r = b.score_incidents(alerts, inc, thief)
    assert r["verdicts"] == ["right", "wrong_person", "unknown", "false", "unknown"]
    assert (r["right_detected"], r["wrong_alerts"], r["wrong_person"], r["unknown_alerts"]) == (1, 2, 1, 2)
    assert r["detected"] == 1 and r["false_alerts"] == 1  # time-only numbers unchanged
    assert b.score_incidents(alerts[1:], inc, thief)["right_detected"] == 0
    assert "verdicts" not in b.score_incidents(alerts, inc)
    split = _boxed(11, [0, 0, 10, 10], [55, 40, 65, 60])  # two boxes on one id: either may hold the thief
    old = {**_alert(11), "payload": {"bbox": [55, 40, 65, 60]}}  # alerts of the first I1 runs
    assert b.score_incidents([split, old], inc, thief)["verdicts"] == ["right", "right"]


def test_incident_with_only_uncheckable_alerts_is_not_checked():
    inc = [{"start_s": 10.0, "end_s": 20.0, "thief": "x", "note": ""}, {"start_s": 50.0, "end_s": 60.0, "thief": "y", "note": ""}]
    r = b.score_incidents([_boxed(15, [0, 0, 10, 10])], inc, [])  # header-only thief sheet
    assert [i["right"] for i in r["incidents"]] == [None, False] and (r["right_detected"], r["unchecked"]) == (0, 1)


def test_thief_point_rules_grown_box_and_members():
    one = [{"time_s": 10.0, "x": 100.0, "y": 100.0, "incident": 1}, {"time_s": 14.0, "x": 200.0, "y": 100.0, "incident": 1}]
    assert b.thief_at(one, 11.4) == [(100.0, 100.0)]  # 4 s apart: no interpolation, nearest within 1.5 s
    assert b.thief_at(one, 12.0) == []
    group = [{"time_s": 5.0, "x": x, "y": 0.0, "incident": 1} for x in (1.0, 2.0)] + [{"time_s": 6.0, "x": 9.0, "y": 0.0, "incident": 1}]
    assert b.thief_at(group, 5.2) == [(1.0, 0.0), (2.0, 0.0)]  # unnamed members: the rows at the nearest time
    two = [{"time_s": t, "x": x, "y": 0.0, "incident": 1, "member": m}
           for t, x, m in ((46, 10.0, "blonde"), (47, 300.0, "cap"), (53, 120.0, "grey"), (54, 200.0, "cap"), (56, 140.0, "grey"))]
    assert b.thief_at(two, 46.6) == [(10.0, 0.0), (300.0, 0.0)]  # each member's own nearest row, not only the 47 s one
    assert b.thief_at(two, 54.5) == [(200.0, 0.0), (130.0, 0.0)]  # interpolated within a member, never across members
    assert b._on_thief([[0, 0, 100, 100]], [(104.0, 50.0)]) and not b._on_thief([[0, 0, 100, 100]], [(106.0, 50.0)])


def test_thief_sheet_reaches_the_report_and_rescore(world, tmp_path):
    out, cfgs = tmp_path / "out", world[1]
    (cfgs / "a_1.incidents.csv").write_text("start_s,end_s,thief,note\n0.5,1,man,steals\n")
    run(world, out, runner=fake(alerts=[_boxed(1.0, [0, 0, 10, 10]), _boxed(9, [0, 0, 10, 10])]))
    assert "verdicts" not in _read(out)["analysis"]["incident_score"]  # thefts but no thief sheet: not checked
    assert _read(out, "b")["analysis"].get("incident_score") is None
    (cfgs / "a_1.thief.csv").write_text("time_s,x,y,incident,note\n1.0,5,5,1,\nbad,1,1,1,\n7,1,1,2,\n")
    (cfgs / "b.incidents.csv").write_text("start_s,end_s,thief,note\n")
    seen = []
    assert run(world, out, "--rescore", runner=fake(seen=seen)) == 0 and seen == []
    assert _read(out)["analysis"]["incident_score"]["verdicts"] == ["right", "false"]
    assert _read(out, "b")["analysis"]["incident_score"]["verdicts"] == ["false", "false"]  # no theft: no sheet needed
    t = json.loads((out / "summary.json").read_text())["totals"]
    assert (t["incidents_right"], t["incidents_checked"], t["wrong_alerts"], t["checked_runs"]) == (1, 1, 3, 2)
    text = (out / "REPORT.md").read_text()
    assert "a_1.thief.csv line 3" in text and "[false]" in text and "s, right person" in text  # the incident line
    assert "a_1.thief.csv: incident 2 is not a row of the incidents sheet" in text


def test_thief_incident_numbers_are_incident_sheet_rows(tmp_path):
    f, warns = tmp_path / "s.incidents.csv", []
    f.write_text("start_s,end_s,thief,note\nbad,1,x,y\n10,20,x,y\n")
    inc = b.load_sheet(f, "incidents", warns)
    assert [i["n"] for i in inc] == [2] and warns  # the skipped first row keeps its number
    thief = [{"time_s": 15.0, "x": 5.0, "y": 5.0, "incident": 2}]
    assert b.score_incidents([_boxed(15, [0, 0, 10, 10])], inc, thief)["verdicts"] == ["right"]
