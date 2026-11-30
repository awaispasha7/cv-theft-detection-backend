import csv
import json
import os
import subprocess
import sys

import numpy as np
import pytest
import torch
import yaml

from training.behavior import build_index as bi
from training.behavior import meva_fetch as mf
from training.behavior import train as TR
from training.behavior import tubes as T

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def test_window_is_2s_around_the_span_middle():
    cfg = T.TubeCfg()
    ts = T.slot_times(10.0, 10.6, cfg)  # short pickup: 2 s around 10.3
    assert len(ts) == 16 and ts[0] == pytest.approx(9.3625) and ts[-1] == pytest.approx(11.2375)
    ts = T.slot_times(0.0, 20.0, cfg)  # long span (pay): its middle 2 s
    assert ts[0] == pytest.approx(9.0625) and ts[-1] == pytest.approx(10.9375)
    assert T.slot_times(0.0, 0.4, cfg)[0] == pytest.approx(0.0625)  # clamped at the file start


def test_window_length_never_depends_on_the_span():
    # the label must not leak through the window: a 0.6 s pickup and an 11 s pay get the same window length
    for w in T.ALLOWED_WINDOWS_S:
        cfg = T.TubeCfg(window_s=w)
        for t0, t1 in ((10.0, 10.6), (10.0, 21.0), (5.0, 7.0)):
            ts = T.slot_times(t0, t1, cfg)
            assert ts[-1] - ts[0] == pytest.approx(w * 15 / 16) and (ts[0] + ts[-1]) / 2 == pytest.approx((t0 + t1) / 2)
    with pytest.raises(ValueError):
        T.TubeCfg(window_s=3.0)  # only the fixed, allowed windows
    assert not hasattr(T.TubeCfg(), "long_span")  # the span-length ("stretch") rule is gone


def test_box_interpolation_nearest_and_missing():
    boxes = [[0.0, 0, 0, 10, 20], [0.4, 40, 0, 50, 20], [1.5, 100, 0, 110, 20]]
    ts = np.array([0.2, 0.6, 1.3, 1.9, 2.1])
    b, miss = T.boxes_at(boxes, ts, 0.5)
    assert b[0].tolist() == [20, 0, 30, 20]  # gap 0.4 s <= 0.5: linear
    assert b[1][0] == 40 and b[2][0] == 100  # gap 1.1 s > 0.5: nearest box
    assert b[3][0] == 100 and b[4][0] == 100  # after the last box: held
    # missing = not interpolated and > 0.5 s from the nearest box
    assert miss.tolist() == [False, False, False, False, True]
    b1, m1 = T.boxes_at([[1.0, 1, 2, 3, 4]], np.array([1.0, 1.4, 1.6]), 0.5)
    assert b1.tolist() == [[1, 2, 3, 4]] * 3 and m1.tolist() == [False, False, True]


def test_skip_rule_on_short_spans():
    cfg = T.TubeCfg()
    span = lambda t0, t1: [[round(t0 + i / 30, 4), 0, 0, 10, 40] for i in range(int(round((t1 - t0) * 30)) + 1)]
    # 0.6 s pickup: 4 of 16 slots are > 0.5 s from its boxes (25 %, the limit) -> kept
    assert T.keep({"t0_s": 5.0, "t1_s": 5.6}, span(5.0, 5.6), cfg)
    # 0.3 s: 6 of 16 missing -> skipped
    assert not T.keep({"t0_s": 5.0, "t1_s": 5.3}, span(5.0, 5.3), cfg)


def _frame_with_person():
    img = np.zeros((540, 960, 3), np.uint8)
    img[200:300, 450:500] = (0, 0, 255)  # BGR red person box 50 x 100 px
    return img


def test_crop_full_and_lowres():
    box = np.array([[450, 200, 500, 300]] * 2, float)
    frames = [_frame_with_person()] * 2
    full = T.tube_from_frames(frames, box, T.TubeCfg(mode="full"))
    assert full.shape == (2, 112, 112, 3) and full.dtype == np.uint8
    c = full[0, 56, 56]
    assert c[0] > 200 and c[2] < 30  # RGB out: red in channel 0
    # square side = 100 x 1.25 = 125 px: the 50 px wide box fills 40 % of the width
    assert (full[0, 56, :, 0] > 128).sum() == pytest.approx(112 * 0.4, abs=2)
    low = T.degrade(frames[0], T.LOWRES, 40)
    assert low.shape == (240, 427, 3)
    lr = T.tube_from_frames(frames, box, T.TubeCfg(mode="lowres"))
    assert lr.shape == full.shape and lr[0, 56, 56, 0] > 150
    assert np.abs(lr.astype(int) - full.astype(int)).mean() > 0.5  # blurred / JPEG, not identical
    flipped = T.tube_from_frames(frames, box, T.TubeCfg(mode="full"), flip=True)
    assert np.array_equal(flipped, full[:, :, ::-1])
    edge = T.crop(frames[0], 0, 0, 100, 32)  # mostly outside the frame: black padding, no error
    assert edge.shape == (32, 32, 3) and edge[:16, :16].max() == 0


def test_read_frames_picks_the_nearest_frame(tmp_path):
    av = pytest.importorskip("av")
    path = str(tmp_path / "v.mp4")
    with av.open(path, "w") as c:
        s = c.add_stream("mpeg4", rate=30)
        s.width, s.height, s.pix_fmt, s.options = 64, 48, "yuv420p", {"qscale": "1"}
        for i in range(60):  # frame i: a white column at x = i
            img = np.zeros((48, 64, 3), np.uint8)
            img[:, i] = 255
            c.mux(s.encode(av.VideoFrame.from_ndarray(img, format="bgr24")))
        c.mux(s.encode())
    got = T.read_frames(path, np.array([0.5, 1.0, 1.9, 5.0]))
    assert [int(g.mean((0, 2)).argmax()) for g in got] == [15, 30, 57, 59]  # past the end: the last frame


def test_labels_exclude_theft(tmp_path):
    cols = "sample_id,dataset,split,video,fps,t0_s,t1_s,actor_id,label,src_label,box_file,min_h_px,med_h_px"
    with open(tmp_path / "samples.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(cols.split(","))
        for i, (split, label) in enumerate([("train", "pickup"), ("train", "theft"), ("val", "pay"), ("train", "normal")]):
            w.writerow([f"s{i}", "meva", split, "v.mp4", 30, 0, 2, 1, label, "x", f"boxes/s{i}.json", 50, 60])
    rows = T.load_samples(str(tmp_path), "train")
    assert [r["label"] for r in rows] == ["pickup", "normal"]
    assert [T.CLASSES.index(r["label"]) for r in rows] == [0, 4] and "theft" not in T.CLASSES
    assert len(T.load_samples(str(tmp_path))) == 3


def test_metrics_macro_f1_and_height_buckets():
    y = np.array([0, 0, 1, 1, 4, 4])
    p = np.array([0, 1, 1, 1, 4, 0])
    m = TR.metrics(y, p)
    assert m["recall"]["pickup"] == 0.5 and m["precision"]["putback"] == pytest.approx(0.6667, abs=1e-4)
    assert m["support"]["pay"] == 0 and m["confusion"][0] == [1, 1, 0, 0, 0]
    # macro-F1 over the 3 classes present: pickup 0.5, putback 0.8, normal 0.6667
    assert m["macro_f1"] == pytest.approx((0.5 + 0.8 + 2 / 3) / 3, abs=1e-4)
    rows = [{"med_h_px": h} for h in (50, 100, 140, 200, 300, 400)]  # x 240/540 -> 22, 44, 62, 89, 133, 178
    r = TR.report(rows, y, p)
    assert r["all"]["n"] == 6 and r["h>=60"]["n"] == 4 and r["h0-40"]["n"] == 1 and r["h100-up"]["n"] == 2


@pytest.mark.parametrize("name", TR.MODELS)
def test_two_step_cpu_train(name):
    torch.manual_seed(0)
    model = TR.build_model(name, pretrained=False)
    batches = [(torch.randint(0, 255, (2, 8, 32, 32, 3), dtype=torch.uint8), torch.tensor([0, 3]))] * 2
    opt = torch.optim.SGD(model.parameters(), lr=0.01)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: 1.0)
    before = [p.detach().clone() for p in model.parameters()]
    step = TR.run_epoch(model, batches, torch.nn.CrossEntropyLoss(), opt, sched,
                        torch.amp.GradScaler(enabled=False), torch.device("cpu"))
    assert step == 2
    assert any(not torch.equal(a, b) for a, b in zip(before, model.parameters()))
    model.eval()
    with torch.no_grad():
        x = TR.prep(batches[0][0])
        assert model(x).shape == (2, 5) and TR.embed(name, model, x).shape == (2, 1024 if name == "s3d" else 512)


def test_real_sample_tube_if_data_present():
    if not os.path.exists(os.path.join(TR.DATA, "samples.csv")):
        pytest.skip("no behaviour index")
    row = next(r for r in T.load_samples(TR.DATA, "val") if os.path.exists(r["video"]))
    for mode in ("full", "lowres"):
        t = T.make_tube(row, TR.DATA, T.TubeCfg(mode=mode))
        assert t.shape == (16, 112, 112, 3) and t.dtype == np.uint8 and t.std() > 1


ACT = """
- {'act': {'act2': {'person_picks_up_object': 1.0}, 'actors': [{'id1': 6, 'timespan': [{'tsr0': [100, 130]}]}], 'id2': 1, 'timespan': [{'tsr0': [100, 130]}]}}
- {'act': {'act2': {'person_puts_down_object': 1.0}, 'actors': [{'id1': 6}], 'id2': 2, 'timespan': [{'tsr0': [300, 310]}]}}
- {'act': {'act2': {'person_picks_up_object': 1.0}, 'actors': [{'id1': 8, 'timespan': [{'tsr0': [50, 60]}]}], 'id2': 3, 'timespan': [{'tsr0': [50, 60]}]}}
"""
TYPES = "- {'types': {'cset3': {'person': 1.0}, 'id1': 6}}\n- {'types': {'cset3': {'person': 1.0}, 'id1': 8}}\n"


def _geom():
    # actor 6 tracked 0..500, 100 px tall inside the pickup span 100..130, 50 px elsewhere; actor 8 has 2 boxes only
    g = "".join(f"- {{'geom': {{'g0': '100 200 140 {300 if 100 <= f <= 130 else 250}', 'id1': 6, 'ts0': {f}}}}}\n"
                for f in range(0, 501))
    g += "".join(f"- {{'geom': {{'g0': '10 10 20 30', 'id1': 8, 'ts0': {f}}}}}\n" for f in (50, 51))
    return mf.parse_geom(yaml.safe_load(g))


def _clip(stem, w=960, h=540):
    return {"stem": stem, "row": {"date": "2018-03-05"}, "info": {"fps": 10.0, "src_w": w, "src_h": h},
            "acts": mf.parse_activities(yaml.safe_load(ACT)), "types": mf.parse_types(yaml.safe_load(TYPES)),
            "geom": _geom()}


def test_box_file_covers_the_tube_window_heights_stay_the_span(tmp_path, monkeypatch):
    monkeypatch.setattr(bi, "OUT", str(tmp_path))
    rows, _ = bi.write_all([_clip("a"), _clip("portrait", 540, 960)], norm_every=50, planned=2)
    pick = next(r for r in rows if r["label"] == "pickup")
    assert (pick["t0_s"], pick["t1_s"]) == (10.0, 13.1)  # the span, as before
    with open(tmp_path / pick["box_file"]) as f:
        boxes = json.load(f)
    t = [b[0] for b in boxes]
    assert t[0] == pytest.approx(9.5) and t[-1] == pytest.approx(13.5)  # span middle 11.5 s +- 2 s, from geom
    assert pick["med_h_px"] == 100.0 and pick["min_h_px"] == 100.0  # span heights only
    cfg = T.TubeCfg(window_s=4.0)  # a 4 s tube now has a real box on every slot: none missing
    _, miss = T.boxes_at(boxes, T.slot_times(pick["t0_s"], pick["t1_s"], cfg), cfg.max_gap_s)
    assert not miss.any()
    # actor 6's put-down has no own timespan: the activity's span is used instead of crashing
    assert any(r["label"] == "putback" for r in rows)
    with open(tmp_path / "splits.json") as f:
        split = json.load(f)
    assert split["skipped_clips"] == {"portrait": "portrait source 540x960"}
    assert split["clips_indexed"] == 1 and split["dropped_positives_min_boxes"] == {"pickup": 1}  # actor 8
    assert not any("portrait" in r["sample_id"] for r in rows)


def _ckpt(tmp_path, **args):
    path = tmp_path / "run" / "best.pt"
    path.parent.mkdir()
    torch.save({"args": {"model": "s3d", "mode": "lowres", "size": 160, "window_s": 2.0, **args}, "model": {}}, path)
    return str(path)


def test_resume_and_test_take_settings_from_the_checkpoint(tmp_path):
    ck = _ckpt(tmp_path)
    with pytest.raises(SystemExit):  # a CLI value that differs from the checkpoint is refused
        TR.main(["--test", "--resume", ck, "--size", "112", "--data", str(tmp_path)])
    with pytest.raises(SystemExit):
        TR.main(["--test", "--resume", ck, "--window-s", "4", "--data", str(tmp_path)])
    with pytest.raises(SystemExit):  # --test without a checkpoint
        TR.main(["--test", "--model", "s3d", "--mode", "lowres"])
    a = type("A", (), {"model": None, "mode": None, "size": None, "window_s": None, "test": True})()
    TR.settle(a, torch.load(ck, weights_only=False))
    assert (a.model, a.mode, a.size, a.window_s) == ("s3d", "lowres", 160, 2.0)
    (tmp_path / "run" / "test_done.json").write_text("{}")
    with pytest.raises(SystemExit):  # once only
        TR.main(["--test", "--resume", ck, "--data", str(tmp_path)])


def test_cache_key_follows_the_boxes_and_the_cache_is_capped(tmp_path):
    (tmp_path / "b.json").write_text("[[0,1,2,3,4]]")
    row = {"sample_id": "s", "box_file": "b.json", "video": "v.mp4", "t0_s": "1", "t1_s": "2", "label": "pickup"}
    cfg, cache, data = T.TubeCfg(), str(tmp_path / "c"), str(tmp_path)
    p1 = T.cache_path(cache, row, cfg, data)
    (tmp_path / "b.json").write_text("[[0,1,2,3,5]]")  # same sample id, new boxes (an index rebuild)
    assert T.cache_path(cache, row, cfg, data) != p1
    assert T.check_cache_room(cache, [row], [cfg], data, floor_gb=0) == T.tube_bytes(cfg)
    with pytest.raises(T.CacheFull):  # over the cap
        T.check_cache_room(cache, [row], [cfg], data, cap_gb=1e-6, floor_gb=0)
    with pytest.raises(T.CacheFull):  # under the free-disk floor
        T.check_cache_room(cache, [row], [cfg], data, floor_gb=1e9)
    with pytest.raises(T.CacheFull):
        T.store_tube(os.path.join(cache, "x.npy"), np.zeros(4, np.uint8), floor_gb=1e9)
    assert not os.path.exists(os.path.join(cache, "x.npy"))


def test_macro_f1_counts_a_wrongly_predicted_absent_class():
    m = TR.metrics(np.array([0, 0]), np.array([0, 2]))  # handover predicted, never true: its F1 0 counts
    assert m["macro_f1"] == pytest.approx((2 / 3 + 0) / 2, abs=1e-4)


def test_scripts_import_under_python_isolated_mode():
    files = ("tubes.py", "train.py", "probe.py", "build_index.py", "export.py")
    code = "import runpy\n" + "".join(
        f"runpy.run_path({os.path.join(REPO, 'training', 'behavior', f)!r}, run_name='x')\n" for f in files)
    r = subprocess.run([sys.executable, "-I", "-c", code], cwd=os.path.dirname(REPO),
                       capture_output=True, text=True, timeout=300)
    assert r.returncode == 0, r.stderr[-2000:]


def test_tube_crop_is_one_static_box_for_every_class():
    # a 0.6 s pickup track inside a 2 s window and a fully tracked walking person both get one fixed box
    cfg = T.TubeCfg()
    short = [[10.0 + i / 30, 100 + i, 0, 140 + i, 100] for i in range(19)]  # 10.0..10.6 s, moving right
    b = T.tube_boxes(short, T.slot_times(10.0, 10.6, cfg), cfg)
    assert (b == b[0]).all() and b[0][0] == pytest.approx(109)  # the box at the window middle, 10.3 s
    walk = [[9.0 + i / 30, 3 * i, 0, 40 + 3 * i, 100] for i in range(61)]  # 9..11 s
    b = T.tube_boxes(walk, T.slot_times(9.0, 11.0, cfg), cfg)
    assert (b == b[0]).all() and b[0][0] == pytest.approx(90)  # the box at 10 s
    # the skip rule looks at the central 2 s for a 4 s window too: every window uses the same samples
    row = {"t0_s": 10.0, "t1_s": 10.6}
    assert T.keep(row, short, T.TubeCfg(window_s=4.0)) == T.keep(row, short, cfg) is True


def test_lowres_jitter_with_cache_is_refused(tmp_path):
    with pytest.raises(SystemExit):
        TR.main(["--model", "s3d", "--mode", "lowres", "--size", "112", "--window-s", "2", "--lowres-jitter", "--cache", str(tmp_path)])
