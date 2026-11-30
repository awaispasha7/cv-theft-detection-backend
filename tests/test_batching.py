import time
from pathlib import Path

import cv2
import numpy as np
import pytest

import core.vision.ort as ort_mod
from core.types import BBox, Frame
from core.vision.detectors.rtdetr import RtDetrDetector
from core.vision.reid.osnet import OsNetEmbedder
from core.vision.ort import MAX_BATCH, create_session, engine_cache_dir

MEDIA = Path(r"D:\CV-Theft-Detection\test-media")
VIDEOS = ["bottle-detection.mp4", "people-detection.mp4", "store-aisle-detection.mp4"]  # 640x360, 768x432, 720x404
DYN = [Path("models/rtdetr_r18vd_dyn.onnx"), Path("models/rtdetr_r50vd_dyn.onnx")]
FIXED = Path("models/rtdetr_r50vd.onnx")
POSE = Path("models/rtmpose_s_256x192.onnx")
CACHE = "models/trt_cache"


def need(path: Path) -> str:
    if not path.exists():
        pytest.skip(f"{path} missing")
    return str(path)


def frames() -> list[Frame]:
    out = []
    for i, name in enumerate(VIDEOS):
        cap = cv2.VideoCapture(need(MEDIA / name))
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(cap.get(cv2.CAP_PROP_FRAME_COUNT) * 0.6))
        ok, img = cap.read()
        cap.release()
        assert ok
        out.append(Frame(f"cam{i}", 0, 0, img))
    return out


def assert_same(a, b, px: float, ds: float, floor: float = 0.4):
    """Every detection above `floor` in one list has a twin (same class, box and score) in the other."""
    for x, y in ((a, b), (b, a)):
        for d in (d for d in x if d.score >= floor):
            assert any(
                e.class_id == d.class_id and abs(e.score - d.score) <= ds
                and max(abs(getattr(e.bbox, k) - getattr(d.bbox, k)) for k in ("x1", "y1", "x2", "y2")) <= px
                for e in y
            ), d


@pytest.mark.parametrize("model", DYN, ids=lambda p: p.stem)
def test_detect_batch_equals_detect(model):
    det = RtDetrDetector("", need(model), conf_threshold=0.3)
    assert det.batched
    fs = frames()
    fs = fs + fs[:2]  # 5 frames: more than one TensorRT-profile batch
    assert len(fs) > MAX_BATCH
    batch = det.detect_batch(fs)
    assert len(batch) == len(fs) and sum(len(r) for r in batch) > 5
    for f, got in zip(fs, batch):
        assert_same(got, det.detect(f), px=1.0, ds=0.01)


def test_fixed_batch_model_still_loops():
    det = RtDetrDetector("", need(FIXED), conf_threshold=0.3)
    assert not det.batched
    fs = frames()[:2]
    for got, f in zip(det.detect_batch(fs), fs, strict=True):
        assert_same(got, det.detect(f), px=0.01, ds=1e-4)


def test_cuda_batch_size_changes_keep_one_shape():
    # On CUDA a new batch size re-plans every convolution (~80 ms): the detector pads to the largest batch seen.
    det = RtDetrDetector("", need(DYN[0]), conf_threshold=0.3)
    if det._rt.session.get_providers()[0] != "CUDAExecutionProvider":
        pytest.skip("needs the CUDA provider")
    fs = frames()
    det.detect_batch(fs)  # warm-up: plans the 3-frame shape
    t3 = []
    for _ in range(3):
        t = time.perf_counter()
        det.detect_batch(fs)
        t3.append(time.perf_counter() - t)
    results = []
    for n in (3, 2, 3, 1, 3):  # e.g. a camera dropping out and coming back
        t = time.perf_counter()
        results.append(det.detect_batch(fs[:n]))
        assert time.perf_counter() - t < 2 * sorted(t3)[1], f"{n} frames: re-planned?"
    for n, got in zip((3, 2, 3, 1, 3), results):  # per-frame detect last: its batch of 1 would re-plan the timed calls
        assert len(got) == n
        for r, f in zip(got, fs):
            assert_same(r, det.detect(f), px=1.0, ds=0.01)


def test_engine_path_is_refused(tmp_path):
    engine = tmp_path / "rtdetr.engine"
    engine.write_bytes(b"not an engine")
    with pytest.raises(ValueError, match="runtime.tensorrt"):
        RtDetrDetector(str(engine), "")
    blank = Frame("c", 0, 0, np.zeros((64, 64, 3), np.uint8))
    for path in ("", str(tmp_path / "missing.engine")):  # as before: no engine, no model -> no detections
        assert RtDetrDetector(path, "").detect_batch([blank]) == [[]]


def test_default_session_is_cuda(capsys):
    s = create_session(need(POSE))
    assert s.get_providers()[0] == "CUDAExecutionProvider"
    assert capsys.readouterr().out.strip().endswith("-> CUDAExecutionProvider")


def test_tensorrt_fallback_when_libraries_missing(monkeypatch, capsys):
    monkeypatch.setattr(ort_mod, "_load_tensorrt", lambda ort: "libraries missing (test)")
    s = create_session(need(POSE), tensorrt=True)
    assert s.get_providers()[0] == "CUDAExecutionProvider"
    out = capsys.readouterr().out
    assert "Falling back to CUDA" in out and out.strip().endswith("-> CUDAExecutionProvider")


def test_osnet_dynamic_batch_matches_fixed():
    f = frames()[2]
    boxes = [BBox(60.0 * i, 40.0, 60.0 * i + 70, 300.0) for i in range(MAX_BATCH + 1)]  # pads to 2 x MAX_BATCH
    a = OsNetEmbedder(need(Path("models/osnet_x1_0.onnx"))).embed(f, boxes)
    b = OsNetEmbedder(need(Path("models/osnet_x1_0_dyn.onnx"))).embed(f, boxes)
    assert a.shape == b.shape == (len(boxes), 512)
    assert (a * b).sum(1).min() > 0.9999


def cached_fp32_engine(model: Path) -> bool:
    return model.exists() and any("_fp16_" not in p.name for p in engine_cache_dir(str(model), CACHE).glob("*.engine"))


def test_tensorrt_session_from_cache(capsys):
    model = next((m for m in DYN if cached_fp32_engine(m)), None)
    if model is None:
        pytest.skip("no FP32 TensorRT engine cached yet (scripts/benchmark.py builds it)")
    trt = RtDetrDetector("", str(model), conf_threshold=0.3, tensorrt=True, trt_cache_dir=CACHE)  # FP32: the default
    used = trt._rt.session.get_providers()[0]
    out = capsys.readouterr().out
    assert f"-> {used}" in out  # the log line says what really runs
    if used == "TensorrtExecutionProvider":
        assert "(fp32, 1 engine(s))" in out  # the whole graph is one TensorRT engine
    ref = RtDetrDetector("", str(model), conf_threshold=0.3)
    fs = frames()
    for a, b in zip(trt.detect_batch(fs), ref.detect_batch(fs), strict=True):
        assert_same(a, b, px=3.0, ds=0.05, floor=0.45)  # the gate's tolerances
