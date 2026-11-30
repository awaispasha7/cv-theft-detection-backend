from pathlib import Path

import cv2
import numpy as np
import pytest

from core.types import BBox, Frame, Track
from core.vision.ort import engine_cache_dir
from core.vision.pose.rtmpose import H, W, RtmPoseEstimator, crop_matrix, decode_simcc

MODEL = Path("models/rtmpose_s_256x192.onnx")
VIDEO = Path(r"D:\CV-Theft-Detection\test-media\store-aisle-detection.mp4")


def track(i, box):
    return Track("c", i, 0, BBox(*box), 0.9, 0)


def test_decode_simcc_peak():
    sx, sy = np.zeros((1, 17, 384), np.float32), np.zeros((1, 17, 512), np.float32)
    sx[0, 3, 100], sy[0, 3, 50] = 0.9, 0.7
    xy, s = decode_simcc(sx, sy)
    assert tuple(xy[0, 3]) == (50.0, 25.0)
    assert s[0, 3] == pytest.approx(0.7)


@pytest.mark.parametrize("box", [(100, 80, 180, 300), (0, 0, 60, 150), (600, 250, 640, 360), (10, 10, 400, 60)])
def test_crop_round_trip(box):
    m = crop_matrix(box)
    inv = cv2.invertAffineTransform(m)
    pts = np.array([[box[0], box[1]], [box[2], box[3]], [0, 0], [5.5, 7.25]], np.float32)
    crop = pts @ m[:, :2].T + m[:, 2]
    x1, y1, x2, y2 = box
    centre = np.array([(x1 + x2) / 2, (y1 + y2) / 2]) @ m[:, :2].T + m[:, 2]
    assert np.allclose(centre, [W / 2, H / 2], atol=1e-3)
    w, h = (x2 - x1) * 1.25 * m[0, 0], (y2 - y1) * 1.25 * m[0, 0]  # padded box size in the crop
    assert w <= W + 1e-3 and h <= H + 1e-3 and (abs(w - W) < 1e-3 or abs(h - H) < 1e-3)
    assert np.abs(crop @ inv[:, :2].T + inv[:, 2] - pts).max() < 0.5


def test_estimate_empty():
    f = Frame("c", 0, 0, np.zeros((360, 640, 3), np.uint8))
    assert RtmPoseEstimator("").estimate(f, [track(1, (10, 10, 100, 200))]) == {}
    assert RtmPoseEstimator("missing.onnx").estimate(f, [track(1, (10, 10, 100, 200))]) == {}
    if MODEL.exists():
        assert RtmPoseEstimator(str(MODEL)).estimate(f, []) == {}


def test_real_model():
    if not MODEL.exists() or not VIDEO.exists():
        pytest.skip("pose model or sample video missing")
    cap = cv2.VideoCapture(str(VIDEO))
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(cap.get(cv2.CAP_PROP_FRAME_COUNT) * 0.9))
    frame = Frame("c", 0, 0, cap.read()[1])
    boxes = [(427, 62, 488, 260), (108, 98, 190, 335), (362, 28, 402, 165)]  # people seen at this frame
    pe = RtmPoseEstimator(str(MODEL))
    batch = pe.estimate(frame, [track(i, b) for i, b in enumerate(boxes)])
    assert len(batch) == 3
    x1, y1, x2, y2 = boxes[0]
    p = batch[0]
    padx, pady = (x2 - x1) * 0.125, (y2 - y1) * 0.125
    for k in (5, 6, 9, 10, 11, 12):
        assert x1 - padx <= p.keypoints[k, 0] <= x2 + padx and y1 - pady <= p.keypoints[k, 1] <= y2 + pady
    assert p.keypoints[[5, 6], 1].max() < p.keypoints[[11, 12], 1].min()
    assert np.mean([q.scores.mean() for q in batch.values()]) > 0.3
    for i, b in enumerate(boxes):
        single = pe.estimate(frame, [track(i, b)])[i]
        assert np.abs(single.keypoints - batch[i].keypoints).max() < 1


def _frame_and_boxes():
    cap = cv2.VideoCapture(str(VIDEO))
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(cap.get(cv2.CAP_PROP_FRAME_COUNT) * 0.9))
    boxes = [(427, 62, 488, 260), (108, 98, 190, 335), (362, 28, 402, 165), (180, 40, 260, 200), (560, 100, 640, 330)]
    return Frame("c", 0, 0, cap.read()[1]), boxes


def test_five_people_two_chunks():
    if not MODEL.exists() or not VIDEO.exists():
        pytest.skip("pose model or sample video missing")
    frame, boxes = _frame_and_boxes()
    pe = RtmPoseEstimator(str(MODEL))
    batch = pe.estimate(frame, [track(i, b) for i, b in enumerate(boxes)])
    assert len(batch) == 5
    for i, b in enumerate(boxes):
        assert np.abs(pe.estimate(frame, [track(i, b)])[i].keypoints - batch[i].keypoints).max() < 1


def test_tensorrt_matches_cuda():
    if not MODEL.exists() or not VIDEO.exists():
        pytest.skip("pose model or sample video missing")
    if not any(engine_cache_dir(str(MODEL), "models/trt_cache").glob("*.engine")):
        pytest.skip("no cached TensorRT engine (building one takes ~30 s)")
    trt = RtmPoseEstimator(str(MODEL), tensorrt=True)
    if trt.session.get_providers()[0] != "TensorrtExecutionProvider":
        pytest.skip("TensorRT not available")
    frame, boxes = _frame_and_boxes()
    tracks = [track(i, b) for i, b in enumerate(boxes[:3])]
    cuda = RtmPoseEstimator(str(MODEL)).estimate(frame, tracks)
    got = trt.estimate(frame, tracks)
    assert max(np.abs(got[i].keypoints - cuda[i].keypoints).max() for i in cuda) < 1
