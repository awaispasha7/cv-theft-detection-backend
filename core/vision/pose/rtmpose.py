from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from core.types import Frame, Pose, Track
from core.vision.interfaces import PoseEstimator
from core.vision.ort import create_session, run_padded

W, H = 192, 256
SPLIT = 2.0  # simcc_split_ratio from the model's pipeline.json
MEAN = np.array([123.675, 116.28, 103.53], np.float32)  # RGB
STD = np.array([58.395, 57.12, 57.375], np.float32)
PADDING = 1.25  # box -> crop, the model's training value


def crop_matrix(box: tuple[float, float, float, float], padding: float = PADDING) -> np.ndarray:
    """2x3 affine frame -> 192x256 crop: box centre, padded, widened to the crop aspect."""
    x1, y1, x2, y2 = box
    w, h = (x2 - x1) * padding, (y2 - y1) * padding
    if w > h * W / H:
        h = w * H / W
    else:
        w = h * W / H
    k = W / w
    return np.array([[k, 0, W / 2 - (x1 + x2) / 2 * k], [0, k, H / 2 - (y1 + y2) / 2 * k]], np.float32)


def decode_simcc(sx: np.ndarray, sy: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(N,K,bins) x/y SimCC -> crop-pixel keypoints (N,K,2) and scores (N,K); score = min of both peaks."""
    xy = np.stack([sx.argmax(-1), sy.argmax(-1)], -1).astype(np.float32) / SPLIT
    return xy, np.minimum(sx.max(-1), sy.max(-1))


class RtmPoseEstimator(PoseEstimator):
    def __init__(self, onnx_path: str, max_people: int = 8, min_box_h: int = 48,
                 tensorrt: bool = False, trt_cache_dir: str = "models/trt_cache",
                 low_res_h: int = 720, low_res_padding: float = 1.75):
        self.max_people, self.min_box_h = max_people, min_box_h
        # Frames below low_res_h lines: the person box often cuts off a reaching arm; with more context around
        # it 49 % of wrists pass the 0.3 score gate instead of 35 % (320x240 CCTV, five clips). 0 = never.
        if low_res_padding <= 0:
            raise ValueError(f"pose.low_res_padding must be above 0, got {low_res_padding}")
        self.low_res_h, self.low_res_padding = low_res_h, low_res_padding
        self.session = create_session(onnx_path, tensorrt=tensorrt, trt_cache_dir=trt_cache_dir) if onnx_path and Path(onnx_path).is_file() else None
        if self.session is None and onnx_path: print(f"WARNING: pose model file {onnx_path} not found: pose is off")

    def estimate(self, frame: Frame, tracks: list[Track]) -> dict[int, Pose]:
        tracks = [t for t in tracks if t.bbox.height() >= self.min_box_h]
        tracks = sorted(tracks, key=lambda t: -t.bbox.area())[: self.max_people]
        if self.session is None or not tracks:
            return {}
        pad = self.low_res_padding if frame.image.shape[0] < self.low_res_h else PADDING
        mats = [crop_matrix((t.bbox.x1, t.bbox.y1, t.bbox.x2, t.bbox.y2), pad) for t in tracks]
        crops = np.stack([cv2.warpAffine(frame.image, m, (W, H), flags=cv2.INTER_LINEAR) for m in mats])[..., ::-1]  # BGR -> RGB
        x = ((crops.astype(np.float32) - MEAN) / STD).transpose(0, 3, 1, 2)
        sx, sy = run_padded(self.session, x)
        xy, scores = decode_simcc(sx, sy)
        poses = {}
        for t, m, p, s in zip(tracks, mats, xy, scores):
            inv = cv2.invertAffineTransform(m)
            pts = p @ inv[:, :2].T + inv[:, 2]
            poses[t.track_id] = Pose(t.track_id, pts.astype(np.float32), s.astype(np.float32))
        return poses
