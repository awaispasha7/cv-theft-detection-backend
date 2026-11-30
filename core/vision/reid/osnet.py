from __future__ import annotations

import numpy as np

from core.types import BBox, Frame
from core.utils.image import resize_bgr
from core.vision.ort import create_session as _create_ort_session, run_padded


class OsNetEmbedder:
    """OSNet ONNX person embeddings: `embed(frame, boxes) -> (N, D)` float32, rows L2-normalised."""

    def __init__(self, onnx_path: str, input_size: tuple[int, int] = (128, 256),  # (w,h)
                 tensorrt: bool = False, trt_cache_dir: str = "models/trt_cache"):
        self.input_w, self.input_h = int(input_size[0]), int(input_size[1])
        self._session = _create_ort_session(onnx_path, tensorrt=tensorrt, trt_cache_dir=trt_cache_dir)
        # Luxonis OSNet preprocessing: RGB float32 in 0..255, (x - mean) / scale, scale ~= 255*std
        self._mean = np.array([123.675, 116.28, 103.53], dtype=np.float32)
        self._scale = np.array([58.395, 57.12, 57.375], dtype=np.float32)

    def embed(self, frame: Frame, boxes: list[BBox]) -> np.ndarray:
        if not boxes:
            return np.zeros((0, self._session.get_outputs()[0].shape[-1]), np.float32)
        img = frame.image
        h, w = img.shape[:2]
        batch = []
        for b in boxes:
            crop = img[max(0, int(b.y1)) : min(h, int(b.y2)), max(0, int(b.x1)) : min(w, int(b.x2))]
            rgb = resize_bgr(crop, (self.input_w, self.input_h))[:, :, ::-1].astype(np.float32)
            batch.append(((rgb - self._mean) / self._scale).transpose(2, 0, 1))
        # models/osnet_x1_0.onnx has a fixed batch of 1; a dynamic-batch one gets MAX_BATCH crops per call.
        feats = run_padded(self._session, np.stack(batch))[0].reshape(len(boxes), -1).astype(np.float32)
        return feats / (np.linalg.norm(feats, axis=1, keepdims=True) + 1e-12)
