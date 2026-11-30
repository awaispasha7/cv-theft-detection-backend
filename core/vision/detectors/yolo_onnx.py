from __future__ import annotations

import os
from dataclasses import dataclass

import numpy as np

from core.types import BBox, Detection, Frame
from core.vision.interfaces import Detector
from core.vision.ort import create_session as _create_ort_session


@dataclass(frozen=True)
class YoloRuntime:
    kind: str  # "onnxruntime" | "noop"
    session: object | None


class YoloOnnxDetector(Detector):
    """
    Minimal YOLO ONNX wrapper (MVP).

    Expected output (common Ultralytics export):
      output0: [1, (num_classes+4), num_boxes] or [1, num_boxes, (num_classes+4)]

    This implementation is intentionally conservative: if output shape isn't recognized,
    it returns [] rather than crashing the pipeline.
    """

    def __init__(
        self,
        onnx_path: str,
        conf_threshold: float = 0.5,
        label_map: dict[int, str] | None = None,
        iou_threshold: float = 0.5,
    ):
        self.conf_threshold = float(conf_threshold)
        self.iou_threshold = float(iou_threshold)
        self.label_map = label_map or {}

        if onnx_path and os.path.exists(onnx_path):
            self._rt = YoloRuntime(kind="onnxruntime", session=_create_ort_session(onnx_path))
        else:
            self._rt = YoloRuntime(kind="noop", session=None)

    def detect(self, frame: Frame) -> list[Detection]:
        if self._rt.kind == "noop":
            return []
        dets = _ort_infer_yolo(self._rt.session, frame, self.conf_threshold, self.label_map)
        if len(dets) < 2:
            return dets
        # YOLO's raw output has ~10 overlapping boxes per object; keep the best one per class.
        import cv2

        keep = cv2.dnn.NMSBoxesBatched(
            [[d.bbox.x1, d.bbox.y1, d.bbox.width(), d.bbox.height()] for d in dets],
            [d.score for d in dets],
            [d.class_id for d in dets],
            self.conf_threshold,
            self.iou_threshold,
        )
        return [dets[i] for i in keep]


def _letterbox(img: np.ndarray, new_w: int, new_h: int) -> tuple[np.ndarray, float, int, int]:
    """
    Resize with padding to fit (new_w,new_h). Returns (padded_img, scale, pad_left, pad_top).
    """
    orig_h, orig_w = img.shape[:2]
    scale = min(new_w / orig_w, new_h / orig_h)
    rw, rh = int(orig_w * scale), int(orig_h * scale)
    resized = None
    try:
        import cv2  # type: ignore

        resized = cv2.resize(img, (rw, rh), interpolation=cv2.INTER_LINEAR)
    except Exception:
        # fallback: naive nearest neighbor
        resized = img
    out = np.full((new_h, new_w, 3), 114, dtype=np.uint8)
    pad_left = (new_w - rw) // 2
    pad_top = (new_h - rh) // 2
    out[pad_top : pad_top + rh, pad_left : pad_left + rw] = resized
    return out, scale, pad_left, pad_top


def _ort_infer_yolo(session, frame: Frame, conf_threshold: float, label_map: dict[int, str]) -> list[Detection]:
    img = frame.image
    orig_h, orig_w = img.shape[:2]

    input_name = session.get_inputs()[0].name
    ishape = session.get_inputs()[0].shape
    in_h, in_w = int(ishape[2]), int(ishape[3])

    padded, scale, pad_left, pad_top = _letterbox(img, in_w, in_h)
    rgb = padded[:, :, ::-1].astype(np.float32) / 255.0
    inp = np.transpose(rgb, (2, 0, 1))[None, ...]

    out = session.run(None, {input_name: inp})
    if not out:
        return []

    pred = out[0]
    pred = np.array(pred)

    # Normalize to [num_boxes, 4+num_classes]
    if pred.ndim == 3 and pred.shape[0] == 1:
        pred = pred[0]
    if pred.ndim != 2:
        return []

    if pred.shape[0] < pred.shape[1] and pred.shape[0] <= 256:
        # likely [C, N] -> transpose
        pred = pred.T

    if pred.shape[1] < 6:
        return []

    # xywh + class scores
    xywh = pred[:, 0:4]
    cls_scores = pred[:, 4:]
    cls_ids = np.argmax(cls_scores, axis=1)
    scores = cls_scores[np.arange(cls_scores.shape[0]), cls_ids]

    dets: list[Detection] = []
    for (cx, cy, w, h), s, cid in zip(xywh, scores, cls_ids):
        s = float(s)
        if s < conf_threshold:
            continue
        # model space xywh -> xyxy
        x1 = float(cx - w / 2.0)
        y1 = float(cy - h / 2.0)
        x2 = float(cx + w / 2.0)
        y2 = float(cy + h / 2.0)

        # Undo letterbox
        x1 = (x1 - pad_left) / max(scale, 1e-9)
        x2 = (x2 - pad_left) / max(scale, 1e-9)
        y1 = (y1 - pad_top) / max(scale, 1e-9)
        y2 = (y2 - pad_top) / max(scale, 1e-9)

        # Clamp
        x1 = max(0.0, min(x1, float(orig_w - 1)))
        x2 = max(0.0, min(x2, float(orig_w - 1)))
        y1 = max(0.0, min(y1, float(orig_h - 1)))
        y2 = max(0.0, min(y2, float(orig_h - 1)))
        if x2 <= x1 or y2 <= y1:
            continue

        cls = int(cid)
        dets.append(
            Detection(
                class_id=cls,
                score=s,
                bbox=BBox(x1=x1, y1=y1, x2=x2, y2=y2),
                label=label_map.get(cls),
            )
        )
    return dets


