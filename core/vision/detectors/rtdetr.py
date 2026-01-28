from __future__ import annotations

import os
from dataclasses import dataclass

import numpy as np

from core.types import BBox, Detection, Frame
from core.vision.interfaces import Detector


@dataclass(frozen=True)
class RtDetrRuntime:
    kind: str  # "tensorrt" | "onnxruntime" | "noop"
    session: object | None


class RtDetrDetector(Detector):
    """
    RT-DETR wrapper:
    - If `engine_path` exists: load TensorRT engine (stub in MVP; implement later).
    - Else if `onnx_path` exists: run ONNX Runtime.
    - Else: NOOP detector (returns empty detections) so the rest of the system boots.
    """

    def __init__(
        self,
        engine_path: str,
        onnx_path: str,
        conf_threshold: float = 0.35,
        iou_threshold: float = 0.5,
        label_map: dict[int, str] | None = None,
    ):
        self.conf_threshold = float(conf_threshold)
        self.iou_threshold = float(iou_threshold)
        self.label_map = label_map or {}

        if engine_path and os.path.exists(engine_path):
            self._rt = RtDetrRuntime(kind="tensorrt", session=None)
        elif onnx_path and os.path.exists(onnx_path):
            self._rt = RtDetrRuntime(kind="onnxruntime", session=_create_ort_session(onnx_path))
        else:
            self._rt = RtDetrRuntime(kind="noop", session=None)

    def detect(self, frame: Frame) -> list[Detection]:
        if self._rt.kind == "noop":
            return []
        if self._rt.kind == "tensorrt":
            # TensorRT integration is intentionally deferred; we keep the interface stable.
            return []
        # onnxruntime
        return _ort_infer_rtdetr(self._rt.session, frame, self.conf_threshold, self.label_map)


def _create_ort_session(onnx_path: str):
    import onnxruntime as ort

    providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
    return ort.InferenceSession(onnx_path, providers=providers)


def _softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    x = x.astype(np.float32)
    x = x - np.max(x, axis=axis, keepdims=True)
    e = np.exp(x)
    return e / (np.sum(e, axis=axis, keepdims=True) + 1e-12)


def _ort_infer_rtdetr(session, frame: Frame, conf_threshold: float, label_map: dict[int, str]) -> list[Detection]:
    """
    RT-DETR-ish ONNX Runtime inference.

    Supports two common export styles:
    - **Post-processed export**: (boxes, scores, labels)
    - **Transformer-style export**: (logits, pred_boxes) where:
        logits: [1, Q, C] (often includes a background/no-object class as last)
        pred_boxes: [1, Q, 4] in normalized cxcywh
    """
    img = frame.image
    orig_h, orig_w = img.shape[:2]

    input_name = session.get_inputs()[0].name
    input_shape = session.get_inputs()[0].shape
    model_h, model_w = int(input_shape[2]), int(input_shape[3])

    # RT-DETR typically uses resize (not letterbox). We'll resize to model input.
    try:
        import cv2  # type: ignore
        img_processed = cv2.resize(img, (model_w, model_h), interpolation=cv2.INTER_LINEAR)
    except Exception:
        img_processed = img

    # Preprocessing (BGR->RGB, normalize + imagenet mean/std)
    rgb = img_processed[:, :, ::-1].astype(np.float32) / 255.0
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
    rgb = (rgb - mean) / std
    inp = np.transpose(rgb, (2, 0, 1))[None, ...]  # 1x3xHxW

    inputs = {input_name: inp}
    outs = session.run(None, inputs)

    if not outs:
        return []

    # Case A: post-processed export (boxes, scores, labels)
    if len(outs) >= 3:
        boxes, scores, labels = outs[0], outs[1], outs[2]
        if boxes is not None and scores is not None and labels is not None and np.ndim(boxes) >= 2:
            dets: list[Detection] = []
            for b, s, c in zip(boxes, scores, labels):
                s = float(s)
                if s < conf_threshold:
                    continue
                x1, y1, x2, y2 = map(float, b)
                # normalized -> model pixels
                if max(x2, y2) <= 1.5:
                    x1, x2 = x1 * model_w, x2 * model_w
                    y1, y2 = y1 * model_h, y2 * model_h
                # model pixels -> original pixels
                x1 *= orig_w / float(model_w)
                x2 *= orig_w / float(model_w)
                y1 *= orig_h / float(model_h)
                y2 *= orig_h / float(model_h)
                cls = int(c)
                dets.append(
                    Detection(
                        class_id=cls,
                        score=s,
                        bbox=BBox(x1=x1, y1=y1, x2=x2, y2=y2),
                        label=label_map.get(cls),
                    )
                )
            return dets

    # Case B: transformer-style export (logits, pred_boxes)
    if len(outs) >= 2:
        logits = np.array(outs[0])
        boxes = np.array(outs[1])

        # squeeze batch dim
        if logits.ndim == 3:
            logits = logits[0]
        if boxes.ndim == 3:
            boxes = boxes[0]

        if logits.ndim != 2 or boxes.ndim != 2 or boxes.shape[1] != 4:
            return []

        probs = _softmax(logits, axis=1)
        # Heuristic: last class is "no-object" for DETR-like heads; ignore it if present.
        if probs.shape[1] > 1:
            probs_wo_bg = probs[:, :-1]
        else:
            probs_wo_bg = probs

        cls_ids = np.argmax(probs_wo_bg, axis=1)
        scores = probs_wo_bg[np.arange(probs_wo_bg.shape[0]), cls_ids]

        dets: list[Detection] = []
        for (cx, cy, bw, bh), s, cid in zip(boxes, scores, cls_ids):
            s = float(s)
            if s < conf_threshold:
                continue
            # normalized cxcywh -> xyxy in model pixels
            cx = float(cx) * model_w
            cy = float(cy) * model_h
            bw = float(bw) * model_w
            bh = float(bh) * model_h
            x1 = cx - bw / 2.0
            y1 = cy - bh / 2.0
            x2 = cx + bw / 2.0
            y2 = cy + bh / 2.0

            # model pixels -> original pixels
            x1 *= orig_w / float(model_w)
            x2 *= orig_w / float(model_w)
            y1 *= orig_h / float(model_h)
            y2 *= orig_h / float(model_h)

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

    return []


