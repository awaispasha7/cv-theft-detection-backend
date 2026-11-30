from __future__ import annotations

import os
from dataclasses import dataclass

import numpy as np

from core.types import BBox, Detection, Frame
from core.vision.interfaces import Detector
from core.vision.ort import MAX_BATCH, create_session as _create_ort_session


@dataclass(frozen=True)
class RtDetrRuntime:
    kind: str  # "onnxruntime" | "noop"
    session: object | None


class RtDetrDetector(Detector):
    """
    RT-DETR wrapper:
    - If `onnx_path` exists: run ONNX Runtime (CUDA, or its TensorRT provider with `tensorrt=True`).
    - Else: NOOP detector (returns empty detections) so the rest of the system boots.
    A serialized TensorRT engine in `engine_path` is refused: ONNX Runtime builds and caches engines itself.
    """

    def __init__(
        self,
        engine_path: str,
        onnx_path: str,
        conf_threshold: float = 0.35,
        iou_threshold: float = 0.5,
        label_map: dict[int, str] | None = None,
        tensorrt: bool = False,
        trt_cache_dir: str = "models/trt_cache",
        trt_fp16: bool = False,
    ):
        self.conf_threshold = float(conf_threshold)
        self.iou_threshold = float(iou_threshold)
        self.label_map = label_map or {}

        if engine_path and os.path.exists(engine_path):
            raise ValueError(f"engine_path ({engine_path}) is not supported; set runtime.tensorrt: true and onnx_path instead")
        if onnx_path and os.path.exists(onnx_path):
            session = _create_ort_session(onnx_path, tensorrt=tensorrt, trt_cache_dir=trt_cache_dir, trt_fp16=trt_fp16)
            self._rt = RtDetrRuntime(kind="onnxruntime", session=session)
        else:
            self._rt = RtDetrRuntime(kind="noop", session=None)
            print(f"WARNING: no detector model file ({onnx_path or 'models.detector.onnx_path is empty'}): nothing will be detected")
        # Exported with --dynamic-batch: all cameras' frames go through one session.run.
        self.batched = self._rt.session is not None and not isinstance(self._rt.session.get_inputs()[0].shape[0], int)
        self._exact = self.batched and self._rt.session.get_providers()[0] == "TensorrtExecutionProvider"
        self._pad_to = 0  # largest batch seen so far (CUDA only)

    def detect(self, frame: Frame) -> list[Detection]:
        if self._rt.kind == "noop":
            return []
        return _ort_infer_rtdetr(self._rt.session, frame, self.conf_threshold, self.label_map)

    def detect_batch(self, frames: list[Frame]) -> list[list[Detection]]:
        if not self.batched:
            return super().detect_batch(frames)
        s, out = self._rt.session, []
        _, _, model_h, model_w = s.get_inputs()[0].shape
        for i in range(0, len(frames), MAX_BATCH):  # the TensorRT shape profile ends at MAX_BATCH
            chunk = frames[i : i + MAX_BATCH]
            x = np.stack([_preprocess(f.image, model_w, model_h) for f in chunk])
            if not self._exact:
                # CUDA re-plans every convolution (~80 ms) when the batch size changes (a camera drops out, or
                # 5+ cameras alternate 4 / rest): pad with blank frames to the largest batch seen so far.
                self._pad_to = max(self._pad_to, len(chunk))
                if len(chunk) < self._pad_to:  # (a no-op concatenate would still copy ~5 MB per frame)
                    x = np.concatenate([x, np.zeros((self._pad_to - len(chunk), *x.shape[1:]), np.float32)])
            outs = s.run(None, {s.get_inputs()[0].name: x})
            for k, f in enumerate(chunk):  # outputs of the blank frames are dropped
                h, w = f.image.shape[:2]
                out.append(_decode([o[k : k + 1] for o in outs], w, h, model_w, model_h, self.conf_threshold, self.label_map))
        return out


def _preprocess(img: np.ndarray, model_w: int, model_h: int) -> np.ndarray:
    """BGR frame -> 3xHxW float32 model input."""
    # RT-DETR typically uses resize (not letterbox). We'll resize to model input.
    try:
        import cv2  # type: ignore
        img_processed = cv2.resize(img, (model_w, model_h), interpolation=cv2.INTER_LINEAR)
    except Exception:
        img_processed = img

    # Preprocessing: BGR->RGB, scale to 0..1. No mean/std: RT-DETR is trained without it
    # (do_normalize=false in the PekingU/rtdetr_* preprocessor config).
    # One pass from the uint8 CHW view: half the time of a float HWC copy then transpose (~2.5 ms/frame).
    return np.multiply(img_processed.transpose(2, 0, 1)[::-1], np.float32(1 / 255), order="C")


def _ort_infer_rtdetr(session, frame: Frame, conf_threshold: float, label_map: dict[int, str]) -> list[Detection]:
    input_shape = session.get_inputs()[0].shape
    model_h, model_w = int(input_shape[2]), int(input_shape[3])
    orig_h, orig_w = frame.image.shape[:2]
    inp = _preprocess(frame.image, model_w, model_h)[None, ...]  # 1x3xHxW
    outs = session.run(None, {session.get_inputs()[0].name: inp})
    return _decode(outs, orig_w, orig_h, model_w, model_h, conf_threshold, label_map)


def _decode(outs, orig_w: int, orig_h: int, model_w: int, model_h: int, conf_threshold: float,
            label_map: dict[int, str]) -> list[Detection]:
    """
    RT-DETR-ish outputs of one frame -> detections in frame pixels.

    Supports two common export styles:
    - **Post-processed export**: (boxes, scores, labels)
    - **Transformer-style export**: (logits, pred_boxes) where:
        logits: [1, Q, C] (often includes a background/no-object class as last)
        pred_boxes: [1, Q, 4] in normalized cxcywh
    """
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

        # RT-DETR uses focal loss: independent per-class sigmoid scores and no background
        # class (softmax + dropping the last column made the last real class undetectable).
        probs = 1.0 / (1.0 + np.exp(-logits.astype(np.float32)))
        cls_ids = np.argmax(probs, axis=1)
        scores = probs[np.arange(probs.shape[0]), cls_ids]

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


