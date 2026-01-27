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
        return _ort_infer(self._rt.session, frame, self.conf_threshold, self.label_map)


def _create_ort_session(onnx_path: str):
    import onnxruntime as ort

    providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
    return ort.InferenceSession(onnx_path, providers=providers)


def _ort_infer(session, frame: Frame, conf_threshold: float, label_map: dict[int, str]) -> list[Detection]:
    """
    NOTE: RT-DETR ONNX output signatures vary by export.
    This function is a conservative placeholder: it expects common outputs and otherwise returns [].
    """
    img = frame.image
    h, w = img.shape[:2]

    # basic preprocessing (BGR->RGB, normalize to 0..1)
    rgb = img[:, :, ::-1].astype(np.float32) / 255.0
    inp = np.transpose(rgb, (2, 0, 1))[None, ...]  # 1x3xHxW

    inputs = {session.get_inputs()[0].name: inp}
    outs = session.run(None, inputs)

    # Try to parse common patterns:
    # - boxes: [N,4] in xyxy normalized
    # - scores: [N]
    # - labels: [N]
    if len(outs) < 3:
        return []

    boxes = outs[0]
    scores = outs[1]
    labels = outs[2]
    if boxes is None or scores is None or labels is None:
        return []

    dets: list[Detection] = []
    for b, s, c in zip(boxes, scores, labels):
        s = float(s)
        if s < conf_threshold:
            continue
        x1, y1, x2, y2 = map(float, b)
        # heuristically treat as normalized if <= 1.5
        if max(x2, y2) <= 1.5:
            x1, x2 = x1 * w, x2 * w
            y1, y2 = y1 * h, y2 * h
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


