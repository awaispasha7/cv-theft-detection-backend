from __future__ import annotations

import time
import uuid
from dataclasses import dataclass

import numpy as np

from core.types import BBox, Frame, ReIdLink, Track
from core.utils.image import resize_bgr
from core.vision.interfaces import ReIdModel


@dataclass
class _Identity:
    global_person_id: str
    embedding: np.ndarray
    last_seen_ms: int


def _cosine(a: np.ndarray, b: np.ndarray) -> float:
    a = a.astype(np.float32)
    b = b.astype(np.float32)
    na = float(np.linalg.norm(a) + 1e-12)
    nb = float(np.linalg.norm(b) + 1e-12)
    return float(np.dot(a, b) / (na * nb))


def _clip_bbox(b: BBox, w: int, h: int) -> tuple[int, int, int, int] | None:
    x1 = max(0, int(b.x1))
    y1 = max(0, int(b.y1))
    x2 = min(w - 1, int(b.x2))
    y2 = min(h - 1, int(b.y2))
    if x2 <= x1 or y2 <= y1:
        return None
    return x1, y1, x2, y2


class OsNetOnnxReId(ReIdModel):
    """
    OSNet-style ONNX embedding model wrapper (FastReID-style exports work similarly).

    Behavior:
    - Computes embeddings for person tracks (class filter supplied by `person_class_ids`).
    - Associates to an in-memory identity gallery with cosine similarity.
    - Emits `ReIdLink`s with `global_person_id` for tracks that match or get created.

    Notes:
    - This is MVP-grade and single-process. For multi-process scaling, move gallery to Redis.
    """

    def __init__(
        self,
        onnx_path: str,
        input_size: tuple[int, int] = (128, 256),  # (w,h)
        similarity_threshold: float = 0.55,
        gallery_ttl_s: float = 60.0,
        person_class_ids: set[int] | None = None,
    ):
        self.input_w, self.input_h = int(input_size[0]), int(input_size[1])
        self.similarity_threshold = float(similarity_threshold)
        self.gallery_ttl_ms = int(float(gallery_ttl_s) * 1000)
        self.person_class_ids = person_class_ids

        self._session = _create_ort_session(onnx_path) if onnx_path else None
        self._gallery: list[_Identity] = []

        # Default preprocessing matches Luxonis OSNet config:
        # - input: float32, NCHW, RGB, values in 0..255
        # - normalize: (x - mean) / scale, where scale ~= 255*std
        # See: backend/models/config.json
        self._mean = np.array([123.675, 116.28, 103.53], dtype=np.float32)  # RGB
        self._scale = np.array([58.395, 57.12, 57.375], dtype=np.float32)   # RGB

    def link(self, frame: Frame, tracks: list[Track]) -> list[ReIdLink]:
        if self._session is None:
            return []

        now_ms = frame.ts_ms
        self._prune(now_ms)

        links: list[ReIdLink] = []
        for t in tracks:
            if self.person_class_ids is not None and t.class_id not in self.person_class_ids:
                continue

            emb = self._embed(frame, t.bbox)
            if emb is None:
                continue

            best = None
            best_sim = -1.0
            for ident in self._gallery:
                sim = _cosine(emb, ident.embedding)
                if sim > best_sim:
                    best_sim = sim
                    best = ident

            if best is None or best_sim < self.similarity_threshold:
                pid = f"p_{uuid.uuid4().hex[:12]}"
                ident = _Identity(global_person_id=pid, embedding=emb, last_seen_ms=now_ms)
                self._gallery.append(ident)
                links.append(ReIdLink(camera_id=t.camera_id, track_id=t.track_id, global_person_id=pid, similarity=1.0))
            else:
                best.embedding = 0.5 * best.embedding + 0.5 * emb
                best.last_seen_ms = now_ms
                links.append(
                    ReIdLink(
                        camera_id=t.camera_id,
                        track_id=t.track_id,
                        global_person_id=best.global_person_id,
                        similarity=float(best_sim),
                    )
                )
        return links

    def _prune(self, now_ms: int) -> None:
        ttl = self.gallery_ttl_ms
        self._gallery = [g for g in self._gallery if (now_ms - g.last_seen_ms) <= ttl]

    def _embed(self, frame: Frame, bbox: BBox) -> np.ndarray | None:
        img = frame.image
        h, w = img.shape[:2]
        clipped = _clip_bbox(bbox, w=w, h=h)
        if clipped is None:
            return None
        x1, y1, x2, y2 = clipped
        crop = img[y1:y2, x1:x2]
        if crop.size == 0:
            return None

        resized = resize_bgr(crop, (self.input_w, self.input_h))
        # Luxonis OSNet expects RGB float32 in 0..255 with mean/scale normalization
        rgb = resized[:, :, ::-1].astype(np.float32)  # BGR -> RGB, keep 0..255
        rgb = (rgb - self._mean) / self._scale
        inp = np.transpose(rgb, (2, 0, 1))[None, ...]  # 1x3xHxW

        in_name = self._session.get_inputs()[0].name
        outs = self._session.run(None, {in_name: inp})
        if not outs:
            return None
        emb = outs[0]
        emb = np.asarray(emb).reshape(-1).astype(np.float32)
        return emb


def _create_ort_session(onnx_path: str):
    import onnxruntime as ort

    providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
    return ort.InferenceSession(onnx_path, providers=providers)


