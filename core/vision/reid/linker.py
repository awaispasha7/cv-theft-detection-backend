from __future__ import annotations

from dataclasses import dataclass

from core.types import Frame, ReIdLink, Track
from core.vision.interfaces import ReIdModel
from core.vision.reid.osnet import OsNetOnnxReId


@dataclass(frozen=True)
class ReIdConfigRuntime:
    onnx_path: str
    input_size: tuple[int, int]
    similarity_threshold: float
    gallery_ttl_s: float = 60.0


def build_reid_model(cfg: ReIdConfigRuntime, person_class_ids: set[int]) -> ReIdModel:
    return OsNetOnnxReId(
        onnx_path=cfg.onnx_path,
        input_size=cfg.input_size,
        similarity_threshold=cfg.similarity_threshold,
        gallery_ttl_s=cfg.gallery_ttl_s,
        person_class_ids=person_class_ids,
    )


class CrossCameraReId(ReIdModel):
    """
    Wrapper for future expansion:
    - Today: delegates to a single gallery model.
    - Later: incorporate neighbor graph + temporal constraints per camera.
    """

    def __init__(self, base: ReIdModel):
        self._base = base

    def link(self, frame: Frame, tracks: list[Track]) -> list[ReIdLink]:
        return self._base.link(frame, tracks)


