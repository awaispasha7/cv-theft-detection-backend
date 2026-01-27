from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

import numpy as np


PixelFormat = Literal["bgr"]


@dataclass(frozen=True)
class Frame:
    camera_id: str
    frame_id: int
    ts_ms: int
    image: np.ndarray  # HxWx3 BGR uint8
    pixel_format: PixelFormat = "bgr"


@dataclass(frozen=True)
class BBox:
    x1: float
    y1: float
    x2: float
    y2: float

    def width(self) -> float:
        return max(0.0, self.x2 - self.x1)

    def height(self) -> float:
        return max(0.0, self.y2 - self.y1)

    def area(self) -> float:
        return self.width() * self.height()


@dataclass(frozen=True)
class Detection:
    class_id: int
    score: float
    bbox: BBox
    label: str | None = None
    mask: Any | None = None  # optional segmentation mask


@dataclass(frozen=True)
class Track:
    camera_id: str
    track_id: int
    class_id: int
    bbox: BBox
    score: float
    ts_ms: int
    # global identity links (optional)
    global_person_id: str | None = None
    global_object_id: str | None = None


@dataclass(frozen=True)
class ReIdLink:
    camera_id: str
    track_id: int
    global_person_id: str
    similarity: float


@dataclass(frozen=True)
class Event:
    type: str
    ts_ms: int
    camera_id: str
    subject_id: str | None
    payload: dict[str, Any]


