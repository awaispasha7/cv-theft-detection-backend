from __future__ import annotations

from dataclasses import dataclass, field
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


# Indices into Pose.keypoints (COCO-17 order).
KP_L_SHOULDER, KP_R_SHOULDER = 5, 6
KP_L_WRIST, KP_R_WRIST = 9, 10
KP_L_HIP, KP_R_HIP = 11, 12


@dataclass(frozen=True)
class Pose:
    track_id: int
    keypoints: np.ndarray  # (17, 2) float32, frame pixels, COCO-17 order
    scores: np.ndarray  # (17,) float32, about 0..1


@dataclass(frozen=True)
class ShelfChange:
    """A part of a shelf zone looks different from the last time it was seen clearly."""

    camera_id: str
    shelf_id: str
    change_id: int
    ts_ms: int  # when the change was confirmed (region visible again and stable)
    since_ts_ms: int  # last time the region was seen in its old state
    bbox: BBox  # changed region, frame pixels
    score: float  # 0..1 strength
    restores: int | None = None  # change_id of an earlier change that this one undoes


@dataclass(frozen=True)
class Observation:
    """Everything the behaviour rules get for one frame."""

    frame: Frame
    tracks: list[Track]
    poses: dict[int, Pose] = field(default_factory=dict)  # by person track_id
    shelf_changes: list[ShelfChange] = field(default_factory=list)


@dataclass
class Alert:
    """A deduplicated, operator-facing alert built from one or more events."""

    alert_id: str
    type: str
    severity: str  # "low" | "medium" | "high"
    ts_ms: int  # first event
    last_ts_ms: int  # latest event merged into this alert
    camera_id: str
    subject_id: str | None
    count: int = 1
    payload: dict[str, Any] = field(default_factory=dict)
    evidence: dict[str, str] = field(default_factory=dict)  # e.g. {"clip": path, "snapshot": path}


