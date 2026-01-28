from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import yaml


DetectorType = Literal["rtdetr", "yolo11"]
ReIdType = Literal["osnet_onnx"]


@dataclass(frozen=True)
class DetectorConfig:
    type: DetectorType
    engine_path: str
    onnx_path: str
    conf_threshold: float
    iou_threshold: float
    classes: dict[str, Any]


@dataclass(frozen=True)
class ReIdConfig:
    type: ReIdType
    onnx_path: str
    input_size: tuple[int, int]  # (w,h)
    similarity_threshold: float


@dataclass(frozen=True)
class RuntimeConfig:
    target_fps: int
    max_queue_frames: int


@dataclass(frozen=True)
class StorageConfig:
    postgres_dsn: str
    redis_url: str


@dataclass(frozen=True)
class CameraRoiShelf:
    id: str
    polygon: list[list[int]]  # [[x,y],...]


@dataclass(frozen=True)
class CameraRoiExit:
    id: str
    polygon: list[list[int]]


@dataclass(frozen=True)
class CameraConfig:
    id: str
    rtsp_url: str
    enabled: bool
    neighbor_cameras: list[str]
    shelves: list[CameraRoiShelf]
    exits: list[CameraRoiExit]


@dataclass(frozen=True)
class SiteConfig:
    id: str
    timezone: str


@dataclass(frozen=True)
class AppConfig:
    site: SiteConfig
    runtime: RuntimeConfig
    storage: StorageConfig
    detector: DetectorConfig
    reid: ReIdConfig
    cameras: list[CameraConfig]


def load_config(path: str | Path) -> AppConfig:
    path = Path(path)
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))

    site = SiteConfig(**raw["site"])
    runtime = RuntimeConfig(**raw["runtime"])
    storage = StorageConfig(**raw["storage"])

    detector = DetectorConfig(**raw["models"]["detector"])
    reid_raw = raw["models"]["reid"]
    reid = ReIdConfig(
        type=reid_raw["type"],
        onnx_path=reid_raw["onnx_path"],
        input_size=tuple(reid_raw["input_size"]),
        similarity_threshold=float(reid_raw["similarity_threshold"]),
    )

    cameras: list[CameraConfig] = []
    for c in raw["cameras"]:
        rois = c.get("rois", {})
        shelves = [CameraRoiShelf(**s) for s in rois.get("shelves", [])]
        exits = [CameraRoiExit(**e) for e in rois.get("exits", [])]
        cameras.append(
            CameraConfig(
                id=c["id"],
                rtsp_url=c["rtsp_url"],
                enabled=bool(c.get("enabled", True)),
                neighbor_cameras=list(c.get("neighbor_cameras", [])),
                shelves=shelves,
                exits=exits,
            )
        )

    return AppConfig(
        site=site,
        runtime=runtime,
        storage=storage,
        detector=detector,
        reid=reid,
        cameras=cameras,
    )


