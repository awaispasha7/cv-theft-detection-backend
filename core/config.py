from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import yaml


DetectorType = Literal["rtdetr", "yolo11"]
ReIdType = Literal["osnet_onnx"]


_URL_CRED = re.compile(r"([A-Za-z][A-Za-z0-9+.-]*://[^/\s:@]*):[^/\s]*@")


def _expand(url: str) -> str:
    """Only `${NAME}` (an unset name stays as written); `$` and `%` in a literal password are left alone."""
    return re.sub(r"\$\{(\w+)\}", lambda m: os.environ.get(m[1], m[0]), url)


def mask_urls(text: str) -> str:
    """Every `scheme://user:password@` becomes `scheme://user:***@` (for logs and the config API)."""
    return _URL_CRED.sub(lambda m: f"{m.group(1)}:***@", text)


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
    tensorrt: bool = False  # use the TensorRT provider when it loads; otherwise CUDA
    trt_cache_dir: str = "models/trt_cache"
    trt_fp16: bool = False  # faster, but only for a model that passed `scripts/benchmark.py --gate --fp16`


@dataclass(frozen=True)
class StorageConfig:
    postgres_dsn: str
    redis_url: str


@dataclass(frozen=True)
class Roi:
    id: str
    polygon: list[list[int]]  # [[x,y],...]


# Old names, still imported elsewhere.
CameraRoiShelf = Roi
CameraRoiExit = Roi


@dataclass(frozen=True)
class CameraConfig:
    id: str
    rtsp_url: str  # live camera URL, or a path to a recorded video file (replay)
    enabled: bool
    neighbor_cameras: list[str]
    shelves: list[Roi]
    exits: list[Roi]
    checkouts: list[Roi] = field(default_factory=list)
    start_offset_s: float = 0.0  # replay only: skip this far into the file so cameras line up
    staff: list[Roi] = field(default_factory=list)  # where only staff stand (behind a counter, a till)

    @property
    def is_file(self) -> bool:
        return "://" not in self.rtsp_url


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
    raw: dict[str, Any] = field(default_factory=dict)  # the whole YAML file

    def section(self, name: str) -> dict[str, Any]:
        """Optional top-level YAML section (tracker, pose, shelf_change, behavior, alerts, replay, ...).

        Each module owns its own settings and defaults: `ModuleConfig(**cfg.section("name"))`.
        """
        return dict(self.raw.get(name) or {})


_SECTIONS = {"site", "runtime", "storage", "models", "cameras", "tracker", "reid", "pose", "shelf_change",
             "behavior", "alerts", "evidence", "replay", "offline"}


def load_config(path: str | Path) -> AppConfig:
    path = Path(path)
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    for name in sorted(str(k) for k in raw if k not in _SECTIONS):  # e.g. a misspelt `behaviour:` is not used
        print(f"WARNING: unknown config section '{name}' (ignored)")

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
        cameras.append(
            CameraConfig(
                id=c["id"],
                # `source` reads better for files; ${VAR} keeps camera passwords out of the file
                rtsp_url=_expand(c.get("rtsp_url") or c["source"]),
                enabled=bool(c.get("enabled", True)),
                neighbor_cameras=list(c.get("neighbor_cameras", [])),
                shelves=[Roi(**r) for r in rois.get("shelves", [])],
                exits=[Roi(**r) for r in rois.get("exits", [])],
                checkouts=[Roi(**r) for r in rois.get("checkouts", [])],
                start_offset_s=float(c.get("start_offset_s", 0.0)),
                staff=[Roi(**r) for r in rois.get("staff") or []],
            )
        )

    return AppConfig(
        site=site,
        runtime=runtime,
        storage=storage,
        detector=detector,
        reid=reid,
        cameras=cameras,
        raw=raw,
    )
