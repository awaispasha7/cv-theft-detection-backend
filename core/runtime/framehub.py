from __future__ import annotations

import threading
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class LatestFrame:
    ts_ms: int
    image: np.ndarray  # BGR uint8


class FrameHub:
    """Thread-safe store for the latest frame per camera (for WebRTC/MJPEG viewing)."""

    def __init__(self):
        self._lock = threading.Lock()
        self._latest: dict[str, LatestFrame] = {}

    def set(self, camera_id: str, ts_ms: int, image: np.ndarray) -> None:
        # store a shallow copy reference; callers should pass a fresh ndarray per decode
        with self._lock:
            self._latest[camera_id] = LatestFrame(ts_ms=ts_ms, image=image)

    def get(self, camera_id: str) -> LatestFrame | None:
        with self._lock:
            return self._latest.get(camera_id)

    def cameras(self) -> list[str]:
        with self._lock:
            return sorted(self._latest.keys())


