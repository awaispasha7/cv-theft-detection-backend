from __future__ import annotations

import time
from dataclasses import dataclass

from core.config import CameraConfig, RuntimeConfig
from core.ingest.rtsp import RtspStream, StreamStats
from core.types import Frame


@dataclass(frozen=True)
class CameraStatus:
    camera_id: str
    enabled: bool
    stats: StreamStats


class MultiCameraIngest:
    def __init__(self, cameras: list[CameraConfig], runtime: RuntimeConfig):
        self._streams: dict[str, RtspStream] = {}
        self._started = False
        for c in cameras:
            if not c.enabled:
                continue
            self._streams[c.id] = RtspStream(
                camera_id=c.id,
                rtsp_url=c.rtsp_url,
                target_fps=runtime.target_fps,
                max_queue_frames=runtime.max_queue_frames,
            )

    def start(self) -> None:
        if self._started:
            return
        for s in self._streams.values():
            s.start()
        self._started = True

    def stop(self) -> None:
        for s in self._streams.values():
            s.stop()
        self._started = False

    def is_running(self) -> bool:
        # Best-effort: treat ingest as running once start() was called.
        # (Avoids relying on private RtspStream internals.)
        return self._started

    def poll(self, timeout_s: float = 0.01) -> Frame | None:
        # round-robin-ish: iterate streams and return the first available frame
        # (simple and good enough for MVP; later we can use a central mux queue)
        end = time.time() + max(0.0, float(timeout_s))
        while time.time() <= end:
            for s in self._streams.values():
                f = s.read(timeout_s=0.0)
                if f is not None:
                    return f
            time.sleep(0.001)
        return None

    def status(self) -> list[CameraStatus]:
        out: list[CameraStatus] = []
        for cam_id, s in self._streams.items():
            out.append(CameraStatus(camera_id=cam_id, enabled=True, stats=s.stats()))
        return out


