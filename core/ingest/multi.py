from __future__ import annotations

import time
from dataclasses import dataclass

from core.config import CameraConfig, RuntimeConfig
from core.ingest.replay import FileStream, ReplayClock, duration_s
from core.ingest.rtsp import RtspStream, StreamStats
from core.types import Frame


@dataclass(frozen=True)
class CameraStatus:
    camera_id: str
    enabled: bool
    stats: StreamStats


class MultiCameraIngest:
    def __init__(self, cameras: list[CameraConfig], runtime: RuntimeConfig, replay: dict | None = None):
        self._streams: dict[str, RtspStream] = {}
        self._started = False
        self._gather_s = 0.5 / max(1, runtime.target_fps)  # poll_batch waits this long for the other cameras
        self._emitted: dict[str, tuple[int, float]] = {}  # camera -> (frames emitted, when that count last changed)
        files = [c for c in cameras if c.enabled and c.is_file]
        # One clock for all file cameras; with `loop` they all restart after the longest one, unless
        # `replay: {sync: false}`: then each file loops on its own length (unrelated clips on a camera wall).
        replay = dict(replay or {})
        sync = bool(replay.pop("sync", True))
        self._clock = ReplayClock(**replay)
        length_s = {c.id: duration_s(c.rtsp_url) - c.start_offset_s for c in files}
        period_s = max(length_s.values(), default=0.0)
        if not sync:
            for cid, s in length_s.items():
                if s <= 0:
                    print(f"[{cid}] WARNING: no playable length (unreadable file or offset past its end): it stays dark")
        for c in cameras:
            if not c.enabled:
                continue
            if c.is_file:
                self._streams[c.id] = FileStream(
                    camera_id=c.id,
                    path=c.rtsp_url,
                    start_offset_s=c.start_offset_s,
                    target_fps=runtime.target_fps,
                    max_queue_frames=runtime.max_queue_frames,
                    clock=self._clock,
                    period_s=period_s if sync else length_s[c.id],
                )
            else:
                self._streams[c.id] = RtspStream(
                    camera_id=c.id,
                    rtsp_url=c.rtsp_url,
                    target_fps=runtime.target_fps,
                    max_queue_frames=runtime.max_queue_frames,
                )

    def start(self) -> None:
        if self._started:
            return
        self._clock.start()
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
        while True:  # look before checking the clock, so timeout_s=0 still returns a queued frame
            for s in self._streams.values():
                f = s.read(timeout_s=0.0)
                if f is not None:
                    return f
            if time.time() >= end:
                return None
            time.sleep(0.001)

    def poll_batch(self, timeout_s: float = 0.05) -> list[Frame]:
        """The newest queued frame of each camera (older ones are dropped).

        Waits up to timeout_s for a first frame, then up to half a frame interval for the other cameras
        that are still delivering (emitted a frame within the last second, file not finished).
        """
        # ponytail: a live camera slower than target_fps costs up to half an interval on the calls it misses
        now = time.perf_counter()
        end = now + max(0.0, float(timeout_s))
        live = set()
        for cid, s in self._streams.items():
            n = s.stats().frames_emitted
            if n != self._emitted.get(cid, (0, 0.0))[0]:
                self._emitted[cid] = (n, now)
            if cid in self._emitted and now - self._emitted[cid][1] <= 1.0 and not (
                isinstance(s, FileStream) and s.finished()
            ):
                live.add(cid)
        newest: dict[str, Frame] = {}
        gather_end = None
        while True:
            for cid, s in self._streams.items():
                while (f := s.read(timeout_s=0.0)) is not None:
                    newest[cid] = f
            now = time.perf_counter()
            if newest:
                gather_end = gather_end or now + self._gather_s
                if live <= newest.keys() or now >= gather_end:
                    return [newest[cid] for cid in self._streams if cid in newest]
            elif now >= end:
                return []
            time.sleep(0.001)

    def finished(self) -> bool:
        files = [s for s in self._streams.values() if isinstance(s, FileStream)]
        return bool(files) and all(s.finished() for s in files)

    def status(self) -> list[CameraStatus]:
        out: list[CameraStatus] = []
        for cam_id, s in self._streams.items():
            out.append(CameraStatus(camera_id=cam_id, enabled=True, stats=s.stats()))
        return out
