from __future__ import annotations

import queue
import threading
import time
from dataclasses import dataclass

from core.types import Frame


@dataclass(frozen=True)
class StreamStats:
    frames_decoded: int
    frames_emitted: int
    last_ts_ms: int | None


class RtspStream:
    """
    MVP RTSP ingest using OpenCV VideoCapture.
    - Decodes as fast as possible (bounded by network/decoder).
    - Emits frames at a target FPS via sampling (dropping intermediate frames).
    - Uses a bounded queue for backpressure.
    """

    def __init__(self, camera_id: str, rtsp_url: str, target_fps: int, max_queue_frames: int):
        self.camera_id = camera_id
        self.rtsp_url = rtsp_url
        self.target_fps = max(1, int(target_fps))
        self.max_queue_frames = max(1, int(max_queue_frames))

        self._cap: cv2.VideoCapture | None = None
        self._q: queue.Queue[Frame] = queue.Queue(maxsize=self.max_queue_frames)
        self._t: threading.Thread | None = None
        self._stop = threading.Event()
        self._frame_id = 0
        self._stats = StreamStats(frames_decoded=0, frames_emitted=0, last_ts_ms=None)

    def start(self) -> None:
        if self._t is not None:
            return
        self._stop.clear()
        self._t = threading.Thread(target=self._run, name=f"rtsp-{self.camera_id}", daemon=True)
        self._t.start()

    def stop(self) -> None:
        self._stop.set()
        if self._t is not None:
            self._t.join(timeout=2.0)
        self._t = None
        if self._cap is not None:
            try:
                self._cap.release()
            except Exception:
                pass
        self._cap = None

    def read(self, timeout_s: float = 0.1) -> Frame | None:
        try:
            return self._q.get(timeout=timeout_s)
        except queue.Empty:
            return None

    def stats(self) -> StreamStats:
        return self._stats

    def _run(self) -> None:
        try:
            import cv2  # lazy import (OpenCV may not be available on all Windows setups)
        except Exception as e:
            # Without cv2 we can't decode RTSP in MVP.
            # Keep the thread alive but idle so the API can still boot for config/event testing.
            while not self._stop.is_set():
                time.sleep(1.0)
            return

        self._cap = cv2.VideoCapture(self.rtsp_url)
        if not self._cap.isOpened():
            # keep retrying until stopped
            while not self._stop.is_set():
                time.sleep(1.0)
                self._cap = cv2.VideoCapture(self.rtsp_url)
                if self._cap.isOpened():
                    break

        emit_interval = 1.0 / float(self.target_fps)
        last_emit = 0.0

        while not self._stop.is_set():
            ok, img = self._cap.read() if self._cap is not None else (False, None)
            if not ok or img is None:
                time.sleep(0.05)
                continue

            now = time.time()
            self._stats = StreamStats(
                frames_decoded=self._stats.frames_decoded + 1,
                frames_emitted=self._stats.frames_emitted,
                last_ts_ms=self._stats.last_ts_ms,
            )

            if (now - last_emit) < emit_interval:
                continue
            last_emit = now

            ts_ms = int(now * 1000)
            f = Frame(camera_id=self.camera_id, frame_id=self._frame_id, ts_ms=ts_ms, image=img)
            self._frame_id += 1

            # backpressure: drop oldest by draining one if full
            if self._q.full():
                try:
                    _ = self._q.get_nowait()
                except queue.Empty:
                    pass
            try:
                self._q.put_nowait(f)
                self._stats = StreamStats(
                    frames_decoded=self._stats.frames_decoded,
                    frames_emitted=self._stats.frames_emitted + 1,
                    last_ts_ms=ts_ms,
                )
            except queue.Full:
                # should be rare due to drop logic above
                pass


