from __future__ import annotations

import math
import queue
import time
from collections.abc import Iterator

import av
import numpy as np

from core.ingest.rtsp import RtspStream, StreamStats
from core.types import Frame


def step_index(pos_s: float, fps: float) -> int:
    """Sampling step a timeline position belongs to (the epsilon absorbs float noise at exact steps)."""
    return math.floor(pos_s * fps + 1e-6)


def iter_frames(path: str, start_offset_s: float = 0.0, fps: float = 10.0) -> Iterator[tuple[float, np.ndarray]]:
    with av.open(path) as container:
        stream = container.streams.video[0]
        stream.thread_type = "AUTO"
        t0 = stream.start_time or 0
        if start_offset_s > 0:
            container.seek(t0 + int(start_offset_s / stream.time_base), stream=stream)
        n = 0
        for frame in container.decode(stream):
            if frame.pts is None:
                continue
            pos_s = float((frame.pts - t0) * stream.time_base) - start_offset_s
            if step_index(pos_s, fps) < n:
                continue
            yield pos_s, frame.to_ndarray(format="bgr24")
            n = step_index(pos_s, fps) + 1


def duration_s(path: str) -> float:
    try:
        with av.open(path) as container:
            stream = container.streams.video[0]
            if stream.duration is not None:
                return float(stream.duration * stream.time_base)
            return (container.duration or 0) / av.time_base
    except Exception:
        return 0.0  # FileStream reports the open error when it starts


class ReplayClock:
    def __init__(self, speed: float = 1.0, loop: bool = True, start_ms: int | None = None):
        self.speed = float(speed)
        self.loop = bool(loop)
        self._start_ms = start_ms
        self._t0: float | None = None
        self.epoch_ms = 0

    def start(self) -> None:
        # ponytail: one-shot (and FileStream._done is never reset), so an ingest cannot be restarted
        # after stop(); reset both if that is ever needed.
        if self._t0 is not None:
            return
        self._t0 = time.monotonic()
        self.epoch_ms = int(time.time() * 1000) if self._start_ms is None else int(self._start_ms)

    def now_s(self) -> float:
        """Footage seconds since start()."""
        return (time.monotonic() - self._t0) * self.speed


class FileStream(RtspStream):
    """A recorded file played as a live camera on a shared ReplayClock."""

    def __init__(
        self,
        camera_id: str,
        path: str,
        start_offset_s: float,
        target_fps: int,
        max_queue_frames: int,
        clock: ReplayClock,
        period_s: float,
    ):
        super().__init__(camera_id, path, target_fps, max_queue_frames)
        self.start_offset_s = float(start_offset_s)
        self.clock = clock
        self.period_s = float(period_s)
        self._done = False

    def finished(self) -> bool:
        return self._done and self._q.empty()

    def _run(self) -> None:
        try:
            k = 0
            last_due_s = float("-inf")  # footage time of the last emitted frame
            while not self._stop.is_set():
                for pos_s, img in iter_frames(self.rtsp_url, self.start_offset_s, self.target_fps):
                    if self._stop.is_set():
                        return
                    if pos_s >= self.period_s:  # bad duration metadata: never overlap the next loop
                        break
                    self._stats = StreamStats(self._stats.frames_decoded + 1, self._stats.frames_emitted, self._stats.last_ts_ms)
                    due_s = k * self.period_s + pos_s
                    wait_s = due_s - self.clock.now_s()
                    if wait_s < -0.5 and due_s - last_due_s < 0.5:
                        continue  # fell behind the clock: skip to catch up, but keep ~2 frames per footage second
                    if wait_s > 0 and self._stop.wait(wait_s / self.clock.speed):
                        return
                    self._emit(self.clock.epoch_ms + round(due_s * 1000), img)
                    last_due_s = due_s
                if not self.clock.loop or self.period_s <= 0:
                    break
                k += 1
                # a shorter file idles here until every camera restarts together
                if self._stop.wait(max(0.0, k * self.period_s - self.clock.now_s()) / self.clock.speed):
                    return
        except Exception as e:
            print(f"[{self.camera_id}] replay error for {self.rtsp_url}: {e}")
        finally:
            self._done = True

    def _emit(self, ts_ms: int, img: np.ndarray) -> None:
        f = Frame(camera_id=self.camera_id, frame_id=self._frame_id, ts_ms=ts_ms, image=img)
        self._frame_id += 1
        if self._q.full():  # drop oldest, like RtspStream
            try:
                self._q.get_nowait()
            except queue.Empty:
                pass
        self._q.put_nowait(f)
        self._stats = StreamStats(self._stats.frames_decoded, self._stats.frames_emitted + 1, ts_ms)
