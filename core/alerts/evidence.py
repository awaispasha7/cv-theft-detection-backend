from __future__ import annotations

import contextlib
import json
import logging
import os
import re
import threading
from collections import deque
from dataclasses import dataclass
from datetime import datetime, timezone
from fractions import Fraction
from pathlib import Path

import av
import cv2
import numpy as np

from core.types import Alert, BBox, Frame

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class EvidenceConfig:
    dir: str = "data/evidence"
    pre_s: float = 8.0
    post_s: float = 4.0
    jpeg_quality: int = 80
    max_width: int = 1280
    max_gb: float = 5.0


_MAX_QUEUED_FRAMES = 64  # about 2 s of 4 cameras at 8 fps; frames are already downscaled
_OWN_FILE = re.compile(r"\d{8}/\d+_a_\d+_[\w.-]+\.(?:jpg|mp4|mp4\.part|boxes\.json|boxes\.json\.part)")  # <day>/<ts>_<alert id>_<camera>.<ext>
People = list[tuple[str, int, BBox]]  # (person id, track id, box) of every tracked person in one frame


def subject_boxes(people: People, subject: str | None, track_ids: set[int]) -> list[BBox]:
    """The subject's boxes in one frame: same person id, else a track the subject had at the alert frame."""
    return [b for p, _, b in people if p == subject] or [b for _, t, b in people if t in track_ids]


class EvidenceRecorder:
    def __init__(self, cfg: EvidenceConfig = EvidenceConfig(), threaded: bool = True):
        self.cfg = cfg
        self._ring: dict[str, deque] = {}  # camera -> deque[(ts_ms, jpeg bytes, scale)]
        self._clips: list[dict] = []  # clips still collecting post frames
        self._cams: set[str] = set()  # cameras seen by push (readable from the caller thread)
        self._collecting: set[str] = set()
        self._encoder = "libx264"
        try:
            av.codec.Codec("libx264", "w")
        except Exception:
            self._encoder = "mpeg4"
        self._threaded, self._closed = threaded, False
        self._items: deque = deque()  # one ordered queue; only frames are bounded/droppable
        self._nframes = 0
        self._cv = threading.Condition()
        if threaded:
            self._t = threading.Thread(target=self._run, daemon=True)
            self._t.start()

    def push(self, frame: Frame, people: People = ()) -> None:
        """people: the frame's tracked persons; the subject's boxes go to <clip>.boxes.json next to each clip."""
        self._cams.add(frame.camera_id)
        img, scale = frame.image, 1.0
        if img.shape[1] > self.cfg.max_width:
            scale = self.cfg.max_width / img.shape[1]
            img = cv2.resize(img, (self.cfg.max_width, round(img.shape[0] * scale)), interpolation=cv2.INTER_AREA)
        self._submit(("push", frame.camera_id, frame.ts_ms, img, scale, list(people)))

    def record(self, alert: Alert, boxes: list[BBox] | None = None) -> dict[str, str]:
        if alert.alert_id in self._collecting:
            return alert.evidence
        if alert.camera_id not in self._cams:
            return {}
        day = datetime.fromtimestamp(alert.ts_ms / 1000, timezone.utc).strftime("%Y%m%d")
        cam = re.sub(r"[^A-Za-z0-9._-]", "_", alert.camera_id)
        stem = f"{day}/{alert.ts_ms}_{alert.alert_id}_{cam}"
        alert.evidence = {"snapshot": stem + ".jpg", "clip": stem + ".mp4"}
        self._collecting.add(alert.alert_id)
        self._submit(("record", alert, boxes))
        return alert.evidence

    def flush(self) -> None:
        if self._closed:
            return
        done = threading.Event()
        self._submit(("flush", done))
        if self._threaded:
            done.wait()

    def close(self) -> None:
        if self._closed:
            return
        self.flush()
        self._closed = True
        if self._threaded:
            self._submit(("stop",))
            self._t.join()

    def _submit(self, item: tuple) -> None:
        if not self._threaded:
            self._do(item)
            return
        with self._cv:
            if item[0] == "push":
                if self._nframes >= _MAX_QUEUED_FRAMES:
                    return  # drop the frame rather than block the caller
                self._nframes += 1
            self._items.append(item)
            self._cv.notify()

    def _run(self) -> None:
        while True:
            with self._cv:
                while not self._items:
                    self._cv.wait()
                item = self._items.popleft()
                if item[0] == "push":
                    self._nframes -= 1
            if item[0] == "stop":
                return
            self._do(item)

    def _do(self, item: tuple) -> None:
        try:
            if item[0] == "push":
                self._push(*item[1:])
            elif item[0] == "record":
                self._record(item[1], item[2])
            else:
                self._finish_all()
        except Exception:
            log.exception("evidence %s failed", item[0])
            if item[0] == "record":
                self._collecting.discard(item[1].alert_id)
        finally:
            if item[0] == "flush":
                item[1].set()

    def _push(self, cam: str, ts: int, img: np.ndarray, scale: float, people: People) -> None:
        ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, self.cfg.jpeg_quality])
        if not ok:
            return
        item = (ts, buf.tobytes(), scale, people)
        ring = self._ring.setdefault(cam, deque())
        ring.append(item)
        while len(ring) > 1 and ring[0][0] <= ts - max(self.cfg.pre_s, 0) * 1000:
            ring.popleft()
        for c in list(self._clips):
            if ts > c["end"]:  # any camera's clock closes a clip, so a silent camera cannot hold one open
                self._write_clip(c)
            elif c["cam"] == cam:
                c["frames"].append(item)

    def _record(self, alert: Alert, boxes: list[BBox] | None) -> None:
        ring = self._ring.get(alert.camera_id)
        if not ring:  # every frame of this camera was dropped: nothing to show
            log.warning("no frames buffered for %s, alert %s has no evidence", alert.camera_id, alert.alert_id)
            self._collecting.discard(alert.alert_id)
            return
        ts, jpg, scale, people = ring[-1]
        img = cv2.imdecode(np.frombuffer(jpg, np.uint8), cv2.IMREAD_COLOR)
        for b in boxes or []:
            cv2.rectangle(img, (round(b.x1 * scale), round(b.y1 * scale)),
                          (round(b.x2 * scale), round(b.y2 * scale)), (0, 0, 255), 2)
        _, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, self.cfg.jpeg_quality])
        p = Path(self.cfg.dir) / alert.evidence["snapshot"]
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(buf.tobytes())
        self._clips.append({"id": alert.alert_id, "cam": alert.camera_id,
                            "path": Path(self.cfg.dir) / alert.evidence["clip"],
                            "frames": list(ring), "end": ts + max(self.cfg.post_s, 0) * 1000,
                            "subject": alert.subject_id,
                            "tids": {tid for pid, tid, _ in people if pid == alert.subject_id}})

    def _finish_all(self) -> None:
        for c in list(self._clips):
            try:
                self._write_clip(c)
            except Exception:
                log.exception("clip %s failed", c["id"])

    def _write_clip(self, c: dict) -> None:
        self._clips.remove(c)
        self._collecting.discard(c["id"])
        frames = c["frames"]
        c["path"].parent.mkdir(parents=True, exist_ok=True)
        t0 = frames[0][0]
        tmp = c["path"].with_name(c["path"].name + ".part")
        try:
            with av.open(str(tmp), "w", format="mp4", options={"movflags": "+faststart"}) as out:
                first = cv2.imdecode(np.frombuffer(frames[0][1], np.uint8), cv2.IMREAD_COLOR)
                h, w = first.shape[0] // 2 * 2, first.shape[1] // 2 * 2
                st = out.add_stream(self._encoder, rate=30)
                st.width, st.height, st.pix_fmt = w, h, "yuv420p"
                st.codec_context.time_base = Fraction(1, 1000)
                if self._encoder == "libx264":
                    st.codec_context.options = {"preset": "veryfast", "crf": "28"}
                last = -1
                for ts, jpg, *_ in frames:
                    img = cv2.imdecode(np.frombuffer(jpg, np.uint8), cv2.IMREAD_COLOR)[:h, :w]
                    vf = av.VideoFrame.from_ndarray(img, format="bgr24")
                    vf.pts = last = max(ts - t0, last + 1)  # pts must strictly increase
                    vf.time_base = Fraction(1, 1000)
                    for pkt in st.encode(vf):
                        out.mux(pkt)
                for pkt in st.encode():
                    out.mux(pkt)
            os.replace(tmp, c["path"])
        except BaseException:
            tmp.unlink(missing_ok=True)
            raise
        # row i = decoded frame i of the clip: [ts_ms, [[x1, y1, x2, y2], ...]] in clip pixels, [] = subject not tracked
        side = c["path"].with_suffix(".boxes.json")
        part = side.with_name(side.name + ".part")
        try:  # the clip is kept without boxes rather than skip the cap and the other open clips
            rows = [[ts, [[round(float(v) * scale, 1) for v in (b.x1, b.y1, b.x2, b.y2)]
                          for b in subject_boxes(people, c["subject"], c["tids"])]] for ts, _, scale, people in frames]
            part.write_text(json.dumps(rows, separators=(",", ":")), encoding="utf-8")
            os.replace(part, side)
        except Exception:
            log.exception("boxes sidecar of clip %s not written", c["id"])
            with contextlib.suppress(OSError):
                part.unlink(missing_ok=True)
        self._enforce_cap()

    def _enforce_cap(self) -> None:
        files = []  # only the recorder's own files count and are deleted: evidence.dir may hold other footage
        for p in Path(self.cfg.dir).glob("*/*"):
            if not _OWN_FILE.fullmatch(f"{p.parent.name}/{p.name}"):
                continue
            try:
                if p.is_file():
                    st = p.stat()
                    files.append((st.st_mtime_ns, p.name, st.st_size, p))
            except OSError:
                pass
        files.sort(key=lambda f: f[:2])
        total = sum(f[2] for f in files)
        for _, _, size, p in files:
            if total <= self.cfg.max_gb * 1e9:
                break
            try:
                p.unlink()
            except OSError:
                continue  # e.g. still open by a download on Windows
            total -= size
