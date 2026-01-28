from __future__ import annotations

import json
import os
import threading
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse

from apps.theft_detection.rules import TheftRules, TheftRulesConfig
from core.config import load_config
from core.events.engine import EventEngine
from core.ingest.multi import MultiCameraIngest
from core.storage.db import create_db
from core.storage.redis_state import create_redis
from core.types import Event, Frame, Track
from core.runtime.perf import AdaptiveSkipper, PerfBudget, Stopwatch
from core.runtime.framehub import FrameHub
from core.vision.detectors.rtdetr import RtDetrDetector
from core.vision.detectors.yolo_onnx import YoloOnnxDetector
from core.vision.pipeline import VisionPipeline
from core.vision.reid.linker import CrossCameraReId, ReIdConfigRuntime, build_reid_model
from core.vision.trackers.bytetrack import ByteTrackTracker

from services.api.mjpeg import mjpeg_stream
from services.api.annotate import draw_tracks_bgr


CONFIG_PATH = os.environ.get("CONFIG_PATH", str(Path("configs/site.yaml")))

def _cors_origins() -> list[str]:
    """
    Comma-separated list, e.g.:
      CORS_ALLOW_ORIGINS=http://localhost:3000,http://127.0.0.1:3000,https://your-vercel-app.vercel.app
    """
    raw = os.environ.get(
        "CORS_ALLOW_ORIGINS",
        "http://localhost:3000,http://127.0.0.1:3000,https://cv-theft-detection.vercel.app"
    )
    return [x.strip() for x in raw.split(",") if x.strip()]


class AppState:
    def __init__(self):
        self.cfg = load_config(CONFIG_PATH)
        self.db = None
        self.redis = None

        # Vision/event pipeline is optional and can be enabled later (after models are configured).
        # This keeps MJPEG + camera status working even if model files/engines aren't present yet.
        self.vision: VisionPipeline | None = None
        self.events: EventEngine | None = None

        self.ingest = MultiCameraIngest(self.cfg.cameras, self.cfg.runtime)
        self._skipper = AdaptiveSkipper(
            PerfBudget(target_fps=self.cfg.runtime.target_fps, budget_ms=1000.0 / float(self.cfg.runtime.target_fps))
        )
        self.framehub = FrameHub()
        self.ann_framehub = FrameHub()

        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

        self._event_buf: list[Event] = []
        self._event_buf_lock = threading.Lock()
        self._event_seq = 0
        self._event_buf_seq: list[tuple[int, Event]] = []  # (seq, event)

        # Latest tracks per camera for annotated preview
        self._tracks_lock = threading.Lock()
        self._latest_tracks: dict[str, list[Track]] = {}
        self._label_map: dict[int, str] = {}

    def enable_processing(self) -> None:
        """
        Build the CV pipeline (detector/tracker/reid + event rules).
        Call this once models/engines are configured.
        """
        if self.vision is not None and self.events is not None:
            return

        person_class = int(self.cfg.detector.classes.get("person", 0))
        product_ids_raw = self.cfg.detector.classes.get("product", [])
        product_class_ids = set(product_ids_raw if isinstance(product_ids_raw, list) else [int(product_ids_raw)])

        label_map: dict[int, str] = {person_class: "person"}
        for pid in product_class_ids:
            label_map[int(pid)] = "product"
        self._label_map = dict(label_map)

        if self.cfg.detector.type == "yolo11":
            detector = YoloOnnxDetector(
                onnx_path=self.cfg.detector.onnx_path,
                conf_threshold=self.cfg.detector.conf_threshold,
                label_map=label_map,
            )
        else:
            detector = RtDetrDetector(
                engine_path=self.cfg.detector.engine_path,
                onnx_path=self.cfg.detector.onnx_path,
                conf_threshold=self.cfg.detector.conf_threshold,
                iou_threshold=self.cfg.detector.iou_threshold,
                label_map=label_map,
            )
        tracker = ByteTrackTracker(iou_threshold=0.3, max_missed=15)

        reid_cfg = ReIdConfigRuntime(
            onnx_path=self.cfg.reid.onnx_path,
            input_size=self.cfg.reid.input_size,
            similarity_threshold=self.cfg.reid.similarity_threshold,
            gallery_ttl_s=60.0,
        )
        reid = CrossCameraReId(build_reid_model(reid_cfg, person_class_ids={person_class}))

        self.vision = VisionPipeline(detector=detector, tracker=tracker, reid=reid)

        theft = TheftRules(
            cameras=self.cfg.cameras,
            cfg=TheftRulesConfig(person_class_ids={person_class}, product_class_ids=product_class_ids),
        )
        self.events = EventEngine(plugins=[theft])

    def start(self) -> None:
        # Idempotent: allow multiple calls from endpoints without double-starting threads.
        if self._thread is not None and self._thread.is_alive():
            return

        # Storage is best-effort so the API can boot without Docker.
        try:
            self.db = create_db(self.cfg.storage.postgres_dsn)
        except Exception:
            self.db = None
        try:
            self.redis = create_redis(self.cfg.storage.redis_url)
        except Exception:
            self.redis = None

        # Enable CV processing (load models and event rules)
        try:
            self.enable_processing()
            print("[OK] CV pipeline enabled (detection, tracking, events)")
        except Exception as e:
            print(f"WARNING: CV pipeline not enabled: {e}")
            print("  Cameras will stream but no detection/tracking will occur")

        self.ingest.start()
        self._stop.clear()
        self._thread = threading.Thread(target=self._loop, name="pipeline", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        self.ingest.stop()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
        self._thread = None

    def _loop(self) -> None:
        while not self._stop.is_set():
            frame = self.ingest.poll(timeout_s=0.05)
            if frame is None:
                time.sleep(0.005)
                continue
            # Always publish latest frame for viewing (WebRTC/MJPEG), even if we skip processing.
            self.framehub.set(frame.camera_id, frame.ts_ms, frame.image)
            if self.vision is None or self.events is None:
                continue
            if not self._skipper.should_process():
                continue
            sw = Stopwatch()
            self._process_frame(frame)
            self._skipper.observe_ms(sw.elapsed_ms())

    def _process_frame(self, frame: Frame) -> None:
        if self.vision is None or self.events is None:
            return
        vr = self.vision.process(frame)

        # Store latest tracks for annotated streaming
        with self._tracks_lock:
            self._latest_tracks[frame.camera_id] = vr.tracks

        # Pre-render annotated frame at processing cadence (much cheaper than drawing per MJPEG tick)
        try:
            annotated = draw_tracks_bgr(frame.image, vr.tracks, label_map=self._label_map)
            self.ann_framehub.set(frame.camera_id, frame.ts_ms, annotated)
            print(f"[DEBUG] Annotated {frame.camera_id}: {len(vr.tracks)} tracks")
        except Exception as e:
            print(f"[ERROR] Annotation failed for {frame.camera_id}: {e}")

        events = self.events.process(frame, vr.tracks)
        if not events:
            return

        with self._event_buf_lock:
            for e in events:
                self._event_seq += 1
                self._event_buf_seq.append((self._event_seq, e))
            self._event_buf_seq = self._event_buf_seq[-1000:]

        # Persist to Postgres (best-effort)
        if self.db is not None:
            try:
                with self.db.engine.begin() as conn:
                    conn.execute(
                        self.db.events.insert(),
                        [
                            {
                                "ts_ms": e.ts_ms,
                                "camera_id": e.camera_id,
                                "type": e.type,
                                "subject_id": e.subject_id,
                                "payload": e.payload,
                            }
                            for e in events
                        ],
                    )
            except Exception:
                pass

        # Persist to Redis (best-effort) as a rolling list
        if self.redis is not None:
            try:
                for e in events:
                    self.redis.client.lpush("events", json.dumps(asdict(e)))
                self.redis.client.ltrim("events", 0, 999)
            except Exception:
                pass

    def recent_events(self, limit: int = 200) -> list[tuple[int, Event]]:
        with self._event_buf_lock:
            return list(self._event_buf_seq[-limit:])

    def events_after(self, last_seq: int, limit: int = 200) -> list[tuple[int, Event]]:
        with self._event_buf_lock:
            out: list[tuple[int, Event]] = []
            for seq, e in self._event_buf_seq:
                if seq > last_seq:
                    out.append((seq, e))
            return out[-limit:]

    def latest_tracks(self, camera_id: str) -> list[Track]:
        with self._tracks_lock:
            return list(self._latest_tracks.get(camera_id, []))

    def latest_track_counts(self) -> dict[str, int]:
        with self._tracks_lock:
            return {cid: len(tracks) for cid, tracks in self._latest_tracks.items()}


app = FastAPI(title="CV Platform API")
app.add_middleware(
    CORSMiddleware,
    allow_origins=_cors_origins(),
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Lazy initialization - create state only when needed
_state: AppState | None = None

def get_state() -> AppState:
    global _state
    if _state is None:
        _state = AppState()
    return _state

@app.on_event("startup")
def _startup() -> None:
    # Don't start the CV pipeline automatically - wait for first request
    pass


@app.on_event("shutdown")
def _shutdown() -> None:
    if _state is not None:
        _state.stop()


@app.get("/")
def root() -> dict[str, Any]:
    return {
        "service": "CV Theft Detection API",
        "status": "running",
        "version": "1.0.0",
        "endpoints": {
            "health": "/health",
            "cameras": "/cameras/status",
            "events": "/events/recent",
            "stream": "/events/stream",
            "docs": "/docs"
        }
    }


@app.get("/health")
def health() -> dict[str, Any]:
    return {"ok": True, "config_path": CONFIG_PATH}


@app.get("/cameras/status")
def camera_status() -> Any:
    state = get_state()
    state.start()
    return [asdict(s) for s in state.ingest.status()]

@app.get("/cameras/{camera_id}/mjpeg")
def camera_mjpeg(request: Request, camera_id: str, fps: int = 10, quality: int = 80, annotate: int = 1):
    # LAN-friendly live preview (debug / operator viewing). For strict low-latency at scale, prefer WebRTC.
    state = get_state()
    state.start()
    if int(annotate) == 1:
        # If the annotated cache isn't populated yet (e.g. detector is slow), fall back to raw frames.
        return mjpeg_stream(
            request,
            state.ann_framehub,
            fallback_framehub=state.framehub,
            camera_id=camera_id,
            fps=fps,
            quality=quality,
        )
    return mjpeg_stream(request, state.framehub, camera_id=camera_id, fps=fps, quality=quality)


@app.get("/debug/tracks/{camera_id}")
def debug_tracks(camera_id: str) -> Any:
    """
    Quick sanity endpoint: tells us whether detection+tracking is producing anything.
    """
    state = get_state()
    state.start()
    tracks = state.latest_tracks(camera_id)
    return {
        "camera_id": camera_id,
        "count": len(tracks),
        "tracks": [
            {
                "track_id": t.track_id,
                "class_id": t.class_id,
                "score": t.score,
                "bbox": asdict(t.bbox),
                "global_person_id": t.global_person_id,
            }
            for t in tracks[:25]
        ],
    }


@app.get("/events/recent")
def events_recent(limit: int = 200) -> Any:
    state = get_state()
    state.start()
    evs = state.recent_events(limit=limit)
    return [{"seq": seq, **asdict(e)} for seq, e in evs]


@app.get("/events/stream")
def events_stream() -> StreamingResponse:
    state = get_state()
    state.start()
    
    def gen():
        # Emit something immediately so the browser/curl doesn't look "stuck".
        yield f"data: {json.dumps({'type': 'info', 'msg': 'connected'})}\n\n"

        last_seq = 0
        last_keepalive = time.time()
        last_stats = 0.0
        while True:
            evs = state.events_after(last_seq=last_seq, limit=200)
            if evs:
                for seq, e in evs:
                    last_seq = max(last_seq, seq)
                    payload = {"seq": seq, **asdict(e)}
                    yield f"data: {json.dumps(payload)}\n\n"

            # keepalive every ~2s so proxies/browsers don't time out
            now = time.time()
            if (now - last_stats) >= 2.0:
                counts = state.latest_track_counts()
                if counts:
                    yield f"data: {json.dumps({'type': 'stats', 'tracks': counts, 'ts_ms': int(now*1000)})}\n\n"
                last_stats = now
            if (now - last_keepalive) >= 2.0:
                yield ": keepalive\n\n"
                last_keepalive = now

            time.sleep(0.25)

    return StreamingResponse(gen(), media_type="text/event-stream")


@app.get("/config")
def get_config() -> JSONResponse:
    # Return raw config file for now; later we can add schema + validation
    p = Path(CONFIG_PATH)
    if not p.exists():
        return JSONResponse({"error": "config not found", "path": str(p)}, status_code=404)
    return JSONResponse({"path": str(p), "yaml": p.read_text(encoding="utf-8")})


@app.put("/config")
def put_config(yaml_text: str) -> JSONResponse:
    p = Path(CONFIG_PATH)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(yaml_text, encoding="utf-8")
    return JSONResponse({"ok": True, "path": str(p)})


