from __future__ import annotations

import json
import os
import threading
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

from fastapi import FastAPI
from fastapi.responses import JSONResponse, StreamingResponse

from apps.theft_detection.rules import TheftRules, TheftRulesConfig
from core.config import load_config
from core.events.engine import EventEngine
from core.ingest.multi import MultiCameraIngest
from core.storage.db import create_db
from core.storage.redis_state import create_redis
from core.types import Event, Frame
from core.runtime.perf import AdaptiveSkipper, PerfBudget, Stopwatch
from core.vision.detectors.rtdetr import RtDetrDetector
from core.vision.pipeline import VisionPipeline
from core.vision.reid.linker import CrossCameraReId, ReIdConfigRuntime, build_reid_model
from core.vision.trackers.bytetrack import ByteTrackTracker


CONFIG_PATH = os.environ.get("CONFIG_PATH", str(Path("configs/site.yaml")))


class AppState:
    def __init__(self):
        self.cfg = load_config(CONFIG_PATH)
        self.db = None
        self.redis = None

        # Build vision modules
        person_class = int(self.cfg.detector.classes.get("person", 0))
        product_ids_raw = self.cfg.detector.classes.get("product", [])
        product_class_ids = set(product_ids_raw if isinstance(product_ids_raw, list) else [int(product_ids_raw)])

        label_map: dict[int, str] = {person_class: "person"}
        for pid in product_class_ids:
            label_map[int(pid)] = "product"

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

        self.ingest = MultiCameraIngest(self.cfg.cameras, self.cfg.runtime)
        self._skipper = AdaptiveSkipper(
            PerfBudget(target_fps=self.cfg.runtime.target_fps, budget_ms=1000.0 / float(self.cfg.runtime.target_fps))
        )

        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

        self._event_buf: list[Event] = []
        self._event_buf_lock = threading.Lock()

    def start(self) -> None:
        # Storage is best-effort so the API can boot without Docker.
        try:
            self.db = create_db(self.cfg.storage.postgres_dsn)
        except Exception:
            self.db = None
        try:
            self.redis = create_redis(self.cfg.storage.redis_url)
        except Exception:
            self.redis = None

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
            if not self._skipper.should_process():
                continue
            sw = Stopwatch()
            self._process_frame(frame)
            self._skipper.observe_ms(sw.elapsed_ms())

    def _process_frame(self, frame: Frame) -> None:
        vr = self.vision.process(frame)
        events = self.events.process(frame, vr.tracks)
        if not events:
            return

        with self._event_buf_lock:
            self._event_buf.extend(events)
            self._event_buf = self._event_buf[-1000:]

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

    def recent_events(self, limit: int = 200) -> list[Event]:
        with self._event_buf_lock:
            return list(self._event_buf[-limit:])


app = FastAPI(title="CV Platform API")
state = AppState()


@app.on_event("startup")
def _startup() -> None:
    state.start()


@app.on_event("shutdown")
def _shutdown() -> None:
    state.stop()


@app.get("/health")
def health() -> dict[str, Any]:
    return {"ok": True, "config_path": CONFIG_PATH}


@app.get("/cameras/status")
def camera_status() -> Any:
    return [asdict(s) for s in state.ingest.status()]


@app.get("/events/recent")
def events_recent(limit: int = 200) -> Any:
    evs = state.recent_events(limit=limit)
    return [asdict(e) for e in evs]


@app.get("/events/stream")
def events_stream() -> StreamingResponse:
    def gen():
        idx = 0
        while True:
            evs = state.recent_events(limit=200)
            if idx < len(evs):
                for e in evs[idx:]:
                    yield f"data: {json.dumps(asdict(e))}\n\n"
                idx = len(evs)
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


