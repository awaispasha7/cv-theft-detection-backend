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
from fastapi.responses import HTMLResponse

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
        self._event_seq = 0
        self._event_buf_seq: list[tuple[int, Event]] = []  # (seq, event)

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
    return [{"seq": seq, **asdict(e)} for seq, e in evs]


@app.get("/events/stream")
def events_stream() -> StreamingResponse:
    def gen():
        last_seq = 0
        last_keepalive = time.time()
        while True:
            evs = state.events_after(last_seq=last_seq, limit=200)
            if evs:
                for seq, e in evs:
                    last_seq = max(last_seq, seq)
                    payload = {"seq": seq, **asdict(e)}
                    yield f"data: {json.dumps(payload)}\n\n"

            # keepalive every ~5s so proxies/browsers don't time out
            now = time.time()
            if (now - last_keepalive) >= 5.0:
                yield ": keepalive\n\n"
                last_keepalive = now

            time.sleep(0.25)

    return StreamingResponse(gen(), media_type="text/event-stream")

@app.get("/events/stream/ui")
def events_stream_ui() -> HTMLResponse:
    html = """<!doctype html>
<html>
  <head>
    <meta charset="utf-8"/>
    <title>Events Stream</title>
    <style>
      body { font-family: ui-sans-serif, system-ui, -apple-system, Segoe UI, Roboto, Arial; margin: 16px; }
      #status { margin-bottom: 12px; }
      #log { white-space: pre; background: #111; color: #ddd; padding: 12px; border-radius: 8px; height: 70vh; overflow: auto; }
      .ok { color: #0a0; }
      .bad { color: #a00; }
    </style>
  </head>
  <body>
    <div id="status">Connecting…</div>
    <div id="log"></div>
    <script>
      const statusEl = document.getElementById('status');
      const logEl = document.getElementById('log');
      function log(line) {
        logEl.textContent += line + "\\n";
        logEl.scrollTop = logEl.scrollHeight;
      }
      const es = new EventSource('/events/stream');
      es.onopen = () => { statusEl.textContent = 'Connected'; statusEl.className = 'ok'; };
      es.onerror = () => { statusEl.textContent = 'Disconnected / error (see console)'; statusEl.className = 'bad'; };
      es.onmessage = (evt) => {
        try {
          const obj = JSON.parse(evt.data);
          log(JSON.stringify(obj));
        } catch(e) {
          log(evt.data);
        }
      };
      log('Waiting for events…');
    </script>
  </body>
</html>"""
    return HTMLResponse(html)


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


