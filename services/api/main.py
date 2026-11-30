from __future__ import annotations

import hmac
import json
import logging
import os
import re
import secrets
import statistics
import threading
import time
import tempfile
import traceback
from collections import deque
from contextlib import asynccontextmanager
from dataclasses import asdict
from pathlib import Path, PureWindowsPath
from typing import Any

from fastapi import Depends, FastAPI, HTTPException, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, Response, StreamingResponse
from pydantic import BaseModel, Field

from core.alerts.evidence import EvidenceConfig, EvidenceRecorder
from core.config import load_config, mask_urls
from core.ingest.multi import MultiCameraIngest
from core.storage.db import create_db
from core.storage.redis_state import create_redis
from core.types import Event, Frame, Track
from core.runtime.perf import Stopwatch
from core.runtime.framehub import FrameHub
from core.runtime.processor import Processor

from services.api.mjpeg import _encode_jpeg_bgr, mjpeg_stream
from services.api.annotate import draw_tracks_bgr


CONFIG_PATH = os.environ.get("CONFIG_PATH", str(Path("configs/site.yaml")))
DATA_DIR = Path("data")  # git-ignored: ledger.jsonl, alerts.jsonl, evidence/


MAX_JSONL_BYTES = 50_000_000
DB_RETRY_S = 300.0  # after a failed Postgres / Redis write, skip that store's writes this long (each retry can stall)
ERROR_LOG_EVERY_S = 10.0
_IDLE = {"running": False, "state": "stopped", "build_error": None, "detector": "none", "pose": False,
         "processed_per_s": 0.0, "batch_ms": None, "errors": 0, "last_error_ms": None, "last_error": None}


def _models(processor) -> tuple[str, bool]:
    """The provider the detector really runs on ("none": no model file, nothing is detected), and pose on/off."""
    det = getattr(processor, "detector", None)
    session = getattr(getattr(det, "_rt", None), "session", None)
    return (session.get_providers()[0] if session is not None else "none",
            getattr(getattr(processor, "pose", None), "session", None) is not None)


def _append_jsonl(path: Path, row: dict) -> None:
    """Best-effort (a full disk must not stop detection); the file rolls over to <name>.1 above MAX_JSONL_BYTES."""
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        try:
            if path.exists() and path.stat().st_size > MAX_JSONL_BYTES:
                path.replace(path.with_name(path.name + ".1"))
        except OSError:
            pass  # e.g. a reader holds the file open: keep appending, rotate on a later row
        with open(path, "a", encoding="utf-8") as f:
            f.write(json.dumps(row) + "\n")
    except OSError as e:
        print(f"[ERROR] could not write {path}: {e}")


_API_TOKEN: str | None = None  # resolved at start-up (`_lifespan`)


def api_token() -> str:
    """The API key: env API_TOKEN, else data/api_token.txt (created with a random key if missing)."""
    global _API_TOKEN
    if _API_TOKEN is None:
        key = os.environ.get("API_TOKEN", "").strip()
        if not key:
            f = DATA_DIR / "api_token.txt"
            key = f.read_text(encoding="utf-8").strip() if f.exists() else ""
            if not key:
                f.parent.mkdir(parents=True, exist_ok=True)
                try:
                    key = secrets.token_urlsafe(32)
                    with open(f, "x", encoding="utf-8") as fh:  # "x": two starters cannot both create it
                        fh.write(key)
                    print(f"[INFO] API key created in {f.resolve()} (send it as 'Authorization: Bearer <key>')")
                except FileExistsError:
                    key = f.read_text(encoding="utf-8").strip()
        _API_TOKEN = key
    return _API_TOKEN


def require_key(request: Request, token: str | None = Query(None)) -> None:
    """Bearer header, or `?token=` on GET only (img / video / EventSource cannot send headers)."""
    auth = request.headers.get("authorization", "")
    given = auth[7:].strip() if auth[:7].lower() == "bearer " else (token if request.method == "GET" else None)
    if not given or not hmac.compare_digest(given.encode(), api_token().encode()):
        raise HTTPException(status_code=401, detail="missing or wrong API key", headers={"WWW-Authenticate": "Bearer"})


AUTH = [Depends(require_key)]


class _MaskToken(logging.Filter):
    """uvicorn's access log prints the request path; `?token=<key>` must not reach it."""

    def filter(self, record: logging.LogRecord) -> bool:
        mask = lambda v: re.sub(r"(token=)[^&\s\"]*", r"\1***", v) if isinstance(v, str) else v  # noqa: E731
        record.args = tuple(mask(a) for a in record.args) if isinstance(record.args, tuple) else record.args
        record.msg = mask(record.msg)
        return True


logging.getLogger("uvicorn.access").addFilter(_MaskToken())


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
        self.processor: Processor | None = None

        self.ingest = MultiCameraIngest(self.cfg.cameras, self.cfg.runtime, self.cfg.section("replay"))
        self.framehub = FrameHub()
        self.ann_framehub = FrameHub()

        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._start_lock = threading.Lock()
        self._build_error: str | None = None
        self._loop_t0 = time.monotonic()
        self._batch_end: deque[float] = deque(maxlen=1000)  # monotonic end of each analysed batch (~10 s at 100/s)
        self._batch_ms: deque[float] = deque(maxlen=50)

        self._event_buf: list[Event] = []
        self._event_buf_lock = threading.Lock()
        self._event_seq = 0
        self._event_buf_seq: list[tuple[int, Event]] = []  # (seq, event)

        # Latest tracks per camera for annotated preview
        self._tracks_lock = threading.Lock()
        self._latest_tracks: dict[str, list[Track]] = {}

        self._down_until: dict[str, float] = {}  # store -> time.monotonic() until which its writes are skipped
        self._paused: set[str] = set()
        self._err_at = float("-inf")
        self._err_suppressed = 0
        self._errors = 0
        self._last_error: tuple[int, str] | None = None  # (wall-clock ms, last traceback line)

    def pipeline_status(self) -> dict[str, Any]:
        last = self._last_error
        running = self.processor is not None and self._thread is not None and self._thread.is_alive()
        now = time.monotonic()
        done = sum(t > now - 10 for t in list(self._batch_end))
        ms = list(self._batch_ms)
        detector, pose = _models(self.processor)
        return {
            "running": running,
            "state": "running" if running else "starting" if self._start_lock.locked()
                     else "failed" if self._build_error else "stopped",
            "build_error": mask_urls(self._build_error) if self._build_error else None,
            "detector": detector,
            "pose": pose,
            "processed_per_s": round(done / min(10.0, max(1.0, now - self._loop_t0)), 1),
            "batch_ms": round(statistics.median(ms), 1) if ms else None,
            "errors": self._errors,
            "last_error_ms": last[0] if last else None,
            "last_error": mask_urls(last[1]) if last else None,
        }

    def enable_processing(self) -> None:
        """
        Build the CV pipeline (detector/tracker/reid + event rules).
        Call this once models/engines are configured.
        """
        if self.processor is None:
            processor = Processor(self.cfg, ledger_sink=self._ledger_row)
            # after the Processor, so a failed build leaves no recorder thread behind
            processor.evidence = EvidenceRecorder(EvidenceConfig(**self.cfg.section("evidence")))
            self.processor = processor

    def _ledger_row(self, row: dict) -> None:
        # Pick/return records survive restarts in a plain file; Postgres too when it is up.
        _append_jsonl(DATA_DIR / "ledger.jsonl", row)
        self._db_insert("ledger", [{"ts_ms": row["ts_ms"], "person_id": row["person_id"], "action": row["action"],
                                    "item": str(row.get("product_key") or "unknown"), "qty": 1, "meta": row}])

    def _store_write(self, store: str, write) -> None:
        """Best-effort write to Postgres / Redis: after a failure that store is skipped for DB_RETRY_S."""
        if time.monotonic() < self._down_until.get(store, 0.0):
            return
        try:
            write()
        except Exception as e:
            self._down_until[store] = time.monotonic() + DB_RETRY_S
            if store not in self._paused:
                print(f"[ERROR] {store} write failed ({type(e).__name__}); {store} writes paused, retry in {DB_RETRY_S:.0f} s")
                self._paused.add(store)
            return
        if store in self._paused:
            self._paused.discard(store)
            print(f"[OK] {store} writes resumed")

    def _db_insert(self, table: str, rows: list[dict]) -> None:
        def write():
            with self.db.engine.begin() as conn:
                conn.execute(getattr(self.db, table).insert(), rows)

        if self.db is not None:
            self._store_write("Postgres", write)

    def _redis_push(self, events: list[Event]) -> None:
        # Rolling list of the last 1000 events (nothing reads it yet).
        def write():
            for e in events:
                self.redis.client.lpush("events", json.dumps(asdict(e)))
            self.redis.client.ltrim("events", 0, 999)

        if self.redis is not None:
            self._store_write("Redis", write)

    def start(self) -> None:
        # Idempotent and safe from many request threads at once: one build; callers during it return at once.
        if not self._start_lock.acquire(blocking=False):
            return
        try:
            if self._thread is not None and self._thread.is_alive():
                return

            # Storage is best-effort so the API can boot without Docker.
            try:
                self.db = create_db(self.cfg.storage.postgres_dsn)
            except Exception as e:
                self.db = None
                print(f"WARNING: Postgres not reachable at start ({type(e).__name__}): no DB writes until a restart")
            try:
                self.redis = create_redis(self.cfg.storage.redis_url)
            except Exception:
                self.redis = None

            # Enable CV processing (load models and event rules)
            try:
                self.enable_processing()
                detector, pose = _models(self.processor)
                print(f"[OK] pipeline: detector={detector}, pose={'on' if pose else 'off'}")
            except Exception as e:
                self._build_error = f"{type(e).__name__}: {e}"
                print(f"WARNING: CV pipeline not enabled: {e}")
                print("  Cameras will stream but no detection/tracking will occur")

            self.ingest.start()
            self._stop.clear()
            self._thread = threading.Thread(target=self._loop, name="pipeline", daemon=True)
            self._thread.start()
        finally:
            self._start_lock.release()

    def stop(self) -> None:
        self._stop.set()
        self.ingest.stop()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
        self._thread = None
        if self.processor is not None and self.processor.evidence is not None:
            self.processor.evidence.close()  # finish clips that are still collecting

    def _loop(self) -> None:
        self._loop_t0 = time.monotonic()
        while not self._stop.is_set():
            # Newest frame of each camera, processed together (one detector batch per instant). Older frames are
            # dropped by poll_batch: that is the back-pressure when a batch takes longer than a frame interval.
            frames = self.ingest.poll_batch(timeout_s=0.05)
            if not frames:
                continue
            # Always publish latest frame for viewing (WebRTC/MJPEG), even without a pipeline.
            for frame in frames:
                self.framehub.set(frame.camera_id, frame.ts_ms, frame.image)
            if self.processor is None:
                continue
            sw = Stopwatch()
            try:
                self._process_frames(frames)
            except Exception:
                self._report_error()
                continue
            self._batch_ms.append(sw.elapsed_ms())
            self._batch_end.append(time.monotonic())

    def _report_error(self) -> None:
        self._errors += 1
        self._last_error = (int(time.time() * 1000), traceback.format_exc().strip().splitlines()[-1])
        now = time.monotonic()
        if now - self._err_at < ERROR_LOG_EVERY_S:
            self._err_suppressed += 1
            return
        print(f"[ERROR] processing failed ({self._err_suppressed} similar suppressed):\n{traceback.format_exc()}")
        self._err_at, self._err_suppressed = now, 0

    def _process_frames(self, frames: list[Frame]) -> None:
        if self.processor is None:
            return
        events: list[Event] = []
        for r in self.processor.process(frames):
            frame = r.frame
            # Store latest tracks for annotated streaming
            with self._tracks_lock:
                self._latest_tracks[frame.camera_id] = r.tracks

            # Pre-render annotated frame at processing cadence (much cheaper than drawing per MJPEG tick)
            try:
                annotated = draw_tracks_bgr(frame.image, r.tracks, label_map=self.processor.label_map)
                self.ann_framehub.set(frame.camera_id, frame.ts_ms, annotated)
            except Exception as e:
                print(f"[ERROR] Annotation failed for {frame.camera_id}: {e}")
            events.extend(r.events)
            for a in r.alerts:
                _append_jsonl(DATA_DIR / "alerts.jsonl", asdict(a))
        if not events:
            return

        with self._event_buf_lock:
            for e in events:
                self._event_seq += 1
                self._event_buf_seq.append((self._event_seq, e))
            self._event_buf_seq = self._event_buf_seq[-1000:]

        # Persist to Postgres (best-effort)
        self._db_insert("events", [{"ts_ms": e.ts_ms, "camera_id": e.camera_id, "type": e.type,
                                    "subject_id": e.subject_id, "payload": e.payload} for e in events])
        self._redis_push(events)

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


@asynccontextmanager
async def _lifespan(_app: FastAPI):
    # Detection starts with the backend (after a night reboot no browser is open), in the background so that
    # /health answers while the models load. CV_AUTOSTART=0 leaves it to the first request (tests).
    global _boot
    api_token()  # create the key file now, once, before any request
    if os.environ.get("CV_AUTOSTART", "1") != "0":
        _boot = threading.Thread(target=lambda: get_state().start(), name="autostart", daemon=True)
        _boot.start()
    yield
    if _state is not None:
        _state.stop()


# no /docs, /redoc or /openapi.json: they would list every route to anyone, and cannot send the key
app = FastAPI(title="CV Platform API", lifespan=_lifespan, docs_url=None, redoc_url=None, openapi_url=None)
app.add_middleware(
    CORSMiddleware,
    allow_origins=_cors_origins(),
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Lazy initialization - create state only when needed
_state: AppState | None = None
_state_lock = threading.Lock()
_boot: threading.Thread | None = None

def get_state() -> AppState:
    global _state
    with _state_lock:  # concurrent first requests must share one state
        if _state is None:
            _state = AppState()
        return _state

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
            "alerts": "/alerts/recent",
            "stream": "/events/stream",
        }
    }


@app.get("/health")
def health() -> dict[str, Any]:
    pipeline = _state.pipeline_status() if _state is not None else dict(_IDLE)  # never starts or waits for it
    if pipeline["state"] == "stopped" and _boot is not None and _boot.is_alive():
        pipeline["state"] = "starting"  # the start-up thread has not reached start() yet
    return {"ok": True, "pipeline": pipeline}


@app.get("/cameras/status", dependencies=AUTH)
def camera_status() -> Any:
    state = get_state()
    state.start()
    return [asdict(s) for s in state.ingest.status()]

@app.get("/cameras/{camera_id}/mjpeg", dependencies=AUTH)
def camera_mjpeg(request: Request, camera_id: str, fps: int = Query(10, ge=1, le=30), quality: int = Query(80, ge=1, le=100), annotate: int = 1):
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


@app.get("/cameras/{camera_id}/snapshot.jpg", dependencies=AUTH)
def camera_snapshot(camera_id: str, quality: int = Query(70, ge=1, le=100)) -> Response:
    # One JPEG of the latest frame (annotated if ready). Wall tiles poll this: a browser keeps only ~6
    # connections per host open, so more than a few MJPEG streams at once stall.
    state = get_state()
    state.start()
    lf = state.ann_framehub.get(camera_id) or state.framehub.get(camera_id)
    if lf is None:
        raise HTTPException(404, "no frame yet")
    return Response(_encode_jpeg_bgr(lf.image, quality), media_type="image/jpeg", headers={"Cache-Control": "no-store"})


@app.get("/debug/tracks/{camera_id}", dependencies=AUTH)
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


@app.get("/events/recent", dependencies=AUTH)
def events_recent(limit: int = Query(200, ge=1, le=1000)) -> Any:
    state = get_state()
    state.start()
    evs = state.recent_events(limit=limit)
    return [{"seq": seq, **asdict(e)} for seq, e in evs]


@app.get("/events/stream", dependencies=AUTH)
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


@app.get("/alerts/recent", dependencies=AUTH)
def alerts_recent(limit: int = Query(100, ge=1, le=1000)) -> Any:
    """Deduplicated alerts, newest first. `evidence` holds paths to fetch from /evidence/<path>."""
    state = get_state()
    state.start()
    if state.processor is None:
        return []
    return [asdict(a) for a in reversed(state.processor.alerts.recent(limit))]


@app.get("/evidence/{path:path}", dependencies=AUTH)
def evidence_file(path: str) -> FileResponse:
    rel = PureWindowsPath(path)  # reject UNC / drive paths before any filesystem call (resolve() would open them)
    if rel.drive or rel.root or ".." in rel.parts:
        raise HTTPException(status_code=404, detail="not found")
    state = get_state()
    try:
        root = Path(EvidenceConfig(**state.cfg.section("evidence")).dir).resolve()
        target = (root / path).resolve()
        ok = target.is_relative_to(root) and target.is_file()  # no escaping the evidence folder
    except (ValueError, OSError):  # e.g. NUL byte in the path
        ok = False
    if not ok:
        raise HTTPException(status_code=404, detail="not found")
    return FileResponse(target)


@app.get("/config", dependencies=AUTH)
def get_config() -> JSONResponse:
    # camera passwords are masked: `scheme://user:***@`
    p = Path(CONFIG_PATH)
    if not p.exists():
        return JSONResponse({"error": "config not found", "path": str(p)}, status_code=404)
    return JSONResponse({"path": str(p), "yaml": mask_urls(p.read_text(encoding="utf-8"))})


class ConfigBody(BaseModel):
    yaml: str = Field(max_length=1_000_000)


@app.put("/config", dependencies=AUTH)
def put_config(body: ConfigBody) -> JSONResponse:
    """Body: JSON {"yaml": "<the whole config file>"}. Nothing is written unless it loads as a config."""
    if ":***@" in body.yaml:
        raise HTTPException(400, "the config holds a masked password (:***@); put the real one in an environment variable and write ${NAME}")
    p = Path(CONFIG_PATH)
    p.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as d:
        probe = Path(d) / "site.yaml"
        probe.write_text(body.yaml, encoding="utf-8")
        try:
            load_config(probe)
        except Exception as e:  # bad YAML, missing section, wrong field: all the same to the caller
            raise HTTPException(400, f"not a valid config: {type(e).__name__}: {mask_urls(str(e))[:300]}")
    p.write_text(body.yaml, encoding="utf-8")
    return JSONResponse({"ok": True, "path": str(p)})
