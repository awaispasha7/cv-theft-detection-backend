"""Run the processing pipeline over the config's file cameras as fast as possible, deterministically.

    python scripts/replay_offline.py --config configs/site.yaml --out data/replay/run1 [--fps N] [--seconds S] [--start-ms 0] [--evidence]

Writes events.jsonl, alerts.jsonl and ledger.jsonl (pick / return records) to --out; with --evidence also a
snapshot and a video clip per alert under <out>/evidence (slower).
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from collections import Counter
from collections.abc import Iterator
from dataclasses import asdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from core.alerts.evidence import EvidenceConfig, EvidenceRecorder
from core.config import AppConfig, load_config
from core.ingest.replay import iter_frames, step_index
from core.runtime.processor import FrameResult, Processor
from core.types import Frame


def run_offline(
    cfg: AppConfig, processor: Processor, fps: float, seconds: float | None = None, start_ms: int = 0
) -> Iterator[FrameResult]:
    """Step n gathers each camera's frame sampled for n/fps; all of them get ts_ms = start_ms + n/fps."""
    cams = [c for c in cfg.cameras if c.enabled and c.is_file]
    its = {c.id: iter_frames(c.rtsp_url, c.start_offset_s, fps) for c in cams}
    pending = {cid: next(it, None) for cid, it in its.items()}
    frame_ids = dict.fromkeys(its, 0)
    n = 0
    while any(p is not None for p in pending.values()) and (seconds is None or n < seconds * fps):
        frames: list[Frame] = []
        for cid, p in pending.items():
            if p is None or step_index(p[0], fps) > n:
                continue  # file ended, or a lower-fps file has no frame for this step
            frames.append(Frame(camera_id=cid, frame_id=frame_ids[cid], ts_ms=start_ms + round(n / fps * 1000), image=p[1]))
            frame_ids[cid] += 1
            pending[cid] = next(its[cid], None)
        if frames:
            yield from processor.process(frames)
        n += 1


def replay_to_dir(cfg: AppConfig, out: str | Path, fps: float | None = None, seconds: float | None = None,
                  start_ms: int = 0, evidence_on: bool = False) -> None:
    fps = fps or cfg.runtime.target_fps
    seconds = seconds if seconds is not None else cfg.section("offline").get("seconds")
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    evidence = None
    if evidence_on:
        shutil.rmtree(out / "evidence", ignore_errors=True)  # no clips left over from earlier runs
        ev_cfg = EvidenceConfig(**{**cfg.section("evidence"), "dir": str(out / "evidence")})
        evidence = EvidenceRecorder(ev_cfg, threaded=False)  # in-line, so a rerun gives the same files
    ledger_rows: list[dict] = []
    processor = Processor(cfg, evidence=evidence, ledger_sink=ledger_rows.append)

    t0 = time.perf_counter()
    events, frames, last_ts = [], 0, start_ms
    alerts_by_id = {}  # Alert objects are updated in place, so each ends in its final state
    for r in run_offline(cfg, processor, fps, seconds, start_ms):
        frames += 1
        last_ts = r.frame.ts_ms
        events.extend(r.events)
        alerts_by_id.update((a.alert_id, a) for a in r.alerts)
    wall_s = time.perf_counter() - t0

    if evidence is not None:
        evidence.close()  # finish clips that were still collecting
    alerts = list(alerts_by_id.values())
    for name, rows in (("events", map(asdict, events)), ("alerts", map(asdict, alerts)), ("ledger", ledger_rows)):
        with open(out / f"{name}.jsonl", "w", encoding="utf-8") as f:
            f.writelines(json.dumps(r) + "\n" for r in rows)

    footage_s = (last_ts - start_ms) / 1000 + 1 / fps if frames else 0.0
    print(f"footage {footage_s:.1f} s, frames {frames}, wall {wall_s:.1f} s, speed x{footage_s / max(wall_s, 1e-9):.2f}")
    for t, c in sorted(Counter(e.type for e in events).items()):
        print(f"  {t}: {c}")
    print(f"alerts {len(alerts)}: " + ", ".join(f"{a.type}/{a.severity}" for a in alerts))
    print(f"events, alerts, ledger -> {out}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/site.yaml")
    ap.add_argument("--out", required=True)
    ap.add_argument("--fps", type=float, default=None)
    ap.add_argument("--seconds", type=float, default=None)
    ap.add_argument("--start-ms", type=int, default=0)
    ap.add_argument("--evidence", action="store_true")
    args = ap.parse_args()
    replay_to_dir(load_config(args.config), args.out, args.fps, args.seconds, args.start_ms, args.evidence)


if __name__ == "__main__":
    main()
