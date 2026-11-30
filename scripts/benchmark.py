"""Time the processing pipeline stage by stage on the config's file cameras, one batch of frames per step.

    python scripts/benchmark.py --config configs/replay.sample.yaml [--cameras N] [--seconds S] [--loop] [--fp16]
    python scripts/benchmark.py --config <cfg> --gate [--fp16]   # TensorRT vs CUDA FP32 detections on 20 frames

Models are built by the Processor from the config, as in the live pipeline (runtime.tensorrt / trt_cache_dir /
trt_fp16; --fp16 sets trt_fp16; the first TensorRT run builds the engine: ~1 min). --cameras N repeats the config's cameras when N is larger. --loop runs the detector frame by
frame even when the model could batch. Times are ms per batch, after WARMUP batches. fps/cam = batches per
second of processing; decode is not in it because live cameras decode in their own threads.
"""
from __future__ import annotations

import argparse
import subprocess
import sys
import time
from collections import defaultdict
from dataclasses import replace
from itertools import islice
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
from scipy.optimize import linear_sum_assignment

from core.config import load_config
from core.ingest.replay import iter_frames
from core.runtime.processor import Processor
from core.types import Frame
from core.vision.detectors.rtdetr import RtDetrDetector

WARMUP = 10
STAGES = ("decode", "detect", "track", "reid", "pose", "shelf", "rules")


def timed(obj, method: str, stage: str, acc: dict) -> None:
    f = getattr(obj, method)

    def run(*a, **k):
        t = time.perf_counter()
        try:
            return f(*a, **k)
        finally:
            acc[stage] += time.perf_counter() - t

    setattr(obj, method, run)


def vram_mib() -> int:
    """Memory used on the whole GPU (WDDM reports no per-process figure)."""
    out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                         capture_output=True, text=True, check=True).stdout
    return int(out.split()[0])


def detector(cfg, tensorrt: bool) -> RtDetrDetector:
    return RtDetrDetector(cfg.detector.engine_path, cfg.detector.onnx_path, conf_threshold=0.3,
                          iou_threshold=cfg.detector.iou_threshold, tensorrt=tensorrt,
                          trt_cache_dir=cfg.runtime.trt_cache_dir, trt_fp16=cfg.runtime.trt_fp16)


def gate(cfg) -> bool:
    """TensorRT must find the same objects as CUDA FP32: count above 0.35 within 1, boxes 3 px, scores 0.05."""
    cams = [c for c in cfg.cameras if c.enabled and c.is_file]
    frames = [Frame(c.id, i, 0, img) for c in cams for i, (_, img) in enumerate(islice(iter_frames(c.rtsp_url, 0.0, 0.2), 7))][:20]
    ref = detector(cfg, False).detect_batch(frames)
    trt = detector(cfg, True)
    if trt._rt.session.get_providers()[0] != "TensorrtExecutionProvider":
        print("gate: TensorRT is not running (see the [ort] line), nothing to compare")
        return False
    got = trt.detect_batch(frames)
    failed, worst_px, worst_ds, n, n_ref = 0, 0.0, 0.0, 0, 0
    for f, a, b in zip(frames, ref, got, strict=True):
        a35, b35 = [d for d in a if d.score >= 0.35], [d for d in b if d.score >= 0.35]
        n_ref += len(a35)
        box = lambda d: np.array([d.bbox.x1, d.bbox.y1, d.bbox.x2, d.bbox.y2])
        cost = np.array([[np.abs(box(x) - box(y)).max() if x.class_id == y.class_id else 1e6 for y in b] for x in a35])
        rows, cols = linear_sum_assignment(cost.reshape(len(a35), len(b))) if a35 and b else ([], [])
        pairs = [(a35[r], b[c]) for r, c in zip(rows, cols) if cost[r, c] <= 3 and abs(a35[r].score - b[c].score) <= 0.05]
        for x, y in pairs:
            worst_px, worst_ds = max(worst_px, float(np.abs(box(x) - box(y)).max())), max(worst_ds, abs(x.score - y.score))
        n += len(pairs)
        ok = abs(len(a35) - len(b35)) <= 1 and len(a35) - len(pairs) <= 1  # one borderline object may cross 0.35
        failed += not ok
        if not ok:
            print(f"  {f.camera_id} #{f.frame_id}: cuda {len(a35)}, trt {len(b35)}, matched {len(pairs)}")
    print(f"gate {'fp16' if cfg.runtime.trt_fp16 else 'fp32'}: {'PASS' if failed == 0 else 'FAIL'} - "
          f"{failed}/{len(frames)} frames failed, {n} of {n_ref} CUDA boxes >= 0.35 matched, "
          f"worst box diff {worst_px:.2f} px, worst score diff {worst_ds:.3f}")
    return failed == 0


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--cameras", type=int, default=None)
    ap.add_argument("--seconds", type=float, default=20.0)
    ap.add_argument("--loop", action="store_true", help="detector frame by frame")
    ap.add_argument("--fp16", action="store_true", help="TensorRT in FP16 (default FP32)")
    ap.add_argument("--gate", action="store_true")
    args = ap.parse_args()

    cfg = load_config(args.config)
    if args.fp16:
        cfg = replace(cfg, runtime=replace(cfg.runtime, trt_fp16=True))
    if args.gate:
        sys.exit(0 if gate(cfg) else 1)
    fps = cfg.runtime.target_fps
    cams = [c for c in cfg.cameras if c.enabled and c.is_file]
    n_cams = args.cameras or len(cams)
    cams = [replace(cams[i % len(cams)], id=f"{cams[i % len(cams)].id}{'_' + str(i) if i >= len(cams) else ''}") for i in range(n_cams)]
    cfg = replace(cfg, cameras=cams)

    vram0 = vram_mib()
    t = time.perf_counter()
    processor = Processor(cfg)
    if args.loop:
        processor.detector.batched = False
    load_s = time.perf_counter() - t

    acc: dict[str, float] = defaultdict(float)
    for obj, method, stage in ((processor.detector, "detect_batch", "detect"), (processor.tracker, "update", "track"),
                               (processor.reid, "link", "reid"), (processor.pose, "estimate", "pose"),
                               (processor.shelf, "update", "shelf"), (processor.events, "process_observation", "rules"),
                               (processor.alerts, "offer", "rules")):
        if obj is not None:
            timed(obj, method, stage, acc)

    its = [iter_frames(c.rtsp_url, c.start_offset_s, fps) for c in cams]
    batch_ms, peak, per_batch = [], vram0, []
    for n in range(int(args.seconds * fps) + WARMUP):
        if n == WARMUP:
            acc.clear()
        t = time.perf_counter()
        items = [next(it, None) for it in its]
        acc["decode"] += time.perf_counter() - t
        if any(i is None for i in items):
            break  # the shortest clip ended
        before, t = dict(acc), time.perf_counter()
        processor.process([Frame(c.id, n, round(n / fps * 1000), img) for c, (_, img) in zip(cams, items)])
        if n >= WARMUP:
            batch_ms.append((time.perf_counter() - t) * 1000)
            per_batch.append({k: (acc[k] - before.get(k, 0.0)) * 1000 for k in STAGES[1:]})
        if n % 10 == 0:  # ponytail: samples (nvidia-smi takes ~0.1 s); ORT memory arenas only grow, so the end is ~the peak
            peak = max(peak, vram_mib())
    peak = max(peak, vram_mib())

    ms = np.array(batch_ms)
    rt = getattr(processor.detector, "_rt", None)  # RT-DETR; the YOLO detector has none
    provider = rt.session.get_providers()[0].replace("ExecutionProvider", "") if rt and rt.session else "?"
    if provider == "Tensorrt":
        provider += " fp16" if cfg.runtime.trt_fp16 else " fp32"
    mode = "batched" if getattr(processor.detector, "batched", False) else "loop"
    print(f"{len(ms)} batches of {n_cams} frames, models loaded in {load_s:.1f} s; slowest batch {ms.max():.0f} ms: "
          + ", ".join(f"{k} {v:.0f}" for k, v in per_batch[int(ms.argmax())].items())
          + "; p95 by stage: " + ", ".join(f"{k} {np.percentile([b[k] for b in per_batch], 95):.0f}" for k in STAGES[1:]))
    cols = ["model", "reid", "provider", "detector", "cams", *STAGES, "ms/batch", "p95", "fps/cam", "VRAM MiB"]
    print("| " + " | ".join(cols) + " |")
    print("|" + "---|" * len(cols))
    row = [Path(cfg.detector.onnx_path).stem, Path(cfg.reid.onnx_path).stem, provider, mode, str(n_cams),
           *(f"{acc[k] / len(ms) * 1000:.1f}" for k in STAGES),
           f"{ms.mean():.1f}", f"{np.percentile(ms, 95):.1f}", f"{1000 / ms.mean():.1f}", f"{peak - vram0}"]
    print("| " + " | ".join(row) + " |")


if __name__ == "__main__":
    main()
