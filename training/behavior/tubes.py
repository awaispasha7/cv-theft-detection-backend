"""Person tubes for the behaviour model: one samples.csv row -> uint8 T x S x S x 3 (RGB), deterministic.

full   = crop from the 960x540 file.
lowres = frame scaled by 240/540 first (people as tall as on a 320x240 camera) and JPEG q40 (DVR compression),
         then the same crop, resized up to the model size.
Window: `frames` slots over a FIXED `window_s` (2 s or 4 s, the same for every class) around the middle of the
sample's span. The length never depends on the sample: a span-length window ("stretch", round 8 v1) handed the
model the annotated duration, which the live system does not have (pay spans ~11 s, pickups ~0.6 s).
Crop: ONE static square for the whole tube, from the actor's box at the window middle (see tube_boxes).
"""
from __future__ import annotations

import csv
import gc
import json
import os
import shutil
import zlib
from dataclasses import dataclass, replace

import cv2
import numpy as np

CLASSES = ["pickup", "putback", "handover", "pay", "normal"]  # `theft` rows (5 in all of MEVA) are excluded
LOWRES = 240 / 540
ALLOWED_WINDOWS_S = (2.0, 4.0)  # label-independent windows only; build_index writes boxes for the longest
CACHE_CAP_GB, DISK_FLOOR_GB = 12.0, 15.0  # constraints.md: tube cache <= 12 GB, D: keeps >= 15 GB free
TUBE_RULE = "static-crop-v2"  # in the cache folder hash: tubes cut by another rule are never reused
SKIP_WINDOW_S = 2.0  # the skip rule looks at the central 2 s for every window, so all windows use the same samples


class CacheFull(RuntimeError):
    pass


@dataclass(frozen=True)
class TubeCfg:
    mode: str = "full"  # full | lowres
    frames: int = 16
    window_s: float = 2.0
    size: int = 112
    pad: float = 0.25  # square side = longer box side x (1 + pad)
    lowres_scale: float = LOWRES
    jpeg_q: int = 40
    max_gap_s: float = 0.5  # interpolate box gaps up to this; a frame farther from any box counts as missing
    max_missing: float = 0.25  # skip a sample with more missing frames than this share

    def __post_init__(self):
        if self.window_s not in ALLOWED_WINDOWS_S:
            raise ValueError(f"window_s {self.window_s} not in {ALLOWED_WINDOWS_S} (fixed, label-independent windows)")


def load_samples(data_dir: str, split: str | None = None) -> list[dict]:
    with open(os.path.join(data_dir, "samples.csv"), newline="") as f:
        return [r for r in csv.DictReader(f) if r["label"] in CLASSES and split in (None, r["split"])]


def slot_times(t0: float, t1: float, cfg: TubeCfg) -> np.ndarray:
    start = max(0.0, (t0 + t1) / 2 - cfg.window_s / 2)
    return start + (np.arange(cfg.frames) + 0.5) * cfg.window_s / cfg.frames


def boxes_at(boxes, ts: np.ndarray, max_gap: float) -> tuple[np.ndarray, np.ndarray]:
    """-> (len(ts) x 4 boxes, missing mask). Linear inside gaps <= max_gap, else the nearest box;
    missing = not interpolated and the nearest box is more than max_gap away."""
    b = np.asarray(boxes, np.float64).reshape(-1, 5)
    if len(b) == 1:
        b = np.vstack([b, b])
    t = b[:, 0]
    out = np.stack([np.interp(ts, t, b[:, k]) for k in range(1, 5)], 1)
    hi = np.searchsorted(t, ts).clip(1, len(t) - 1)
    interp = (ts >= t[0]) & (ts <= t[-1]) & (t[hi] - t[hi - 1] <= max_gap)
    j = np.abs(ts[:, None] - t[None]).argmin(1)
    out[~interp] = b[j[~interp], 1:]
    return out, ~interp & (np.abs(ts - t[j]) > max_gap)


def read_boxes(data_dir: str, row: dict):
    with open(os.path.join(data_dir, row["box_file"])) as f:
        return json.load(f)


def keep(row: dict, boxes, cfg: TubeCfg) -> bool:
    """The skip rule, from the boxes alone (no decoding), on the central SKIP_WINDOW_S of any window."""
    ts = slot_times(float(row["t0_s"]), float(row["t1_s"]), replace(cfg, window_s=SKIP_WINDOW_S))
    _, miss = boxes_at(boxes, ts, cfg.max_gap_s)
    return bool(miss.mean() <= cfg.max_missing)


def tube_boxes(boxes, times: np.ndarray, cfg: TubeCfg) -> np.ndarray:
    """The crop box for every slot: the actor's box at the window middle (= the span middle), held for the whole
    tube, for every class. MEVA annotates most pickup / putback actors only during the activity (actor tracks of
    ~0.6 s), so per-frame boxes froze at both ends of exactly those classes (95 % / 87 % of their tubes): a label
    cue. Live: the track's box at the moment of the action, held for the window - the same rule."""
    b, _ = boxes_at(boxes, np.array([(times[0] + times[-1]) / 2]), cfg.max_gap_s)
    return np.repeat(b, len(times), 0)


def read_frames(path: str, times: np.ndarray, threads: int = 2) -> list[np.ndarray]:
    """BGR frame nearest to each (sorted) time in seconds from the first frame; one seek. Past the end: the last
    frame. Holds only the previous frame: keeping the window's frames with FFmpeg's default thread count (one
    per core) took up to 1.2 GB per process, and DataLoader workers ran Windows out of commit."""
    import av

    out: list = [None] * len(times)
    j, prev = 0, None  # prev = (t, frame)
    with av.open(path) as c:
        s = c.streams.video[0]
        s.thread_type, s.thread_count = "AUTO", threads
        t_first = float((s.start_time or 0) * s.time_base)
        c.seek(int((t_first + max(0.0, times[0] - 0.2)) / s.time_base), stream=s, backward=True)
        for fr in c.decode(s):
            t = fr.time - t_first
            while j < len(times) and times[j] <= t:
                near = prev is None or abs(t - times[j]) < abs(prev[0] - times[j])  # a tie: the earlier frame
                out[j] = (fr if near else prev[1]).to_ndarray(format="bgr24")
                j += 1
            if j == len(times):
                break
            prev = (t, fr)
    if j < len(times):  # the file ended first: the rest get its last frame
        if prev is None:
            raise ValueError(f"no frames at {times[0]:.2f}s in {path}")
        last = prev[1].to_ndarray(format="bgr24")
        out[j:] = [last] * (len(times) - j)
    # PyAV's container/stream objects form reference cycles that hold decoder buffers (~1.1 MB per call, 23 GB
    # of commit in a 6-minute training run); drop every reference, then a young-generation collection frees
    # them (~0 ms; a full gc.collect() costs ~100 ms with torch imported)
    del c, s, fr, prev
    gc.collect(1)
    return out


def crop(img: np.ndarray, cx: float, cy: float, side: float, size: int) -> np.ndarray:
    """Square crop centred at (cx, cy), black outside the frame, resized to size x size."""
    s = max(2, int(round(side)))
    x0, y0 = int(round(cx - s / 2)), int(round(cy - s / 2))
    h, w = img.shape[:2]
    out = np.zeros((s, s, 3), np.uint8)
    xa, ya, xb, yb = max(0, x0), max(0, y0), min(w, x0 + s), min(h, y0 + s)
    if xb > xa and yb > ya:
        out[ya - y0:yb - y0, xa - x0:xb - x0] = img[ya:yb, xa:xb]
    return cv2.resize(out, (size, size), interpolation=cv2.INTER_AREA if s > size else cv2.INTER_LINEAR)


def degrade(img: np.ndarray, scale: float, jpeg_q: int) -> np.ndarray:
    """The `lowres` picture: area-downscale, then a JPEG round trip (img is BGR, as cv2 expects)."""
    h, w = img.shape[:2]
    img = cv2.resize(img, (round(w * scale), round(h * scale)), interpolation=cv2.INTER_AREA)
    return cv2.imdecode(cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, jpeg_q])[1], cv2.IMREAD_COLOR)


def tube_from_frames(frames: list[np.ndarray], boxes: np.ndarray, cfg: TubeCfg,
                     jitter: tuple[float, float, float] = (0.0, 0.0, 1.0), flip: bool = False) -> np.ndarray:
    """frames BGR (960x540 space), boxes len(frames) x 4 in 960x540 px -> RGB uint8 T x S x S x 3.
    jitter = (dx, dy, ds): shift by dx/dy of the side and scale the side by ds, same for every frame."""
    scale = cfg.lowres_scale if cfg.mode == "lowres" else 1.0
    out = []
    for img, (x1, y1, x2, y2) in zip(frames, boxes):
        if cfg.mode == "lowres":
            img = degrade(img, scale, cfg.jpeg_q)
        side = max(x2 - x1, y2 - y1) * (1 + cfg.pad) * scale * jitter[2]
        cx, cy = (x1 + x2) / 2 * scale + jitter[0] * side, (y1 + y2) / 2 * scale + jitter[1] * side
        out.append(crop(img, cx, cy, side, cfg.size))
    t = np.stack(out)[..., ::-1]
    return np.ascontiguousarray(t[:, :, ::-1] if flip else t)


def make_tube(row: dict, data_dir: str, cfg: TubeCfg, rng: np.random.Generator | None = None,
              lowres_range: tuple[float, float] | None = None) -> np.ndarray:
    """Decode + crop one sample. rng given = training augmentation: flip, +-5 % shift, 0.9-1.1 scale, and in
    `lowres` mode a random scale in lowres_range (if given) instead of 240/540."""
    times = slot_times(float(row["t0_s"]), float(row["t1_s"]), cfg)
    boxes = tube_boxes(read_boxes(data_dir, row), times, cfg)
    jitter, flip = (0.0, 0.0, 1.0), False
    if rng is not None:
        jitter = (rng.uniform(-0.05, 0.05), rng.uniform(-0.05, 0.05), rng.uniform(0.9, 1.1))
        flip = bool(rng.random() < 0.5)
        if lowres_range and cfg.mode == "lowres":
            cfg = replace(cfg, lowres_scale=rng.uniform(*lowres_range))
    return tube_from_frames(read_frames(row["video"], times), boxes, cfg, jitter, flip)


def cache_path(cache_dir: str, row: dict, cfg: TubeCfg, data_dir: str) -> str:
    """One folder per TubeCfg (hash of every setting); the file name hashes the sample's video, times, label and
    box-file bytes, so a rebuilt index never serves a tube cut from old boxes (unchanged samples stay valid)."""
    with open(os.path.join(data_dir, row["box_file"]), "rb") as f:
        key = zlib.crc32(f.read() + "|".join(row[k] for k in ("video", "t0_s", "t1_s", "label")).encode())
    folder = f"{cfg.mode}_{cfg.size}_{zlib.crc32((TUBE_RULE + repr(cfg)).encode()):08x}"
    return os.path.join(cache_dir, folder, f"{row['sample_id']}_{key:08x}.npy")


def tube_bytes(cfg: TubeCfg) -> int:
    return cfg.frames * cfg.size * cfg.size * 3 + 128  # .npy header


def dir_bytes(path: str) -> int:
    return sum(e.stat().st_size for d, _, fs in os.walk(path) for e in os.scandir(d) if e.is_file())


def check_cache_room(cache_dir: str, rows: list[dict], cfgs: list[TubeCfg], data_dir: str,
                     cap_gb: float = CACHE_CAP_GB, floor_gb: float = DISK_FLOOR_GB) -> int:
    """Bytes still to write for these rows; raises CacheFull before anything is written if they would take the
    cache past cap_gb or the disk under floor_gb free."""
    need = sum(tube_bytes(c) for r in rows for c in cfgs if not os.path.exists(cache_path(cache_dir, r, c, data_dir)))
    have = dir_bytes(cache_dir) if os.path.isdir(cache_dir) else 0
    free = shutil.disk_usage(cache_dir if os.path.isdir(cache_dir) else os.path.dirname(os.path.abspath(cache_dir))).free
    if have + need > cap_gb * 1e9:
        raise CacheFull(f"tube cache would grow to {(have + need) / 1e9:.1f} GB, over the {cap_gb} GB cap: "
                        f"cache fewer rows / one mode, or train without --cache")
    if free - need < floor_gb * 2**30:
        raise CacheFull(f"only {(free - need) / 2**30:.1f} GiB would stay free, under the {floor_gb} GiB floor")
    return need


def store_tube(path: str, t: np.ndarray, floor_gb: float = DISK_FLOOR_GB) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    if shutil.disk_usage(os.path.dirname(path)).free - t.nbytes < floor_gb * 2**30:
        raise CacheFull(f"disk would go under {floor_gb} GiB free: tube cache stopped")
    np.save(path + ".tmp.npy", t)
    os.replace(path + ".tmp.npy", path)


def cached_tube(row: dict, data_dir: str, cfg: TubeCfg, cache_dir: str) -> np.ndarray:
    """make_tube without augmentation, kept as .npy (602 KB at 16 x 112 x 112) under cache_dir."""
    path = cache_path(cache_dir, row, cfg, data_dir)
    if os.path.exists(path):
        return np.load(path)
    t = make_tube(row, data_dir, cfg)
    store_tube(path, t)
    return t


def tubes_for(row: dict, data_dir: str, cfgs: list[TubeCfg]) -> list[np.ndarray]:
    """One decode, one tube per cfg (cfgs differ only in picture settings: mode, size, lowres, pad)."""
    c0 = cfgs[0]
    timing = lambda c: (c.frames, c.window_s, c.max_gap_s)
    assert all(timing(c) == timing(c0) for c in cfgs)
    times = slot_times(float(row["t0_s"]), float(row["t1_s"]), c0)
    boxes = tube_boxes(read_boxes(data_dir, row), times, c0)
    frames = read_frames(row["video"], times)
    return [tube_from_frames(frames, boxes, c) for c in cfgs]


def fill_one(job) -> int:
    row, data_dir, cfgs, cache_dir = job
    todo = [c for c in cfgs if not os.path.exists(cache_path(cache_dir, row, c, data_dir))]
    if todo:
        for c, t in zip(todo, tubes_for(row, data_dir, todo)):
            store_tube(cache_path(cache_dir, row, c, data_dir), t)
    return len(todo)


if __name__ == "__main__":  # fill the cache: tubes.py <cache_dir> train,val full,lowres [size] [window_s]
    import sys
    import time
    from multiprocessing import Pool

    data = os.environ.get("BEHAVIOR_DIR", r"D:\CV-Theft-Detection\datasets\behavior")
    cache, splits, modes = sys.argv[1], sys.argv[2].split(","), sys.argv[3].split(",")
    extra = {"size": int(sys.argv[4])} if len(sys.argv) > 4 else {}
    extra |= {"window_s": float(sys.argv[5])} if len(sys.argv) > 5 else {}
    cfgs = [TubeCfg(mode=m, **extra) for m in modes]
    rows = [r for s in splits for r in load_samples(data, s) if keep(r, read_boxes(data, r), cfgs[0])]
    try:
        need = check_cache_room(cache, rows, cfgs, data)
    except CacheFull as e:
        sys.exit(f"not filled: {e}")
    print(f"{len(rows)} samples, {need / 1e9:.2f} GB to write")
    t0 = time.time()
    with Pool(6) as p:
        n = sum(p.imap_unordered(fill_one, [(r, data, cfgs, cache) for r in rows], chunksize=4))
    print(f"{len(rows)} samples, {n} tubes written in {time.time() - t0:.0f} s")
