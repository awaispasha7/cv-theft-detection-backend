#!/usr/bin/env python3
"""
End-to-end check of the fine-tuning pipeline (a few minutes, no real data needed):

  synthetic pens/pencils/erasers/person dataset -> dataset check -> short training run on the GPU
  -> ONNX export -> the backend's own RtDetrDetector loads it on CUDA and agrees with PyTorch.

    python training/smoke_test.py              # run from the backend folder
    python training/smoke_test.py --steps 300  # longer, to watch the loss fall
"""
import argparse
import json
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).parent.parent
DATA, RUN, ONNX = ROOT / "data" / "_smoke", ROOT / "runs" / "_smoke", ROOT / "models" / "_smoke.onnx"
CATS = ["stationery-items", "person", "pen", "pencil", "eraser"]  # id 0 is an empty parent class, like Roboflow exports
W, H = 1280, 720


def make_split(folder: Path, n: int, rng: np.random.Generator):
    folder.mkdir(parents=True, exist_ok=True)
    images, anns = [], []
    for i in range(n):
        img = Image.new("RGB", (W, H), tuple(int(v) for v in rng.integers(90, 200, 3)))
        d = ImageDraw.Draw(img)
        for _ in range(8):  # background clutter
            x, y = int(rng.integers(0, W - 200)), int(rng.integers(0, H - 100))
            d.rectangle([x, y, x + int(rng.integers(60, 300)), y + int(rng.integers(20, 120))], fill=tuple(int(v) for v in rng.integers(60, 220, 3)))

        def add(cat, box):
            anns.append({"id": len(anns), "image_id": i, "category_id": CATS.index(cat), "iscrowd": 0,
                         "bbox": [box[0], box[1], box[2] - box[0], box[3] - box[1]], "area": (box[2] - box[0]) * (box[3] - box[1])})

        px, py = int(rng.integers(50, W - 250)), int(rng.integers(40, 200))
        d.rectangle([px, py + 60, px + 160, py + 460], fill=(40, 40, 90))
        d.ellipse([px + 45, py, px + 115, py + 70], fill=(224, 172, 140))
        add("person", (px, py, px + 160, py + 460))
        for cat, color in [("pen", (10, 30, 200)), ("pen", (20, 20, 20)), ("pencil", (240, 200, 20)), ("pencil", (240, 200, 20))]:
            cx, cy, length, ang, t = rng.integers(100, W - 100), rng.integers(80, H - 80), rng.integers(80, 160), rng.uniform(0, np.pi), 8
            dx, dy = np.cos(ang) * length / 2, np.sin(ang) * length / 2
            d.line([cx - dx, cy - dy, cx + dx, cy + dy], fill=color, width=t)
            add(cat, (float(cx - abs(dx) - t / 2), float(cy - abs(dy) - t / 2), float(cx + abs(dx) + t / 2), float(cy + abs(dy) + t / 2)))
        for _ in range(2):
            x, y = int(rng.integers(50, W - 80)), int(rng.integers(50, H - 60))
            d.rectangle([x, y, x + 34, y + 20], fill=(250, 250, 250), outline=(120, 120, 120))
            add("eraser", (x, y, x + 34, y + 20))
        img.save(folder / f"{i:03d}.jpg", quality=92)
        images.append({"id": i, "file_name": f"{i:03d}.jpg", "width": W, "height": H})
    (folder / "_annotations.coco.json").write_text(json.dumps(
        {"images": images, "annotations": anns, "categories": [{"id": i, "name": n} for i, n in enumerate(CATS)]}), encoding="utf-8")


def run(*cmd):
    print("\n$", " ".join(str(c) for c in cmd), flush=True)
    subprocess.run([sys.executable, *map(str, cmd)], cwd=ROOT, check=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--steps", type=int, default=60)
    ap.add_argument("--keep", action="store_true", help="keep data/_smoke, runs/_smoke and models/_smoke.onnx")
    ap.add_argument("train_args", nargs="*", help="extra train.py flags after --, e.g. -- --amp --imgsz 1280 --batch 2")
    args = ap.parse_args()

    rng = np.random.default_rng(0)
    shutil.rmtree(DATA, ignore_errors=True); shutil.rmtree(RUN, ignore_errors=True)
    make_split(DATA / "train", 48, rng)
    make_split(DATA / "valid", 12, rng)

    # GPU load while training, sampled once a second
    samples, stop = [], threading.Event()

    def sample():
        while not stop.is_set():
            o = subprocess.run(["nvidia-smi", "--query-gpu=utilization.gpu,memory.used", "--format=csv,noheader,nounits"], capture_output=True, text=True).stdout
            samples.append(tuple(int(v) for v in o.strip().split(",")))
            time.sleep(1)

    th = threading.Thread(target=sample, daemon=True); th.start()
    t0 = time.time()
    run("training/train.py", "--data", DATA, "--name", "_smoke", "--epochs", 1000, "--max-steps", args.steps,
        "--accum", 1, *args.train_args)
    stop.set(); th.join()
    util, mem = [s[0] for s in samples], [s[1] for s in samples]
    print(f"\nGPU during training ({time.time() - t0:.0f} s): utilisation avg {sum(util) / len(util):.0f}% / max {max(util)}%, "
          f"VRAM in use max {max(mem)} MiB (whole GPU, including the desktop)")
    assert max(util) > 50, "the GPU was never busy: training did not run on it"

    run("scripts/download_rtdetr.py", "--model", RUN / "last", "--out", ONNX)

    # The backend's detector must load the file on CUDA and see what PyTorch sees.
    sys.path.insert(0, str(ROOT))
    import torch
    from transformers import AutoModelForObjectDetection

    from core.types import Frame
    from core.vision.detectors.rtdetr import RtDetrDetector
    from training.train import make_transform

    info = json.loads((RUN / "last" / "train.json").read_text(encoding="utf-8"))
    pil = Image.open(DATA / "valid" / "000.jpg").convert("RGB")
    det = RtDetrDetector("", str(ONNX), conf_threshold=0.0)
    assert det._rt.session.get_providers()[0] == "CUDAExecutionProvider", "backend detector is not on the GPU"
    dets = det.detect(Frame(camera_id="smoke", frame_id=0, ts_ms=0, image=np.asarray(pil)[:, :, ::-1].copy()))
    assert len(dets) == 300 and {d.class_id for d in dets} <= set(range(len(info["classes"])))

    from torchvision import tv_tensors
    x, _ = make_transform(info["imgsz"], train=False)(pil, {"boxes": tv_tensors.BoundingBoxes(torch.zeros(0, 4), format="XYWH", canvas_size=(H, W)), "labels": torch.zeros(0, dtype=torch.long)})
    with torch.no_grad():
        ref = AutoModelForObjectDetection.from_pretrained(RUN / "last").eval()(pixel_values=x[None]).logits[0].sigmoid().max(-1).values
    diff = abs(float(ref.max()) - max(d.score for d in dets))
    print(f"backend (ONNX, CUDA) vs PyTorch on a validation image: top score differs by {diff:.4f}")
    assert diff < 0.03, "backend preprocessing/decoding no longer matches training"

    print("\nmetrics after the short run:", {k: v for k, v in info.items() if k in ("train_loss", "mAP50", "mAP", "mAP_small", "per_class_mAP")})
    print("SMOKE TEST PASSED" + ("" if args.keep else " (temporary files removed)"))
    if not args.keep:
        del det
        shutil.rmtree(DATA, ignore_errors=True); shutil.rmtree(RUN, ignore_errors=True)
        for f in (ONNX, Path(str(ONNX) + ".data")):
            f.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
