# Fine-tuning RT-DETR for pens, pencils and other small stationery

Everything runs from the backend folder with the backend venv
(`pip install -r requirements.txt -r requirements-train.txt`).

## 1. Dataset

```
data/stationery/
  train/  images + _annotations.coco.json
  valid/  images + _annotations.coco.json
```

COCO boxes (`[x, y, width, height]` in pixels). This is Roboflow's "COCO" export as-is; for
CVAT / Label Studio, rename the exported json to `_annotations.coco.json` and put it next to the images.

Rules that matter for this project:

- **Label `person` too.** The backend runs one detector for people and products. A model
  trained on stationery only stops seeing people, and then no pick / exit event can fire.
- **Use frames from the real cameras**, at the resolution the backend will receive (DVR main stream).
- **One class per product type** you need to tell apart (`pen`, `pencil`, `eraser`, `marker`, ...).
  The backend treats every non-person class as "product", so a single `stationery` class also works.
- Label every visible item, including ones in a hand and partly hidden ones. Keep some frames with no items at all.
- Put whole recording sessions in either `train` or `valid`, never neighbouring frames in both.

## 2. Check, train, export

```powershell
python training/train.py --data data/stationery --check-only   # no GPU; read this report first
python training/train.py --data data/stationery                # runs/stationery/best + last
python training/train.py --data data/stationery --resume       # continue after a stop
python scripts/download_rtdetr.py --model runs/stationery/best # -> models/rtdetr_stationery.onnx
```

The check prints, per class, how many pixels wide the items are **at the model input**.
If the median is below ~8 px the class will not train well whatever the GPU: raise `--imgsz`,
or move / zoom the camera so the shelf fills more of the frame.

The export step prints the `detector:` block to paste into `configs/site.yaml`
(model path and the `person` / `product` class numbers). No backend code changes are needed:
the detector reads the input size from the ONNX file.

`python training/smoke_test.py` runs the whole chain on a generated toy dataset in a few minutes.

## 3. Settings for the RTX 3060 Ti (8 GB)

Measured on this machine, full precision (about 7 GB of VRAM is free with the desktop running):

| model | `--imgsz` | `--batch` | VRAM | speed | |
|---|---|---|---|---|---|
| rtdetr_r18vd | 640 | 8 | 4.6 GB | 24 img/s | |
| **rtdetr_r18vd** | **960** | **4** | **4.6 GB** | **12 img/s** | **default** (with `--accum 2`) |
| rtdetr_r18vd | 1280 | 2 | 4.2 GB | 7 img/s | add `--accum 4`; for very small items |
| rtdetr_r18vd | 1280 | 4 | 7.5 GB | - | **does not fit** |
| rtdetr_r50vd | 640 | 4 | 4.0 GB | 10 img/s | |
| rtdetr_r50vd | 960 | 2 | 4.3 GB | 5 img/s | add `--accum 4` |
| rtdetr_r50vd | 960 | 4 | > 8 GB | - | **does not fit** |

Speeds are GPU-only. Loading and augmenting images in the training process (`--workers 0`, the default)
brings the default setting down to about 7 img/s, i.e. roughly 5 hours for 2,000 images x 60 epochs.

`--amp` (mixed precision) is about 25% faster and saves ~0.5 GB, but in a like-for-like 200-step test
it reached mAP50 0.84 / small-object mAP 0.49 against 0.96 / 0.76 without it, so it is off by default.

If VRAM goes above ~7 GB Windows silently uses shared memory and training crawls instead of
failing, so watch the `VRAM peak` number in the log.

If Windows reports *"The paging file is too small"* or Python dies with `MemoryError` on import,
the machine is out of commit memory: close heavy apps or enlarge the page file. On this PC that
currently also rules out `--workers 2` or more (each worker process needs ~2 GB of commit); once the
page file is fixed, `--workers 4` should remove the image-loading bottleneck.
