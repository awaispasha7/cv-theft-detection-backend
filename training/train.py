#!/usr/bin/env python3
"""
Fine-tune RT-DETR (Hugging Face weights, Apache-2.0) on a COCO-format dataset.

Dataset layout (Roboflow "COCO" export; rename a CVAT / Label Studio COCO export to match):
    data/stationery/train/_annotations.coco.json   + the images next to it
    data/stationery/valid/_annotations.coco.json   + the images next to it

    python training/train.py --data data/stationery --check-only   # dataset report only, no GPU
    python training/train.py --data data/stationery                # train
    python training/train.py --data data/stationery --resume       # continue after a stop

Writes runs/<name>/best (highest mAP50 on valid) and runs/<name>/last.
Export for the backend with:  python scripts/download_rtdetr.py --model runs/<name>/best
"""
from __future__ import annotations

import argparse
import json
import statistics
import time
from collections import Counter, defaultdict
from pathlib import Path

import torch
from PIL import Image
from torchvision import tv_tensors
from torchvision.transforms import v2

ANN = "_annotations.coco.json"
TINY_PX = 8  # boxes thinner than this at the model input are mostly unlearnable


def check_split(split_dir: Path, imgsz: int) -> Counter:
    """Print a report for one split, raise on broken data, return boxes per category id."""
    coco = json.loads((split_dir / ANN).read_text(encoding="utf-8"))
    names = {c["id"]: c["name"] for c in coco["categories"]}
    images = {i["id"]: i for i in coco["images"]}
    missing = [i["file_name"] for i in images.values() if not (split_dir / i["file_name"]).exists()]
    bad, per_class, short, labelled = [], Counter(), defaultdict(list), set()
    for a in coco["annotations"]:
        im, (x, y, w, h) = images.get(a["image_id"]), a["bbox"]
        if im is None or a["category_id"] not in names:
            bad.append(f"annotation {a['id']}: unknown image or category")
        elif w <= 0 or h <= 0 or x < -1 or y < -1 or x + w > im["width"] + 1 or y + h > im["height"] + 1:
            bad.append(f"annotation {a['id']} on {im['file_name']}: box {a['bbox']} outside {im['width']}x{im['height']}")
        else:
            per_class[a["category_id"]] += 1
            # the backend stretches the full frame to imgsz x imgsz, so that is the size the model sees
            short[a["category_id"]].append(min(w * imgsz / im["width"], h * imgsz / im["height"]))
            labelled.add(a["image_id"])

    sizes = Counter(f"{i['width']}x{i['height']}" for i in images.values()).most_common(3)
    print(f"\n[{split_dir.name}] {len(images)} images ({len(images) - len(labelled)} without boxes), sizes: {sizes}")
    print(f"  {'class':<20}{'boxes':>8}{'median short side @' + str(imgsz):>26}{'< ' + str(TINY_PX) + ' px':>10}")
    for cid in sorted(per_class):
        s = short[cid]
        tiny = 100 * sum(v < TINY_PX for v in s) / len(s)
        flag = "   <-- too small: raise --imgsz or move/zoom the camera" if tiny > 50 else ""
        print(f"  {names[cid]:<20}{per_class[cid]:>8}{statistics.median(s):>23.1f} px{tiny:>9.0f}%{flag}")
    if missing or bad:
        raise SystemExit(f"\n{len(missing)} missing image files, {len(bad)} bad annotations, e.g.:\n  " + "\n  ".join((missing + bad)[:10]))
    return per_class


class CocoDet(torch.utils.data.Dataset):
    def __init__(self, split_dir: Path, cat_ids: list[int], transform):
        self.dir, self.transform = split_dir, transform
        coco = json.loads((split_dir / ANN).read_text(encoding="utf-8"))
        self.images = coco["images"]
        self.label = {cid: i for i, cid in enumerate(cat_ids)}
        self.anns = defaultdict(list)
        for a in coco["annotations"]:
            if a["category_id"] in self.label and not a.get("iscrowd"):
                self.anns[a["image_id"]].append(a)

    def __len__(self):
        return len(self.images)

    def __getitem__(self, i):
        info = self.images[i]
        img = Image.open(self.dir / info["file_name"]).convert("RGB")
        anns = self.anns[info["id"]]
        boxes = torch.tensor([a["bbox"] for a in anns], dtype=torch.float32).reshape(-1, 4)
        target = {
            "boxes": tv_tensors.BoundingBoxes(boxes, format="XYWH", canvas_size=img.size[::-1]),
            "labels": torch.tensor([self.label[a["category_id"]] for a in anns], dtype=torch.long),
        }
        return self.transform(img, target)


def make_transform(imgsz: int, train: bool):
    # No zoom-out / mosaic: they shrink objects that are already only a few pixels wide.
    # RandomIoUCrop zooms IN (up to 2x), which is the useful direction for small items.
    aug = [v2.RandomPhotometricDistort(p=0.5), v2.RandomIoUCrop(min_scale=0.5), v2.RandomHorizontalFlip()] if train else []
    return v2.Compose([
        v2.ToImage(),
        *aug,
        # plain bilinear stretch without antialiasing = cv2.INTER_LINEAR in core/vision/detectors/rtdetr.py
        v2.Resize((imgsz, imgsz), antialias=False),
        v2.SanitizeBoundingBoxes(min_size=1),
        v2.ConvertBoundingBoxFormat("CXCYWH"),
        v2.ToDtype(torch.float32, scale=True),  # 0..1 and no mean/std, same as the backend and the pretrained weights
    ])


def collate(batch):
    imgs, targets = zip(*batch)
    h, w = imgs[0].shape[-2:]
    scale = torch.tensor([w, h, w, h])
    labels = [{"class_labels": t["labels"], "boxes": t["boxes"].as_subclass(torch.Tensor) / scale} for t in targets]
    return torch.stack([i.as_subclass(torch.Tensor) for i in imgs]), labels


@torch.no_grad()
def evaluate(model, loader, dev, imgsz: int, names: list[str]) -> dict:
    from torchmetrics.detection import MeanAveragePrecision

    metric = MeanAveragePrecision(box_format="cxcywh", class_metrics=True)
    model.eval()
    for x, labels in loader:
        out = model(pixel_values=x.to(dev))
        scores, cls = out.logits.sigmoid().max(-1)  # same decoding as the backend detector
        metric.update(
            [{"boxes": b * imgsz, "scores": s, "labels": c} for b, s, c in zip(out.pred_boxes, scores, cls)],
            [{"boxes": t["boxes"].to(dev) * imgsz, "labels": t["class_labels"].to(dev)} for t in labels],
        )
    r = metric.compute()
    per_class = dict(zip((names[int(c)] for c in r["classes"].reshape(-1)), (round(float(v), 3) for v in r["map_per_class"].reshape(-1))))
    return {"mAP50": round(float(r["map_50"]), 4), "mAP": round(float(r["map"]), 4),
            "mAP_small": round(float(r["map_small"]), 4), "per_class_mAP": per_class}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--name", default="stationery")
    # Defaults are what was measured to fit the RTX 3060 Ti (8 GB); see training/README.md.
    p.add_argument("--model", default="PekingU/rtdetr_r18vd", help="any RT-DETR / RT-DETRv2 checkpoint on the Hub, or a local dir")
    p.add_argument("--imgsz", type=int, default=960, help="square model input, multiple of 32; bigger = small items visible, slower")
    p.add_argument("--batch", type=int, default=4)
    p.add_argument("--accum", type=int, default=2, help="gradient accumulation; effective batch = batch * accum")
    p.add_argument("--epochs", type=int, default=60)
    p.add_argument("--lr", type=float, default=1e-4, help="backbone uses lr/10")
    p.add_argument("--workers", type=int, default=0, help="image-loading processes; each needs ~2 GB of Windows commit memory "
                   "(WinError 1455 'paging file is too small' means there is not enough)")
    p.add_argument("--amp", action="store_true", help="mixed precision: ~25%% faster and ~0.5 GB less VRAM, but it learned "
                   "small objects more slowly in testing, so it is off by default")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--check-only", action="store_true")
    p.add_argument("--max-steps", type=int, default=0, help="stop early (smoke tests)")
    args = p.parse_args()
    assert args.imgsz % 32 == 0, "--imgsz must be a multiple of 32"

    counts = check_split(args.data / "train", args.imgsz)
    check_split(args.data / "valid", args.imgsz)
    coco = json.loads((args.data / "train" / ANN).read_text(encoding="utf-8"))
    cat_ids = sorted(counts)  # only categories that actually have boxes (drops Roboflow's empty parent class)
    names = [next(c["name"] for c in coco["categories"] if c["id"] == cid) for cid in cat_ids]
    print(f"\nclasses (model index order): {dict(enumerate(names))}")
    if "person" not in names:
        print("WARNING: no 'person' class. The backend uses ONE detector for people and products, so a model "
              "trained without person boxes will stop detecting people and no pick/exit events can fire.")
    if args.check_only:
        return

    from transformers import AutoModelForObjectDetection, get_cosine_schedule_with_warmup

    assert torch.cuda.is_available(), "CUDA not available: this would train on CPU"
    dev = torch.device("cuda")
    out = Path("runs") / args.name
    (out / "last").mkdir(parents=True, exist_ok=True)

    loader_kw = dict(batch_size=args.batch, collate_fn=collate, pin_memory=True)
    train_dl = torch.utils.data.DataLoader(CocoDet(args.data / "train", cat_ids, make_transform(args.imgsz, True)),
                                           shuffle=True, drop_last=True, num_workers=args.workers,
                                           persistent_workers=args.workers > 0, **loader_kw)
    valid_dl = torch.utils.data.DataLoader(CocoDet(args.data / "valid", cat_ids, make_transform(args.imgsz, False)), **loader_kw)

    model = AutoModelForObjectDetection.from_pretrained(
        out / "last" if args.resume else args.model,
        id2label=dict(enumerate(names)), label2id={n: i for i, n in enumerate(names)},
        ignore_mismatched_sizes=True,  # new class head; everything else starts from the COCO weights
    ).to(dev)
    decay = [{"params": [q for n, q in model.named_parameters() if "backbone" in n], "lr": args.lr / 10},
             {"params": [q for n, q in model.named_parameters() if "backbone" not in n]}]
    opt = torch.optim.AdamW(decay, lr=args.lr, weight_decay=1e-4)
    total = -(-len(train_dl) // args.accum) * args.epochs
    sched = get_cosine_schedule_with_warmup(opt, min(300, total // 10), total)
    scaler = torch.amp.GradScaler("cuda", enabled=args.amp)
    start, best = 0, -1.0
    if args.resume:
        st = torch.load(out / "last" / "state.pt", weights_only=True)
        opt.load_state_dict(st["opt"]); sched.load_state_dict(st["sched"]); scaler.load_state_dict(st["scaler"])
        start, best = st["epoch"] + 1, st["best"]
        print(f"resuming at epoch {start + 1}, best mAP50 so far {best:.4f}")

    # ponytail: no EMA of the weights; add torch.optim.swa_utils.AveragedModel if valid mAP jumps around between epochs.
    step = 0
    for epoch in range(start, args.epochs):
        model.train()
        t0, seen, running = time.time(), 0, 0.0
        for i, (x, labels) in enumerate(train_dl):
            x = x.to(dev, non_blocking=True)
            labels = [{k: v.to(dev) for k, v in t.items()} for t in labels]
            with torch.autocast("cuda", dtype=torch.float16, enabled=args.amp):
                loss = model(pixel_values=x, labels=labels).loss
            if not torch.isfinite(loss):
                raise SystemExit("loss became NaN/inf; retry without --amp or with a lower --lr")
            scaler.scale(loss / args.accum).backward()
            if (i + 1) % args.accum == 0 or i + 1 == len(train_dl):
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 0.1)  # RT-DETR's own setting
                scaler.step(opt); scaler.update(); opt.zero_grad(set_to_none=True); sched.step()
            step, seen, running = step + 1, seen + len(x), running + loss.item()
            if step % 20 == 0 or step == args.max_steps:
                print(f"epoch {epoch + 1}/{args.epochs} step {i + 1}/{len(train_dl)}  loss {running / (i + 1):.3f}  "
                      f"lr {sched.get_last_lr()[-1]:.1e}  {seen / (time.time() - t0):.1f} img/s  "
                      f"VRAM peak {torch.cuda.max_memory_reserved() / 2**30:.1f} GB", flush=True)
            if step == args.max_steps:
                break

        metrics = {"epoch": epoch + 1, "train_loss": round(running / (i + 1), 4), **evaluate(model, valid_dl, dev, args.imgsz, names)}
        print(json.dumps(metrics), flush=True)
        with open(out / "log.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps(metrics) + "\n")
        is_best = metrics["mAP50"] > best
        best = max(best, metrics["mAP50"])
        for d in ["last"] + (["best"] if is_best else []):
            model.save_pretrained(out / d)
            (out / d / "train.json").write_text(json.dumps({"imgsz": args.imgsz, "classes": names, **metrics}, indent=1), encoding="utf-8")
        torch.save({"opt": opt.state_dict(), "sched": sched.state_dict(), "scaler": scaler.state_dict(), "epoch": epoch, "best": best},
                   out / "last" / "state.pt")
        if step == args.max_steps:
            break
    print(f"done. best mAP50 {best:.4f} -> {out / 'best'}")


if __name__ == "__main__":  # required on Windows for DataLoader workers
    main()
