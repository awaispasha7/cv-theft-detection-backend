"""Fine-tune a Kinetics-400 video model on person tubes: pickup / putback / handover / pay / normal.

  python -I training/behavior/train.py --model r2plus1d_18 --mode lowres --out runs/behavior/r21d_lowres
  --max-steps 300 (smoke run), --resume <out>/last.pt, --cache <dir> (pre-cut tubes: flip is the only augmentation),
  --test --resume <ckpt>: one evaluation on the test split, no training (pass it only for the final frozen run;
  refused a second time: <ckpt dir>/test_done.json). With --resume, model / mode / size / window come from the
  checkpoint and a different value on the command line is refused.
"""
from __future__ import annotations

import argparse
import json
import hashlib
import math
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if ROOT not in sys.path:  # also under `python -I`, which leaves the script folder off sys.path
    sys.path.insert(0, ROOT)
from training.behavior import tubes as T  # noqa: E402

DATA = r"D:\CV-Theft-Detection\datasets\behavior"
MODELS = ("s3d", "r2plus1d_18")
MEAN = (0.43216, 0.394666, 0.37645)  # torchvision's Kinetics-400 video weights (both models)
STD = (0.22803, 0.22145, 0.216989)
MIN_H = 60  # behavior.min_person_h: the pipeline ignores smaller people (in the 240-line picture)
SETTINGS = {"model": None, "mode": None, "size": 112, "window_s": 2.0}  # what a checkpoint fixes (default)


class NativeBN3d(nn.BatchNorm3d):
    # ponytail: cuDNN's BatchNorm3d kernels took 87 % of an R(2+1)D training step here (torch 2.14 cu126, fp16 and
    # fp32 alike); PyTorch's own kernel is 7x faster. Drop this class when a cuDNN update fixes it.
    def forward(self, x):
        with torch.backends.cudnn.flags(enabled=False):
            return super().forward(x)


def build_model(name: str, num_classes: int = len(T.CLASSES), pretrained: bool = True) -> nn.Module:
    from torchvision.models import video as V

    m = _build(V, name, num_classes, pretrained)
    for mod in m.modules():
        if type(mod) is nn.BatchNorm3d:
            mod.__class__ = NativeBN3d  # same parameters and buffers, so checkpoints stay plain torchvision
    return m


def _build(V, name, num_classes, pretrained):
    if name == "s3d":
        m = V.s3d(weights=V.S3D_Weights.KINETICS400_V1 if pretrained else None)
        m.avgpool = nn.AdaptiveAvgPool3d(1)  # torchvision's fixed (2, 7, 7) pool only fits 224 px input
        m.classifier[-1] = nn.Conv3d(1024, num_classes, 1)
    elif name == "r2plus1d_18":
        m = V.r2plus1d_18(weights=V.R2Plus1D_18_Weights.KINETICS400_V1 if pretrained else None)
        m.fc = nn.Linear(m.fc.in_features, num_classes)
    else:
        raise ValueError(f"model {name!r} not in {MODELS}")
    return m


def embed(name: str, m: nn.Module, x: torch.Tensor) -> torch.Tensor:
    """Pooled backbone features (S3D 1024, R(2+1)D-18 512), for the frozen-feature check."""
    if name == "s3d":
        return m.avgpool(m.features(x)).flatten(1)
    return m.avgpool(m.layer4(m.layer3(m.layer2(m.layer1(m.stem(x)))))).flatten(1)


def prep(x: torch.Tensor) -> torch.Tensor:
    """uint8 B x T x H x W x 3 -> normalised float B x 3 x T x H x W."""
    x = x.permute(0, 4, 1, 2, 3).float().div_(255)
    mean, std = (torch.tensor(v, device=x.device).view(1, 3, 1, 1, 1) for v in (MEAN, STD))
    return (x - mean) / std


def lowres_h(row: dict) -> float:
    return float(row["med_h_px"]) * T.LOWRES


def usable_rows(data: str, split: str, cfg: T.TubeCfg) -> tuple[list[dict], int]:
    rows = T.load_samples(data, split)
    kept = [r for r in rows if T.keep(r, T.read_boxes(data, r), cfg)]
    return kept, len(rows) - len(kept)


class TubeSet(Dataset):
    def __init__(self, rows, data, cfg, augment=False, lowres_range=None, cache=None, seed=0):
        self.rows, self.data, self.cfg, self.augment = rows, data, cfg, augment
        self.lowres_range, self.cache, self.seed = lowres_range, cache, seed

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, k):
        epoch, i = divmod(k, len(self.rows))  # EpochShuffle passes the epoch inside the index
        r = self.rows[i]
        rng = np.random.default_rng((self.seed, epoch, i)) if self.augment else None
        if self.cache:
            t = T.cached_tube(r, self.data, self.cfg, self.cache)
            if rng is not None and rng.random() < 0.5:
                t = np.ascontiguousarray(t[:, :, ::-1])
        else:
            t = T.make_tube(r, self.data, self.cfg, rng, self.lowres_range)
        return torch.from_numpy(t), T.CLASSES.index(r["label"])


class EpochShuffle(torch.utils.data.Sampler):
    """Seeded shuffle per epoch, yielding epoch * n + i: persistent workers (no ~25 s restart per epoch on
    Windows) still see the epoch, so augmentation stays deterministic per (seed, epoch, sample)."""

    def __init__(self, n: int, seed: int):
        self.n, self.seed, self.epoch = n, seed, 0

    def __len__(self):
        return self.n

    def __iter__(self):
        g = torch.Generator().manual_seed(self.seed * 1000 + self.epoch)
        return iter((torch.randperm(self.n, generator=g) + self.epoch * self.n).tolist())


def metrics(y: np.ndarray, p: np.ndarray) -> dict:
    """Per-class recall / precision, macro-F1 over the classes in y or p (a wrongly predicted absent class
    counts as F1 0), confusion (rows = truth)."""
    k = len(T.CLASSES)
    cm = np.zeros((k, k), np.int64)
    np.add.at(cm, (np.asarray(y, int), np.asarray(p, int)), 1)
    tp, sup, npred = np.diag(cm), cm.sum(1), cm.sum(0)
    rec, prec = tp / np.maximum(sup, 1), tp / np.maximum(npred, 1)
    f1 = 2 * prec * rec / np.maximum(prec + rec, 1e-12)
    named = lambda v: {c: round(float(x), 4) for c, x in zip(T.CLASSES, v)}
    seen = (sup > 0) | (npred > 0)
    return {"n": int(sup.sum()), "macro_f1": round(float(f1[seen].mean()), 4) if seen.any() else 0.0,
            "recall": named(rec), "precision": named(prec), "support": dict(zip(T.CLASSES, sup.tolist())),
            "confusion": cm.tolist()}


def report(rows: list[dict], y: np.ndarray, p: np.ndarray) -> dict:
    """all samples, people >= 60 px in the 240-line picture (what the pipeline acts on), and height buckets."""
    h = np.array([lowres_h(r) for r in rows])
    out = {"all": metrics(y, p), "h>=60": metrics(y[h >= MIN_H], p[h >= MIN_H])}
    for lo, hi in ((0, 40), (40, 60), (60, 100), (100, 1e9)):
        m = (h >= lo) & (h < hi)
        out[f"h{lo}-{hi if hi < 1e9 else 'up'}"] = metrics(y[m], p[m])
    return out


@torch.no_grad()
def predict(model, loader, dev) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    ys, ps = [], []
    for x, y in loader:
        with torch.autocast(dev.type, torch.float16, enabled=dev.type == "cuda"):
            ps.append(model(prep(x.to(dev, non_blocking=True))).argmax(1).cpu())
        ys.append(torch.as_tensor(y))
    return torch.cat(ys).numpy(), torch.cat(ps).numpy()


def run_epoch(model, batches, crit, opt, sched, scaler, dev, accum=1, step=0, max_steps=None, deadline=None, log=None):
    """One pass over `batches` (any iterable of (uint8 tubes, labels)); returns the optimiser step count."""
    model.train()
    t0, clips, wait, tw = time.perf_counter(), 0, 0.0, time.perf_counter()
    for i, (x, y) in enumerate(batches):
        wait += time.perf_counter() - tw
        x, y = x.to(dev, non_blocking=True), torch.as_tensor(y).to(dev)
        with torch.autocast(dev.type, torch.float16, enabled=dev.type == "cuda"):
            loss = crit(model(prep(x)), y) / accum
        scaler.scale(loss).backward()
        clips += len(y)
        if (i + 1) % accum == 0:
            scaler.step(opt)
            scaler.update()
            opt.zero_grad(set_to_none=True)
            sched.step()
            step += 1
            if log and step % 10 == 0:
                dt = time.perf_counter() - t0
                log({"step": step, "epoch_s": round(dt, 2), "loss": round(loss.item() * accum, 4), "lr": sched.get_last_lr()[0],
                     "clips_per_s": round(clips / dt, 2), "data_wait_share": round(wait / dt, 3),
                     "vram_reserved_mb": torch.cuda.max_memory_reserved() // 2**20 if dev.type == "cuda" else 0})
            if (max_steps and step >= max_steps) or (deadline and time.time() > deadline):
                break
        tw = time.perf_counter()
    return step


def settle(a, ck) -> None:
    """Fill model / mode / size / window_s: from the checkpoint when resuming (a different CLI value is an
    error, so a test pass cannot silently run other settings), else from the CLI or the defaults."""
    if a.test and not ck:
        raise ValueError("--test needs --resume <checkpoint>")
    for k, default in SETTINGS.items():
        v = getattr(a, k)
        if ck:
            if v is not None and v != ck["args"][k]:
                raise ValueError(f"--{k.replace('_', '-')} {v} differs from the checkpoint's {ck['args'][k]}")
            v = ck["args"][k]
        elif v is None:
            if default is None:
                raise ValueError(f"--{k} is required without --resume")
            v = default
        setattr(a, k, v)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=MODELS)
    ap.add_argument("--mode", choices=("full", "lowres"))
    ap.add_argument("--data", default=DATA)
    ap.add_argument("--out", default="runs/behavior/run")
    ap.add_argument("--size", type=int)
    ap.add_argument("--window-s", type=float, choices=T.ALLOWED_WINDOWS_S)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--accum", type=int, default=1)
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--wd", type=float, default=0.05)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--max-steps", type=int, default=None)
    ap.add_argument("--max-minutes", type=float, default=None)
    ap.add_argument("--lowres-jitter", action="store_true", help="train lowres at a random scale in 0.35-0.6")
    ap.add_argument("--cache", default=None, help="tube cache dir (fixed tubes: flip is the only augmentation; not with --lowres-jitter)")
    ap.add_argument("--resume", default=None)
    ap.add_argument("--test", action="store_true", help="evaluate --resume on the TEST split once, no training")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)
    if a.cache and a.lowres_jitter:
        ap.error("--lowres-jitter needs the uncached path: the cache holds one scale per tube; drop --cache or --lowres-jitter")

    ck = torch.load(a.resume, map_location="cpu", weights_only=False) if a.resume else None
    try:
        settle(a, ck)
    except ValueError as e:
        ap.error(str(e))
    done = os.path.join(os.path.dirname(os.path.abspath(a.resume)), "test_done.json") if a.test else None
    if a.test and os.path.exists(done):
        ap.error(f"the test pass for this checkpoint was already run: {done}")
    torch.manual_seed(a.seed)
    torch.backends.cudnn.benchmark = False  # True: +13 % speed but ~2 GB more VRAM in its algorithm search
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = T.TubeCfg(mode=a.mode, size=a.size, window_s=a.window_s)
    os.makedirs(a.out, exist_ok=True)
    logf = open(os.path.join(a.out, "log.jsonl"), "a")

    def log(d):
        print(json.dumps(d), flush=True)
        logf.write(json.dumps(d) + "\n")
        logf.flush()

    model = build_model(a.model, pretrained=a.resume is None).to(dev)
    if ck:
        model.load_state_dict(ck["model"])
    ev_split = "test" if a.test else "val"
    ev_rows, ev_skip = usable_rows(a.data, ev_split, cfg)
    tr_rows, tr_skip = usable_rows(a.data, "train", cfg) if not a.test else ([], 0)
    if a.cache:
        try:
            T.check_cache_room(a.cache, tr_rows + ev_rows, [cfg], a.data)
        except T.CacheFull as e:
            ap.error(str(e))
    # no worker processes for evaluation: each one commits ~1.2 GB (torch DLLs), and Windows ran out of commit
    # (WinError 1455) with 6 train + 6 eval workers; from the cache the main process reads val in a few seconds
    ev_loader = DataLoader(TubeSet(ev_rows, a.data, cfg, cache=a.cache), a.batch, pin_memory=dev.type == "cuda")
    if a.test:
        with open(a.resume, "rb") as f:
            ck_sha = hashlib.sha256(f.read()).hexdigest()
        res = {"split": "test", "skipped": ev_skip, "checkpoint": a.resume, "checkpoint_sha256": ck_sha,
               "settings": {k: getattr(a, k) for k in SETTINGS}, **report(ev_rows, *predict(model, ev_loader, dev))}
        log(res)
        with open(done, "w") as f:
            json.dump(res, f)
        return

    counts = np.bincount([T.CLASSES.index(r["label"]) for r in tr_rows], minlength=len(T.CLASSES))
    weights = torch.tensor(counts.sum() / (len(counts) * np.maximum(counts, 1)), dtype=torch.float32, device=dev)
    crit = nn.CrossEntropyLoss(weight=weights)  # class-balanced loss: normal is ~half the samples, pay ~1 %
    ds = TubeSet(tr_rows, a.data, cfg, augment=True, lowres_range=(0.35, 0.6) if a.lowres_jitter else None,
                 cache=a.cache, seed=a.seed)
    per_epoch = len(ds) // (a.batch * a.accum)
    total = min(a.max_steps or 10**9, a.epochs * per_epoch)
    warm = max(1, min(100, total // 20))
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.wd)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(s, total) / total)))
    scaler = torch.amp.GradScaler(enabled=dev.type == "cuda")
    epoch, step, best = 0, 0, -1.0
    if ck:
        opt.load_state_dict(ck["opt"])
        sched.load_state_dict(ck["sched"])
        scaler.load_state_dict(ck["scaler"])
        epoch, step, best = ck["epoch"] + 1, ck["step"], ck.get("best", -1.0)
    log({"args": vars(a), "train": len(tr_rows), "train_skipped": tr_skip, ev_split: len(ev_rows),
         f"{ev_split}_skipped": ev_skip, "class_counts": dict(zip(T.CLASSES, counts.tolist())),
         "class_weights": [round(w, 3) for w in weights.tolist()], "total_steps": total})
    deadline = time.time() + a.max_minutes * 60 if a.max_minutes else None
    sampler = EpochShuffle(len(ds), a.seed)
    loader = DataLoader(ds, a.batch, sampler=sampler, num_workers=a.workers, drop_last=True,
                        pin_memory=dev.type == "cuda", persistent_workers=a.workers > 0)
    while epoch < a.epochs and step < total and not (deadline and time.time() > deadline):
        sampler.epoch = epoch
        t_ep = time.perf_counter()
        step = run_epoch(model, loader, crit, opt, sched, scaler, dev, a.accum, step, total, deadline, log)
        t_ev = time.perf_counter()
        rep = report(ev_rows, *predict(model, ev_loader, dev))
        log({"epoch": epoch, "train_s": round(t_ev - t_ep, 1), "eval_s": round(time.perf_counter() - t_ev, 1)})
        best = max(best, rep["h>=60"]["macro_f1"])
        state = {"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                 "scaler": scaler.state_dict(), "epoch": epoch, "step": step, "best": best, "args": vars(a),
                 "classes": T.CLASSES, ev_split: rep}
        torch.save(state, os.path.join(a.out, "last.pt"))
        if rep["h>=60"]["macro_f1"] >= best:  # chosen on people >= 60 px (what the pipeline acts on)
            torch.save(state, os.path.join(a.out, "best.pt"))
        log({"epoch": epoch, "step": step, ev_split: {k: v for k, v in rep.items() if k in ("all", "h>=60")}})
        epoch += 1


if __name__ == "__main__":
    main()
