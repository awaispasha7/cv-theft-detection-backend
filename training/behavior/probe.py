"""Frozen-feature feasibility check: Kinetics-400 backbone features of person tubes + a linear head (no fine-tune).

  python -I training/behavior/probe.py extract --split train --max 3000 --window-s 2
  python -I training/behavior/probe.py extract --split val --window-s 2
  python -I training/behavior/probe.py fit --window-s 2   # heads on train, L2 chosen on VAL
  python -I training/behavior/probe.py freeze             # choice on VAL over every fitted window -> frozen.json
  python -I training/behavior/probe.py test               # ONE pass of the frozen choice on the test split
Nets are "model@size" (default s3d@112, s3d@160, r2plus1d_18@112); one decode per sample serves all of them.
Numbers from this are feasibility numbers (frozen backbone; MEVA, not a shop), never product accuracy.
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import json
import os
import random
import sys
from multiprocessing import Pool

import numpy as np
import torch
import torch.nn as nn

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if ROOT not in sys.path:  # also under `python -I`
    sys.path.insert(0, ROOT)
from training.behavior import train as TR  # noqa: E402
from training.behavior import tubes as T  # noqa: E402

MODES = ("full", "lowres")
NETS = "s3d@112,s3d@160,r2plus1d_18@112"
WDS = (1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0)  # L2 on the head, chosen per net x mode on VAL
OUT = os.path.join(ROOT, ".superpowers", "sdd", "ROUND8", "p")
CODE = [os.path.join(ROOT, "training", "behavior", f) for f in ("tubes.py", "train.py", "probe.py", "build_index.py")]


def pick_train(rows: list[dict], n: int, seed: int = 0) -> list[dict]:
    """Up to n rows, as class-balanced as the counts allow (small classes whole), deterministic."""
    by = {c: sorted((r for r in rows if r["label"] == c), key=lambda r: r["sample_id"]) for c in T.CLASSES}
    out, left = [], n
    for i, c in enumerate(sorted(T.CLASSES, key=lambda c: len(by[c]))):
        k = min(len(by[c]), left // (len(T.CLASSES) - i))
        out += random.Random(seed).sample(by[c], k)
        left -= k
    return sorted(out, key=lambda r: r["sample_id"])


def _tubes(job):
    row, data, cfgs = job
    return T.tubes_for(row, data, cfgs)


@torch.no_grad()
def extract(rows, data, nets: list[str], window_s: float, workers=4) -> dict:
    """{"model@size|mode": features}; each sample decoded once for every size x mode."""
    sizes = sorted({int(n.split("@")[1]) for n in nets})
    cfgs = [T.TubeCfg(mode=m, size=s, window_s=window_s) for s in sizes for m in MODES]
    models = {n: TR.build_model(n.split("@")[0]).cuda().eval() for n in nets}
    feats = {f"{n}|{m}": [] for n in nets for m in MODES}
    buf = []

    def flush():
        for i, c in enumerate(cfgs):
            x = TR.prep(torch.from_numpy(np.stack([b[i] for b in buf])).cuda())
            with torch.autocast("cuda", torch.float16):
                for n, net in models.items():
                    if int(n.split("@")[1]) == c.size:
                        feats[f"{n}|{c.mode}"].append(TR.embed(n.split("@")[0], net, x).float().cpu().numpy())
        buf.clear()

    with Pool(workers) as p:
        for tb in p.imap(_tubes, [(r, data, cfgs) for r in rows], chunksize=2):
            buf.append(tb)
            if len(buf) == 32:
                flush()
    if buf:
        flush()
    return {k: np.concatenate(v) for k, v in feats.items()}


def fit_head(x: np.ndarray, y: np.ndarray, wd: float, iters: int = 300) -> dict:
    """Class-weighted logistic regression on standardised features (full-batch L-BFGS, deterministic)."""
    torch.manual_seed(0)
    k = len(T.CLASSES)
    mu, sd = x.mean(0), x.std(0) + 1e-6
    xt, yt = torch.tensor((x - mu) / sd, dtype=torch.float32), torch.tensor(y)
    cnt = np.bincount(y, minlength=k)
    crit = nn.CrossEntropyLoss(weight=torch.tensor(cnt.sum() / (k * np.maximum(cnt, 1)), dtype=torch.float32))
    lin = nn.Linear(x.shape[1], k)
    opt = torch.optim.LBFGS(lin.parameters(), lr=1, max_iter=iters, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        loss = crit(lin(xt), yt) + wd * lin.weight.pow(2).sum()
        loss.backward()
        return loss

    opt.step(closure)
    return {"mu": mu, "sd": sd, "W": lin.weight.detach().numpy(), "b": lin.bias.detach().numpy()}


def predict(head: dict, x: np.ndarray) -> np.ndarray:
    return (((x - head["mu"]) / head["sd"]) @ head["W"].T + head["b"]).argmax(1)


def sha256(path: str) -> str:
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def code_sha() -> dict:
    return {os.path.basename(p): sha256(p) for p in CODE}


def choose(results: dict) -> tuple[str, str, str]:
    """results {tag: {"net|mode": {"val": report}}} -> (tag, net, best mode on val). The net whose LOWRES head is
    best on VAL for people >= 60 px in the 240-line picture (the pipeline's range), over every tag."""
    score = lambda tag, key: results[tag][key]["val"]["h>=60"]["macro_f1"]
    tag, key = max(((t, k) for t in results for k in results[t] if k.endswith("|lowres")), key=lambda tk: score(*tk))
    net = key.split("|")[0]
    return tag, net, max(MODES, key=lambda m: score(tag, f"{net}|{m}"))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("extract", "fit", "freeze", "test"))
    ap.add_argument("--data", default=TR.DATA)
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--split", choices=("train", "val"), default="train")
    ap.add_argument("--max", type=int, default=3000)
    ap.add_argument("--nets", default=NETS)
    ap.add_argument("--window-s", type=float, choices=T.ALLOWED_WINDOWS_S, default=2.0)
    ap.add_argument("--workers", type=int, default=4)  # each worker commits ~1.2 GB (torch import)
    a = ap.parse_args(argv)
    index_sha = sha256(os.path.join(a.data, "samples.csv"))
    frozen_path, done = os.path.join(a.out, "frozen.json"), os.path.join(a.out, "probe_test.json")
    feat = lambda split, w: os.path.join(a.out, f"feats_{split}_{w}s.npz")
    kept = lambda rows, w: [r for r in rows if T.keep(r, T.read_boxes(a.data, r), T.TubeCfg(window_s=w))]

    if a.cmd == "extract":
        rows = T.load_samples(a.data, a.split)
        picked = pick_train(rows, a.max) if a.split == "train" else rows
        k = kept(picked, a.window_s)
        f = extract(k, a.data, a.nets.split(","), a.window_s, a.workers)
        np.savez(feat(a.split, a.window_s), sample_id=[r["sample_id"] for r in k], index_sha=index_sha,
                 y=[T.CLASSES.index(r["label"]) for r in k], h=[TR.lowres_h(r) for r in k], **f)
        print(json.dumps({"split": a.split, "window_s": a.window_s, "rows_in_split": len(rows), "picked": len(picked),
                          "kept": len(k), "skipped_by_box_rule": len(picked) - len(k), "index_sha256": index_sha}))
        return

    if a.cmd == "fit":
        tr, va = np.load(feat("train", a.window_s)), np.load(feat("val", a.window_s))
        assert str(tr["index_sha"]) == str(va["index_sha"]) == index_sha, "features from another index"
        rows_va = [{"med_h_px": h / T.LOWRES} for h in va["h"]]
        res, heads = {}, {}
        for key in [k for k in tr.files if "|" in k]:
            best = None
            for wd in WDS:
                head = fit_head(tr[key], tr["y"], wd)
                rep = TR.report(rows_va, va["y"], predict(head, va[key]))
                print(json.dumps({"probe": key, "window_s": a.window_s, "wd": wd, "val_all": rep["all"]["macro_f1"],
                                  "val_h>=60": rep["h>=60"]["macro_f1"]}), flush=True)
                if best is None or rep["h>=60"]["macro_f1"] > best[1]["h>=60"]["macro_f1"]:
                    best = (wd, rep, head)
            res[key], heads[key] = {"wd": best[0], "val": best[1]}, best[2]
        tag = f"{a.window_s}s"
        np.savez(os.path.join(a.out, f"heads_{tag}.npz"), **{f"{k}|{n}": v for k, h in heads.items() for n, v in h.items()})
        with open(os.path.join(a.out, f"probe_val_{tag}.json"), "w") as f:
            json.dump({"index_sha256": index_sha, "window_s": a.window_s, "n_train": int(len(tr["y"])),
                       "n_val": int(len(va["y"])), "train_feats_sha256": sha256(feat("train", a.window_s)),
                       "results": res}, f, indent=1)
        return

    if a.cmd == "freeze":
        if os.path.exists(done):
            raise SystemExit(f"a test pass already exists ({done}): the choice cannot be re-frozen")
        results = {}
        for p in sorted(glob.glob(os.path.join(a.out, "probe_val_*s.json"))):
            with open(p) as f:
                d = json.load(f)
            if d["index_sha256"] != index_sha:
                raise SystemExit(f"{p} was fitted on another index")
            results[f"{d['window_s']}s"] = d["results"]
        tag, net, mode = choose(results)
        heads = os.path.join(a.out, f"heads_{tag}.npz")
        frozen = {"model": net.split("@")[0], "size": int(net.split("@")[1]), "window_s": float(tag[:-1]),
                  "best_mode_on_val": mode, "deploy_mode": "lowres",
                  "wd": {m: results[tag][f"{net}|{m}"]["wd"] for m in MODES},
                  "chosen_by": "val macro-F1 of the lowres head, people >= 60 px in the 240-line picture",
                  "heads": os.path.basename(heads), "heads_sha256": sha256(heads), "index_sha256": index_sha,
                  "code_sha256": code_sha(), "n_heads_compared": sum(len(r) for r in results.values()),
                  "val_h>=60_macro_f1": {t: {k: v["val"]["h>=60"]["macro_f1"] for k, v in r.items()}
                                         for t, r in results.items()}}
        with open(frozen_path, "w") as f:
            json.dump(frozen, f, indent=1)
        print(json.dumps(frozen))
        return

    # test: the one frozen pass; refuses to run twice or with changed code / index / heads
    with open(frozen_path) as f:
        frozen = json.load(f)
    if os.path.exists(done):
        raise SystemExit(f"test pass already done: {done}")
    heads = os.path.join(a.out, frozen["heads"])
    for what, now, then in (("samples.csv", index_sha, frozen["index_sha256"]),
                            ("heads", sha256(heads), frozen["heads_sha256"]), ("code", code_sha(), frozen["code_sha256"])):
        if now != then:
            raise SystemExit(f"{what} changed since the choice was frozen")
    net, w = f"{frozen['model']}@{frozen['size']}", frozen["window_s"]
    rows = T.load_samples(a.data, "test")
    k = kept(rows, w)
    f = extract(k, a.data, [net], w, a.workers)
    y = np.array([T.CLASSES.index(r["label"]) for r in k])
    hz = np.load(heads)
    out = {"frozen": frozen, "test_rows": len(rows), "kept": len(k), "index_sha256": index_sha}
    for m in MODES:
        head = {n: hz[f"{net}|{m}|{n}"] for n in ("mu", "sd", "W", "b")}
        out[m] = TR.report(k, y, predict(head, f[f"{net}|{m}"]))
    with open(done, "w") as fo:
        json.dump(out, fo, indent=1)
    print(json.dumps({m: {s: out[m][s]["macro_f1"] for s in ("all", "h>=60")} for m in MODES}))


if __name__ == "__main__":
    main()
