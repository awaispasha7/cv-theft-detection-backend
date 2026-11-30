"""ONNX export (opset 17) of a behaviour checkpoint, with a latency check on ONNX Runtime CUDA.

  python training/behavior/export.py --ckpt runs/behavior/x/last.pt --out models/behavior.onnx
Graph input `tubes`: uint8 B x 16 x 112 x 112 x 3 RGB (normalisation is inside); output `logits` B x 5 (tubes.CLASSES).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
from training.behavior import train as TR  # noqa: E402


class WithPrep(nn.Module):
    def __init__(self, m):
        super().__init__()
        self.m = m

    def forward(self, tubes):
        return self.m(TR.prep(tubes))


def export(ckpt: str, out: str, frames: int = 16) -> nn.Module:
    ck = torch.load(ckpt, map_location="cpu", weights_only=False)
    m = TR.build_model(ck["args"]["model"], pretrained=False)
    m.load_state_dict(ck["model"])
    net = WithPrep(m).eval()
    size = ck["args"]["size"]
    x = torch.zeros(2, frames, size, size, 3, dtype=torch.uint8)
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    torch.onnx.export(net, (x,), out, opset_version=17, input_names=["tubes"], output_names=["logits"],
                      dynamic_axes={"tubes": {0: "batch"}, "logits": {0: "batch"}}, dynamo=False)
    return net


def latency(onnx_path: str, net: nn.Module, batches=(1, 8), runs: int = 50) -> dict:
    import pynvml

    from core.vision.ort import create_session

    pynvml.nvmlInit()
    gpu = pynvml.nvmlDeviceGetHandleByIndex(0)
    used = lambda: pynvml.nvmlDeviceGetMemoryInfo(gpu).used // 2**20
    base = used()
    sess = create_session(onnx_path)
    shape = [d if isinstance(d, int) else 1 for d in sess.get_inputs()[0].shape]
    res = {"provider": sess.get_providers()[0], "gpu_mb_before_session": base}
    rng = np.random.default_rng(0)
    for b in batches:
        x = rng.integers(0, 256, (b, *shape[1:]), dtype=np.uint8)
        for _ in range(10):  # warm-up (ORT plans convolutions per batch size)
            y = sess.run(None, {"tubes": x})[0]
        t = time.perf_counter()
        for _ in range(runs):
            sess.run(None, {"tubes": x})
        ms = (time.perf_counter() - t) / runs * 1000
        with torch.no_grad():
            ref = net(torch.from_numpy(x)).numpy()
        res[f"batch{b}"] = {"ms_per_call": round(ms, 2), "ms_per_tube": round(ms / b, 2),
                            "max_abs_diff_vs_torch": float(np.abs(y - ref).max())}
    res["process_vram_mb"] = used() - base
    return res


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--no-latency", action="store_true")
    a = ap.parse_args(argv)
    net = export(a.ckpt, a.out)
    res = {"onnx": a.out, "mb": round(os.path.getsize(a.out) / 2**20, 1)}
    if not a.no_latency:
        res |= latency(a.out, net)
    print(json.dumps(res))


if __name__ == "__main__":
    main()
