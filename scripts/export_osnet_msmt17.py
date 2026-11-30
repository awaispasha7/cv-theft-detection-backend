#!/usr/bin/env python3
"""
Export a real (re-ID trained) OSNet x1.0 to models/osnet_x1_0.onnx.

The other OSNet scripts in this folder either write a dummy model, need `torchreid`
(does not build on Windows without a C compiler) or point at a GitHub release URL that
returns 404. This one uses the MSMT17 weights from the author's own Hugging Face repo
(kaiyangzhou/osnet, MIT) and the vendored network definition in osnet_arch.py.

    python scripts/export_osnet_msmt17.py
"""
from pathlib import Path

import torch
from huggingface_hub import hf_hub_download

import osnet_arch

MODELS_DIR = Path(__file__).parent.parent / "models"
WEIGHTS = "osnet_x1_0_msmt17_combineall_256x128_amsgrad_ep150_stp60_lr0.0015_b64_fb10_softmax_labelsmooth_flip_jitter.pth"

model = osnet_arch.osnet_x1_0(num_classes=1, pretrained=False).eval()  # eval() -> returns the 512-d feature
state = torch.load(hf_hub_download("kaiyangzhou/osnet", WEIGHTS), map_location="cpu", weights_only=True)
state = {k.removeprefix("module."): v for k, v in state.get("state_dict", state).items()}
state = {k: v for k, v in state.items() if not k.startswith("classifier.")}  # training-only head
missing, unexpected = model.load_state_dict(state, strict=False)
assert not unexpected and all(k.startswith("classifier.") for k in missing), (missing, unexpected)

MODELS_DIR.mkdir(exist_ok=True)
out = MODELS_DIR / "osnet_x1_0.onnx"
torch.onnx.export(
    model,
    torch.randn(1, 3, 256, 128),  # H=256, W=128 -> site.yaml reid.input_size: [128, 256] (w,h)
    str(out),
    input_names=["images"],
    output_names=["features"],
    opset_version=18,
    external_data=False,  # single file, no .onnx.data
)
print(f"OK: {out} ({out.stat().st_size / 2**20:.1f} MB)")
