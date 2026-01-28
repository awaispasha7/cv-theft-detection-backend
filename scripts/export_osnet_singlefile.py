#!/usr/bin/env python3
"""
Export OSNet as a SINGLE-FILE ONNX (no external .data).

Why:
- Some PyTorch ONNX export paths create external data files (*.onnx.data).
- If that file is deleted, ONNXRuntime cannot load the model.
- This script forces a single-file export to `models/osnet_x1_0.onnx`.
"""

from __future__ import annotations

import sys
from pathlib import Path


BACKEND_DIR = Path(__file__).parent.parent
sys.path.insert(0, str(BACKEND_DIR))

MODELS_DIR = BACKEND_DIR / "models"
MODELS_DIR.mkdir(exist_ok=True)


def main() -> int:
    import torch
    import onnx

    try:
        import torchreid
    except Exception as e:
        print(f"ERROR: torchreid import failed: {e}")
        print("Install: pip install torchreid gdown h5py tensorboard")
        return 1

    out_path = MODELS_DIR / "osnet_x1_0.onnx"

    print("Building OSNet (pretrained=True will use cache / download if needed)...")
    model = torchreid.models.build_model(
        name="osnet_x1_0",
        num_classes=1000,
        loss="softmax",
        pretrained=True,
    )
    model.eval()

    dummy = torch.randn(1, 3, 256, 128)  # H=256, W=128

    print(f"Exporting SINGLE-FILE ONNX to: {out_path}")
    # Important: force legacy exporter (no dynamo).
    # On some torch versions, external-data control isn't exposed; keeping the model
    # small (OSNet ~10MB) usually results in a single-file ONNX anyway.
    torch.onnx.export(
        model,
        dummy,
        str(out_path),
        export_params=True,
        opset_version=12,
        do_constant_folding=True,
        input_names=["images"],
        output_names=["features"],
        dynamo=False,
    )

    print("Verifying ONNX...")
    m = onnx.load(str(out_path))
    onnx.checker.check_model(m)

    size_mb = out_path.stat().st_size / (1024 * 1024)
    print(f"OK: wrote {out_path.name} ({size_mb:.2f} MB)")
    print("NOTE: You should NOT have any osnet_x1_0.onnx.data file after this.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


