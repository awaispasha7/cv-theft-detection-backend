#!/usr/bin/env python3
"""
Download and export RT-DETR model to ONNX format.

RT-DETR is specifically designed for real-time detection and is the original model
specified in the project requirements.
"""

import sys
from pathlib import Path

BACKEND_DIR = Path(__file__).parent.parent
sys.path.insert(0, str(BACKEND_DIR))

MODELS_DIR = BACKEND_DIR / "models"
MODELS_DIR.mkdir(exist_ok=True)

_CANDIDATE_MODEL_IDS = [
    # Different repos use different naming; we try a few.
    "PekingU/rtdetr_r50vd",
    "PekingU/rtdetr_r50vd_6x_coco",
    "PekingU/rtdetr_r50vd_coco_o365",
    "PekingU/rtdetr_r50vd_coco",
]


def main():
    print("=" * 70)
    print("RT-DETR Model Setup")
    print("=" * 70)
    print()
    
    rtdetr_onnx = MODELS_DIR / "rtdetr_r50vd.onnx"
    
    if rtdetr_onnx.exists():
        print(f"RT-DETR model already exists at {rtdetr_onnx}")
        print(f"  File size: {rtdetr_onnx.stat().st_size / (1024**2):.1f} MB")
        choice = input("  Re-download? (y/n): ").strip().lower()
        if choice != 'y':
            return 0
    
    print("Downloading RT-DETR model via Hugging Face transformers...")
    print("This will download weights and export to ONNX.")
    print()
    
    try:
        import torch
        from transformers import RTDetrForObjectDetection
        import transformers

        print(f"transformers version: {transformers.__version__}")
        print("Loading RT-DETR model from Hugging Face...")
        
        model = None
        last_err = None
        for mid in _CANDIDATE_MODEL_IDS:
            try:
                print(f"  - trying: {mid}")
                model = RTDetrForObjectDetection.from_pretrained(mid)
                break
            except Exception as e:
                last_err = e
                continue
        if model is None:
            raise RuntimeError(f"Failed to load any RT-DETR model id. Last error: {last_err}")

        model.eval()

        # Wrap to make ONNX export stable (return raw logits + boxes).
        class _Wrap(torch.nn.Module):
            def __init__(self, m):
                super().__init__()
                self.m = m

            def forward(self, images):
                out = self.m(pixel_values=images)
                # transformer-style outputs
                return out.logits, out.pred_boxes

        wrapped = _Wrap(model)
        
        print("Exporting to ONNX...")
        
        # Dummy input (use common 640x640; runtime code resizes to whatever input the model expects)
        dummy_input = torch.randn(1, 3, 640, 640)
        
        # Export to ONNX
        torch.onnx.export(
            wrapped,
            dummy_input,
            str(rtdetr_onnx),
            export_params=True,
            opset_version=17,
            do_constant_folding=True,
            input_names=['images'],
            output_names=['logits', 'pred_boxes'],
        )
        
        print(f"\nSUCCESS: RT-DETR model saved to {rtdetr_onnx}")
        print(f"  File size: {rtdetr_onnx.stat().st_size / (1024**2):.1f} MB")
        data_path = Path(str(rtdetr_onnx) + ".data")
        if data_path.exists():
            print(f"  External data: {data_path} ({data_path.stat().st_size / (1024**2):.1f} MB)")
            print("  NOTE: Keep the .onnx and .onnx.data together.")
        print()
        print("Update configs/site.yaml:")
        print("  detector:")
        print("    onnx_path: models/rtdetr_r50vd.onnx")
        print("    type: rtdetr")
        
        return 0
        
    except ImportError as e:
        print(f"ERROR: Missing dependencies: {e}")
        print("\nInstall required packages:")
        print("  pip install torch transformers")
        return 1
    except Exception as e:
        print(f"ERROR: Failed to download/export RT-DETR: {e}")
        print()
        print("Alternative: Manual download")
        print("  1. Visit: https://github.com/lyuwenyu/RT-DETR")
        print("  2. Download RT-DETR ONNX model")
        print(f"  3. Place at: {rtdetr_onnx}")
        return 1

if __name__ == "__main__":
    sys.exit(main())

