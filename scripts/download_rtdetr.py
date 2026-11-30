#!/usr/bin/env python3
"""
Download and export RT-DETR model to ONNX format.

RT-DETR is specifically designed for real-time detection and is the original model
specified in the project requirements.

    python scripts/download_rtdetr.py                                 # COCO RT-DETR R50 -> models/rtdetr_r50vd.onnx
    python scripts/download_rtdetr.py --model runs/stationery/best    # fine-tuned model  -> models/rtdetr_stationery.onnx
    python scripts/download_rtdetr.py --dynamic-batch                 # any batch size    -> models/rtdetr_r50vd_dyn.onnx
    python scripts/download_rtdetr.py --model PekingU/rtdetr_r18vd --dynamic-batch   # -> models/rtdetr_r18vd_dyn.onnx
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


def fold_float64_sincos(path: Path) -> None:
    """transformers computes the sine position embedding in float64 and the exporter leaves Sin/Cos of a
    constant in the graph. ONNX Runtime's TensorRT provider then fails ("no implementation for Cos(7)"):
    bake the values in."""
    import numpy as np
    import onnx
    from onnx import numpy_helper

    m = onnx.load(str(path))
    g = m.graph
    inits = {i.name: i for i in g.initializer}
    fold = [n for n in g.node if n.op_type in ("Sin", "Cos") and n.input[0] in inits]
    for n in fold:
        x = numpy_helper.to_array(inits[n.input[0]])
        g.initializer.append(numpy_helper.from_array(getattr(np, n.op_type.lower())(x), n.output[0]))
        g.node.remove(n)
    used = {i for n in g.node for i in n.input}
    for name in {n.input[0] for n in fold} - used:
        g.initializer.remove(inits[name])
    data = path.with_name(path.name + ".data")
    data.unlink(missing_ok=True)  # onnx appends to an existing external-data file
    onnx.save(m, str(path), save_as_external_data=True, location=data.name)
    print(f"  folded {len(fold)} constant Sin/Cos nodes")


def main():
    print("=" * 70)
    print("RT-DETR Model Setup")
    print("=" * 70)
    print()
    
    import argparse
    import json

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", help="Hub id or a fine-tuned folder such as runs/stationery/best")
    ap.add_argument("--imgsz", type=int, help="square input size (default: the size it was trained at, else 640)")
    ap.add_argument("--out", type=Path, help="output .onnx path")
    ap.add_argument("--dynamic-batch", action="store_true", help="batch dimension left open, so one GPU call serves all cameras")
    args = ap.parse_args()

    finetuned = bool(args.model) and Path(args.model).is_dir()
    stem = f"rtdetr_{Path(args.model).resolve().parent.name}" if finetuned else Path(args.model or "rtdetr_r50vd").name
    rtdetr_onnx = args.out or MODELS_DIR / f"{stem}{'_dyn' if args.dynamic_batch else ''}.onnx"
    train_info = Path(args.model or "") / "train.json"  # written by training/train.py
    imgsz = args.imgsz or (json.loads(train_info.read_text(encoding="utf-8"))["imgsz"] if train_info.is_file() else 640)
    
    if rtdetr_onnx.exists() and not args.model:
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
        from transformers import AutoModelForObjectDetection  # RT-DETR and RT-DETRv2
        import transformers

        print(f"transformers version: {transformers.__version__}")
        print("Loading RT-DETR model from Hugging Face...")
        
        model = None
        last_err = None
        for mid in ([args.model] if args.model else _CANDIDATE_MODEL_IDS):
            try:
                print(f"  - trying: {mid}")
                model = AutoModelForObjectDetection.from_pretrained(mid)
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

        wrapped = _Wrap(model).eval()
        
        print("Exporting to ONNX...")
        
        # Dummy input (runtime code resizes frames to whatever input size the model was exported with)
        # (batch 2 when dynamic: the exporter would bake a batch of 1 in as a constant)
        dummy_input = torch.rand(2 if args.dynamic_batch else 1, 3, imgsz, imgsz)
        batch = {0: "batch"}

        # Export to ONNX
        torch.onnx.export(
            wrapped,
            dummy_input,
            str(rtdetr_onnx),
            export_params=True,
            opset_version=18,  # 17 cannot be produced by the current exporter (it falls back to 18 with a traceback)
            do_constant_folding=True,
            input_names=['images'],
            output_names=['logits', 'pred_boxes'],
            dynamic_axes={"images": batch, "logits": batch, "pred_boxes": batch} if args.dynamic_batch else None,
        )
        fold_float64_sincos(rtdetr_onnx)

        print(f"\nSUCCESS: RT-DETR model saved to {rtdetr_onnx}")
        print(f"  File size: {rtdetr_onnx.stat().st_size / (1024**2):.1f} MB")
        data_path = Path(str(rtdetr_onnx) + ".data")
        if data_path.exists():
            print(f"  External data: {data_path} ({data_path.stat().st_size / (1024**2):.1f} MB)")
            print("  NOTE: Keep the .onnx and .onnx.data together.")

        # The backend must get the same numbers out of the ONNX file as PyTorch does.
        import numpy as np
        from core.vision.ort import create_session

        with torch.no_grad():
            ref = wrapped(dummy_input)[0].numpy()
        got = create_session(str(rtdetr_onnx)).run(None, {"images": dummy_input.numpy()})[0]
        # Compare each query's best score, sorted: the 300 queries can come out in a different order.
        best = lambda logits: np.sort(1 / (1 + np.exp(-logits[0])).max(-1))
        diff = np.abs(best(ref) - best(got)).max()
        print(f"  ONNX vs PyTorch, largest score difference: {diff:.4f} (expect < 0.02)")

        id2label = model.config.id2label
        person = next((i for i, n in id2label.items() if n == "person"), None)
        print()
        print("Update configs/site.yaml:")
        print("  detector:")
        print(f"    onnx_path: models/{rtdetr_onnx.name}")
        print("    type: rtdetr")
        if finetuned:
            print("    classes:")
            print(f"      person: {person}")
            print(f"      product: {[i for i in id2label if i != person]}  # {[n for i, n in id2label.items() if i != person]}")
        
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

