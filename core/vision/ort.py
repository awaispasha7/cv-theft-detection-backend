from __future__ import annotations

import ctypes
import hashlib
import os
from pathlib import Path

import numpy as np

MAX_BATCH = 4  # TensorRT shape profile for dynamic-batch models: 1..4 frames (one per camera)
# ponytail: one profile for every model; callers with bigger batches (pose: up to 8 people) must chunk by it


def run_padded(session, x: np.ndarray) -> list[np.ndarray]:
    """session.run over any number of inputs at ONE constant batch size: MAX_BATCH for a dynamic-batch model
    (zero-padded, padding dropped from the outputs), else the model's fixed batch. The TensorRT profile ends at
    MAX_BATCH, and ONNX Runtime's CUDA provider re-plans every convolution (50-270 ms) whenever the batch size
    changes. For per-person crops (OSNet, pose); the detector pads to the largest batch it has seen (rtdetr.py)."""
    inp, n = session.get_inputs()[0], len(x)
    step = inp.shape[0] if isinstance(inp.shape[0], int) else MAX_BATCH
    x = np.concatenate([x, np.zeros((-n % step, *x.shape[1:]), np.float32)])
    outs = [session.run(None, {inp.name: x[i : i + step]}) for i in range(0, len(x), step)]
    return [np.concatenate([o[j] for o in outs])[:n] for j in range(len(outs[0]))]


def _preload_dlls(ort) -> None:
    # The CUDA/cuDNN DLLs come from the nvidia-* pip wheels (see requirements.txt), which are
    # not on PATH. Without this, ORT cannot load its CUDA provider and silently runs on CPU.
    if hasattr(ort, "preload_dlls"):
        ort.preload_dlls()
        # cuDNN also looks for nvrtc, which preload_dlls() skips (dozens of warnings otherwise).
        nvrtc = Path(ort.__file__).parents[1] / "nvidia" / "cuda_nvrtc" / "bin" / "nvrtc64_120_0.dll"
        if nvrtc.exists():
            ctypes.WinDLL(str(nvrtc))


def _load_tensorrt(ort) -> str | None:
    """Make the pip TensorRT DLLs (requirements-trt.txt) loadable; returns why not, or None."""
    libs = Path(ort.__file__).parents[1] / "tensorrt_libs"
    # ponytail: Windows DLL names only; on Linux put tensorrt_libs on LD_LIBRARY_PATH before start
    if not (libs / "nvinfer_10.dll").exists():
        return f"no TensorRT 10 libraries in {libs} (pip install -r requirements-trt.txt)"
    os.add_dll_directory(str(libs))
    # nvinfer loads its per-GPU builder resource DLL by name later, through PATH.
    if str(libs) not in os.environ["PATH"]:
        os.environ["PATH"] = str(libs) + os.pathsep + os.environ["PATH"]
    try:
        for name in ("nvinfer_10.dll", "nvinfer_plugin_10.dll", "nvonnxparser_10.dll"):
            ctypes.WinDLL(str(libs / name))
    except OSError as e:
        return f"cannot load TensorRT: {e}"
    return None


def engine_cache_dir(onnx_path: str, trt_cache_dir: str) -> Path:
    """Engines of one model file. ORT names engines by graph structure only, so a re-exported model
    with new weights would silently load the old engine: key the folder by the file contents
    and by the installed TensorRT build (an engine only loads in the TensorRT that built it)."""
    import onnxruntime as ort

    h = hashlib.sha1()
    for p in (Path(onnx_path), Path(onnx_path + ".data")):  # .data: external weights, as our exporter writes them
        if p.exists():
            with open(p, "rb") as f:
                h.update(hashlib.file_digest(f, "sha1").digest())
    nvinfer = Path(ort.__file__).parents[1] / "tensorrt_libs" / "nvinfer_10.dll"
    h.update(str(nvinfer.stat().st_size if nvinfer.exists() else 0).encode())
    return Path(trt_cache_dir) / f"{Path(onnx_path).stem}_{h.hexdigest()[:12]}"


def _trt_options(ort, onnx_path: str, cache_dir: Path, trt_cache_dir: str, fp16: bool) -> dict:
    cache_dir.mkdir(parents=True, exist_ok=True)
    opts = {
        "trt_fp16_enable": fp16,
        "trt_engine_cache_enable": True,
        "trt_engine_cache_path": str(cache_dir),
        "trt_timing_cache_enable": True,
        "trt_timing_cache_path": trt_cache_dir,  # shared: layer timings carry over between models
    }
    so = ort.SessionOptions()
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL  # only reads the input shapes
    inputs = ort.InferenceSession(onnx_path, so, providers=["CPUExecutionProvider"]).get_inputs()
    if any(not isinstance(i.shape[0], int) for i in inputs):
        # Without a profile TensorRT rebuilds the engine (minutes) whenever a larger batch shows up.
        def shapes(n):
            return ",".join(f"{i.name}:" + "x".join(map(str, [n, *i.shape[1:]])) for i in inputs)

        opts |= {"trt_profile_min_shapes": shapes(1), "trt_profile_opt_shapes": shapes(MAX_BATCH),
                 "trt_profile_max_shapes": shapes(MAX_BATCH)}
    return opts


def create_session(onnx_path: str, tensorrt: bool = False, trt_cache_dir: str = "models/trt_cache",
                   trt_fp16: bool = False):  # FP16 RT-DETR r50 fails `scripts/benchmark.py --gate --fp16`
    import onnxruntime as ort

    _preload_dlls(ort)
    cuda = ["CUDAExecutionProvider", "CPUExecutionProvider"]
    session, note = None, ""
    if tensorrt:
        why, cache = _load_tensorrt(ort), engine_cache_dir(onnx_path, trt_cache_dir)
        if why is None:
            try:
                trt = ("TensorrtExecutionProvider", _trt_options(ort, onnx_path, cache, trt_cache_dir, trt_fp16))
                session = ort.InferenceSession(onnx_path, providers=[trt, *cuda])
                if session.get_providers()[0] != "TensorrtExecutionProvider":
                    why = "ONNX Runtime did not enable its TensorRT provider (see its log above)"
            except Exception as e:  # unsupported graph, failed engine build, ...
                why, session = f"TensorRT session failed: {str(e).strip().splitlines()[0]}", None
        if why:
            print(f"[ort] TensorRT not used for {onnx_path}: {why}. Falling back to CUDA.")
        else:
            # The provider list only says TensorRT is registered; an engine file says it really took (part of) the graph.
            engines = [p for p in cache.glob("*.engine") if ("_fp16_" in p.name) == trt_fp16]
            note = f" ({'fp16' if trt_fp16 else 'fp32'}, {len(engines)} engine(s))" if engines else \
                   f" but no engine file in {cache}: TensorRT took none of the graph, it runs on CUDA"
    if session is None:
        session = ort.InferenceSession(onnx_path, providers=cuda)
    print(f"[ort] {onnx_path} -> {session.get_providers()[0]}{note}")
    return session
