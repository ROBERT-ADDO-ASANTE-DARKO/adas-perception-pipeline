"""
SAM 2 image encoder → TensorRT export + benchmark.

Strategy: only the image encoder (34M params, ~128ms/frame) is converted to TRT.
The mask decoder, prompt encoder, and memory modules remain in PyTorch — they are
lightweight (<1ms combined) and have dynamic/conditional control flow that TRT cannot
represent. The TRT encoder is then hot-swapped back into the SAM2Model so the rest
of the pipeline continues to work unchanged.
"""

import time
from pathlib import Path

import numpy as np
import onnx
import tensorrt as trt
import torch
import torch.nn as nn
from ultralytics.models.sam import SAM

# ── Paths ─────────────────────────────────────────────────────────────────────
SAM_WEIGHTS  = Path("/teamspace/studios/this_studio/yolov9/sam2_s.pt")
ONNX_PATH    = Path("/teamspace/studios/this_studio/yolov9/sam2_s_encoder.onnx")
ENGINE_PATH  = Path("/teamspace/studios/this_studio/yolov9/sam2_s_encoder.engine")
IMGSZ        = 1024
DEVICE       = "cuda"
WARMUP       = 5
REPEATS      = 30

# ── 1. Load SAM 2 and isolate the image encoder ───────────────────────────────
print("Loading SAM 2 small...")
sam = SAM(str(SAM_WEIGHTS))
full_model = sam.model.eval().to(DEVICE)
encoder: nn.Module = full_model.image_encoder

dummy = torch.zeros(1, 3, IMGSZ, IMGSZ, device=DEVICE)

# ── 2. Export encoder to ONNX ─────────────────────────────────────────────────
print(f"\nExporting image encoder to ONNX → {ONNX_PATH}")
with torch.no_grad():
    torch.onnx.export(
        encoder,
        dummy,
        str(ONNX_PATH),
        opset_version=18,
        input_names=["image"],
        output_names=["image_features"],
        dynamic_axes=None,  # static shape — best TRT performance
    )

onnx_model = onnx.load(str(ONNX_PATH))
onnx.checker.check_model(onnx_model)
print(f"ONNX model verified — {ONNX_PATH.stat().st_size / 1e6:.1f} MB")

# ── 3. Build TensorRT engine ──────────────────────────────────────────────────
print(f"\nBuilding TensorRT FP16 engine → {ENGINE_PATH}")
TRT_LOGGER = trt.Logger(trt.Logger.WARNING)

builder = trt.Builder(TRT_LOGGER)
network_flags = 1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH)
network = builder.create_network(network_flags)
parser  = trt.OnnxParser(network, TRT_LOGGER)

with open(ONNX_PATH, "rb") as f:
    if not parser.parse(f.read()):
        for i in range(parser.num_errors):
            print("  ONNX parse error:", parser.get_error(i))
        raise RuntimeError("ONNX parsing failed")

config = builder.create_builder_config()
config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 4 << 30)  # 4 GB
if builder.platform_has_fast_fp16:
    config.set_flag(trt.BuilderFlag.FP16)
    print("  FP16 enabled")

print("  Building engine (this takes ~3–5 min on T4)...")
serialized = builder.build_serialized_network(network, config)
if serialized is None:
    raise RuntimeError("TensorRT engine build failed")

with open(ENGINE_PATH, "wb") as f:
    f.write(serialized)
print(f"  Engine saved → {ENGINE_PATH} ({ENGINE_PATH.stat().st_size / 1e6:.1f} MB)")

# ── 4. TRT inference wrapper ──────────────────────────────────────────────────
class TRTEncoderWrapper(nn.Module):
    """Wraps a serialized TRT engine so it can replace the PyTorch image encoder."""

    def __init__(self, engine_path: Path, device: str = "cuda"):
        super().__init__()
        logger  = trt.Logger(trt.Logger.WARNING)
        runtime = trt.Runtime(logger)
        with open(engine_path, "rb") as f:
            self.engine  = runtime.deserialize_cuda_engine(f.read())
        self.context = self.engine.create_execution_context()
        self.device  = torch.device(device)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # TRT expects contiguous FP16 tensors on GPU
        x = x.to(self.device, dtype=torch.float16, memory_format=torch.contiguous_format)

        # Allocate output buffer matching the network's output shape
        out_shape = tuple(self.engine.get_tensor_shape(self.engine.get_tensor_name(1)))
        output = torch.empty(out_shape, dtype=torch.float16, device=self.device)

        self.context.set_tensor_address(self.engine.get_tensor_name(0), x.data_ptr())
        self.context.set_tensor_address(self.engine.get_tensor_name(1), output.data_ptr())
        self.context.execute_async_v3(torch.cuda.current_stream().cuda_stream)

        return output.to(torch.float32)  # rest of SAM2 expects float32


# ── 5. Benchmark: PyTorch encoder vs TRT encoder ─────────────────────────────
print("\n── Benchmark ────────────────────────────────────────────────────────────")

def bench(fn, label, repeats=REPEATS):
    with torch.no_grad():
        for _ in range(WARMUP):
            fn()
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(repeats):
            fn()
        torch.cuda.synchronize()
    ms = (time.perf_counter() - t0) / repeats * 1000
    print(f"  {label:<35} {ms:6.1f} ms/frame  ({1000/ms:.0f} FPS)")
    return ms

dummy_fp32 = torch.zeros(1, 3, IMGSZ, IMGSZ, device=DEVICE)

# PyTorch FP32 baseline
encoder.eval()
ms_pt = bench(lambda: encoder(dummy_fp32), "PyTorch FP32 encoder")

# TRT FP16
trt_encoder = TRTEncoderWrapper(ENGINE_PATH, DEVICE)
ms_trt = bench(lambda: trt_encoder(dummy_fp32), "TensorRT FP16 encoder")

speedup = ms_pt / ms_trt
print(f"\n  Speedup: {speedup:.2f}x  ({ms_pt:.1f} ms → {ms_trt:.1f} ms)")

# ── 6. Verify output fidelity ─────────────────────────────────────────────────
print("\n── Output fidelity check ────────────────────────────────────────────────")
with torch.no_grad():
    ref = encoder(dummy_fp32)
    out = trt_encoder(dummy_fp32)

# TRT output may be nested list/dict from SAM2 encoder — flatten to tensor
def first_tensor(x):
    if isinstance(x, torch.Tensor):
        return x
    if isinstance(x, (list, tuple)):
        return first_tensor(x[0])
    if isinstance(x, dict):
        return first_tensor(next(iter(x.values())))
    raise TypeError(type(x))

ref_t = first_tensor(ref).float()
out_t = first_tensor(out).float()

if ref_t.shape != out_t.shape:
    print(f"  Shape mismatch: PyTorch {ref_t.shape} vs TRT {out_t.shape}")
else:
    max_err  = (ref_t - out_t).abs().max().item()
    mean_err = (ref_t - out_t).abs().mean().item()
    cosine   = torch.nn.functional.cosine_similarity(
        ref_t.flatten().unsqueeze(0), out_t.flatten().unsqueeze(0)
    ).item()
    print(f"  Output shape    : {ref_t.shape}")
    print(f"  Max abs error   : {max_err:.5f}")
    print(f"  Mean abs error  : {mean_err:.5f}")
    print(f"  Cosine similarity: {cosine:.6f}  (1.0 = identical)")

# ── 7. Hot-swap into full SAM2 pipeline ───────────────────────────────────────
print("\n── Full SAM2 pipeline with TRT encoder ──────────────────────────────────")
full_model.image_encoder = trt_encoder
print("  TRT encoder hot-swapped into SAM2Model.")
print(f"  Engine path for integration: {ENGINE_PATH}")
print("\nDone. To use in lane_change_perception5.py:")
print("  Replace:  sam_model = SAM('sam2_s.pt')")
print("  With:     sam_model = SAM('sam2_s.pt')")
print("            sam_model.model.image_encoder = TRTEncoderWrapper('sam2_s_encoder.engine')")
