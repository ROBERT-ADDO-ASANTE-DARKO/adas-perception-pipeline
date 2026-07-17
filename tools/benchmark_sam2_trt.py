"""
Benchmark SAM2 image encoder: TRT FP16 vs PyTorch FP32.
Usage:
    cd /teamspace/studios/this_studio/yolov9
    python benchmark_sam2_trt.py
"""
import os, time
import numpy as np
import torch
import tensorrt as trt
from ultralytics.models.sam import SAM
import types, torch.nn.functional as _F

ENGINE_PATH = "sam2_s_encoder_fp16.engine"
MODEL_PT    = "sam2_s.pt"
H, W        = 1024, 1024
N_WARMUP, N_BENCH = 5, 20

# ── Reproduce the Hiera patch so PyTorch reference is identical to exported model ──
def _patch_hiera_pos_embed(hiera_trunk, h_in, w_in):
    dummy = torch.zeros(1, 3, h_in, w_in, device=next(hiera_trunk.parameters()).device)
    with torch.no_grad():
        x_patched = hiera_trunk.patch_embed(dummy)
    h_tok, w_tok = int(x_patched.shape[1]), int(x_patched.shape[2])
    pe_win = hiera_trunk.pos_embed_window
    r_h = h_tok // int(pe_win.shape[2])
    r_w = w_tok // int(pe_win.shape[3])
    repeats = [1, 1, r_h, r_w]

    def _get_pos_embed_fixed(self, hw):
        h, w = hw
        pos_embed = _F.interpolate(self.pos_embed, size=(h, w), mode="bicubic")
        pos_embed = pos_embed + self.pos_embed_window.tile(repeats)
        return pos_embed.permute(0, 2, 3, 1)
    hiera_trunk._get_pos_embed = types.MethodType(_get_pos_embed_fixed, hiera_trunk)

from export_sam2_encoder import SAM2EncoderWrapper

# ── Load PyTorch reference ───────────────────────────────────────────────────
print("Loading SAM2 PyTorch model ...")
sam = SAM(MODEL_PT)
model = sam.model.eval().cuda()
_patch_hiera_pos_embed(model.image_encoder.trunk, H, W)
wrapper = SAM2EncoderWrapper(model).cuda().eval()

dummy = torch.zeros(1, 3, H, W, device="cuda")
with torch.no_grad():
    pt_f0, pt_f1, pt_f2 = wrapper(dummy)
print(f"PyTorch  feat0={tuple(pt_f0.shape)} feat1={tuple(pt_f1.shape)} feat2={tuple(pt_f2.shape)}")

# ── Load TRT engine ──────────────────────────────────────────────────────────
print(f"\nLoading TRT engine: {ENGINE_PATH}")
TRT_LOGGER = trt.Logger(trt.Logger.WARNING)
runtime    = trt.Runtime(TRT_LOGGER)
with open(ENGINE_PATH, "rb") as f:
    engine = runtime.deserialize_cuda_engine(f.read())
ctx = engine.create_execution_context()

d_img  = torch.empty((1, 3, H, W),      dtype=torch.float32, device="cuda")
d_f0   = torch.empty((1, 32, 256, 256), dtype=torch.float32, device="cuda")
d_f1   = torch.empty((1, 64, 128, 128), dtype=torch.float32, device="cuda")
d_f2   = torch.empty((1, 256, 64, 64),  dtype=torch.float32, device="cuda")

ctx.set_input_shape("image", (1, 3, H, W))
ctx.set_tensor_address("image", d_img.data_ptr())
ctx.set_tensor_address("feat0", d_f0.data_ptr())
ctx.set_tensor_address("feat1", d_f1.data_ptr())
ctx.set_tensor_address("feat2", d_f2.data_ptr())

d_img.copy_(dummy)
torch.cuda.synchronize()

def trt_infer():
    ctx.execute_async_v3(torch.cuda.current_stream().cuda_stream)
    torch.cuda.synchronize()

print(f"Warming up ({N_WARMUP} runs) ...")
for _ in range(N_WARMUP):
    trt_infer()

trt_f0, trt_f1, trt_f2 = d_f0.cpu(), d_f1.cpu(), d_f2.cpu()
print(f"TRT feat2 shape: {tuple(trt_f2.shape)}")

# ── Correctness ──────────────────────────────────────────────────────────────
diff0 = (trt_f0 - pt_f0.cpu()).abs().max().item()
diff1 = (trt_f1 - pt_f1.cpu()).abs().max().item()
diff2 = (trt_f2 - pt_f2.cpu()).abs().max().item()
print(f"\nMax abs diff  feat0={diff0:.4f}  feat1={diff1:.4f}  feat2={diff2:.4f}")
# FP16 tolerance ~0.01 for intermediate activations
tol = 0.1
ok  = all(d < tol for d in [diff0, diff1, diff2])
print(f"Correctness (tol={tol}): {'PASS ✅' if ok else 'FAIL ❌'}")

# ── Benchmark TRT ────────────────────────────────────────────────────────────
print(f"\nBenchmarking TRT ({N_BENCH} runs) ...")
times_trt = []
for _ in range(N_BENCH):
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    trt_infer()
    times_trt.append((time.perf_counter() - t0) * 1000)

# ── Benchmark PyTorch ────────────────────────────────────────────────────────
print(f"Benchmarking PyTorch ({N_BENCH} runs) ...")
times_pt = []
with torch.no_grad():
    for _ in range(N_BENCH):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        wrapper(dummy)
        torch.cuda.synchronize()
        times_pt.append((time.perf_counter() - t0) * 1000)

trt_ms = np.mean(times_trt)
pt_ms  = np.mean(times_pt)
print(f"\n{'='*50}")
print(f"TRT FP16:      {trt_ms:.1f} ± {np.std(times_trt):.1f} ms  ({1000/trt_ms:.1f} fps)")
print(f"PyTorch FP32:  {pt_ms:.1f} ± {np.std(times_pt):.1f} ms  ({1000/pt_ms:.1f} fps)")
print(f"Speedup:       {pt_ms/trt_ms:.2f}×")
print(f"{'='*50}")
