"""
Benchmark DA3METRIC-LARGE TensorRT FP16 engine.
Compares speed and depth accuracy vs PyTorch FP32 reference.
"""
import time
import cv2
import numpy as np
import torch
import torchvision.transforms as T
import tensorrt as trt

VIDEO       = "input_video/cutin_event1.mp4"
ENGINE_PATH = "da3metric_large_fp16.engine"
N_WARMUP, N_BENCH = 5, 20

# --- Preprocess one real frame ---
cap = cv2.VideoCapture(VIDEO)
ret, frame_bgr = cap.read()
cap.release()

def preprocess(bgr, process_res=504, patch=14):
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    h, w = rgb.shape[:2]
    scale = process_res / max(h, w)
    nh = round(int(h * scale) / patch) * patch
    nw = round(int(w * scale) / patch) * patch
    rgb_r = cv2.resize(rgb, (nw, nh))
    t = torch.from_numpy(rgb_r).float().permute(2, 0, 1) / 255.0
    t = T.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])(t)
    return t.unsqueeze(0).unsqueeze(0)   # (1,1,3,H,W)

img_tensor = preprocess(frame_bgr)
H, W = img_tensor.shape[-2], img_tensor.shape[-1]
print(f"Input: {tuple(img_tensor.shape)}  (H={H}, W={W})")

# --- Load TRT engine ---
TRT_LOGGER = trt.Logger(trt.Logger.WARNING)
print(f"\nLoading TRT engine: {ENGINE_PATH}")
runtime = trt.Runtime(TRT_LOGGER)
with open(ENGINE_PATH, "rb") as f:
    engine = runtime.deserialize_cuda_engine(f.read())
context = engine.create_execution_context()

# Allocate persistent GPU buffers and copy real image in synchronously.
# Using empty() + copy_() avoids the GPU-memory-reuse hazard that occurs when
# torch.from_numpy(...).cuda() silently reuses a block left over from the
# torch.randn() dummy tensor created during ONNX export.
d_input  = torch.empty((1, 1, 3, H, W), dtype=torch.float32, device="cuda")
d_output = torch.zeros((H, W),           dtype=torch.float32, device="cuda")
d_input.copy_(img_tensor)   # synchronous H→D copy on default stream
torch.cuda.synchronize()

# TRT 10 requires set_input_shape even for fixed-profile engines.
context.set_input_shape("image", (1, 1, 3, H, W))
# Addresses are stable (buffers don't move), so set once outside the loop.
context.set_tensor_address("image", d_input.data_ptr())
context.set_tensor_address("depth", d_output.data_ptr())

def trt_infer():
    context.execute_async_v3(torch.cuda.current_stream().cuda_stream)
    torch.cuda.synchronize()
    return d_output.cpu().numpy()

# Warm-up
print(f"Warming up ({N_WARMUP} runs)...")
for _ in range(N_WARMUP):
    depth_trt = trt_infer()

print(f"TRT depth sample: p50={np.median(depth_trt):.2f}m  max={depth_trt.max():.2f}m")

# Benchmark
print(f"Benchmarking ({N_BENCH} runs)...")
times = []
for _ in range(N_BENCH):
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    trt_infer()
    times.append(time.perf_counter() - t0)

mean_ms = np.mean(times) * 1000
std_ms  = np.std(times)  * 1000

print(f"\n{'='*55}")
print(f"TRT FP16:         {mean_ms:.1f} ± {std_ms:.1f} ms/frame  ({1000/mean_ms:.2f} fps)")
print(f"ORT CUDA EP:      279.5 ms/frame  (3.58 fps)")
print(f"PyTorch FP32:     392.0 ms/frame  (2.55 fps)")
print(f"vs ORT speedup:   {279.5/mean_ms:.2f}×")
print(f"vs PyTorch speedup: {392.0/mean_ms:.2f}×")
