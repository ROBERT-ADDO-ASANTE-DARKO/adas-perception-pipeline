"""
Validate ONNX model against PyTorch and benchmark with ORT CUDA EP.
"""
import time
import cv2
import numpy as np
import torch
import onnxruntime as ort
from PIL import Image
from depth_anything_3.api import DepthAnything3
import types

VIDEO  = "input_video/cutin_event1.mp4"
ONNX   = "da3metric_large.onnx"
N_WARMUP, N_BENCH = 3, 10

# --- Load one real frame and preprocess it the same way DA3 does ---
cap = cv2.VideoCapture(VIDEO)
ret, frame_bgr = cap.read()
cap.release()

# Replicate InputProcessor steps manually:
#   1. upper_bound_resize to process_res=504
#   2. round H,W to nearest multiple of PATCH_SIZE=14
#   3. ImageNet normalise → float32 tensor (1, 1, 3, H, W)
import torchvision.transforms as T

def preprocess(bgr_frame, process_res=504, patch_size=14):
    rgb = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2RGB)
    h, w = rgb.shape[:2]
    scale = process_res / max(h, w)
    nh, nw = int(h * scale), int(w * scale)
    nh = round(nh / patch_size) * patch_size
    nw = round(nw / patch_size) * patch_size
    rgb_r = cv2.resize(rgb, (nw, nh), interpolation=cv2.INTER_LINEAR)
    tensor = torch.from_numpy(rgb_r).float().permute(2, 0, 1) / 255.0
    norm = T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    tensor = norm(tensor)                          # (3, H, W)
    return tensor.unsqueeze(0).unsqueeze(0)        # (1, 1, 3, H, W)

img_tensor = preprocess(frame_bgr)
print(f"Input tensor shape: {img_tensor.shape}  range: [{img_tensor.min():.2f}, {img_tensor.max():.2f}]")

# --- PyTorch reference ---
print("\nLoading PyTorch DA3METRIC-LARGE ...")
da3 = DepthAnything3.from_pretrained("depth-anything/DA3METRIC-LARGE")
da3 = da3.to("cuda").eval()
da3.model._process_mono_sky_estimation = types.MethodType(lambda self, o: o, da3.model)

from export_da3_onnx import DA3DepthWrapper
pt_wrapper = DA3DepthWrapper(da3.model).cuda().eval()

img_cuda = img_tensor.cuda()
with torch.no_grad():
    pt_depth = pt_wrapper(img_cuda).cpu().numpy()
print(f"PyTorch depth: shape={pt_depth.shape}  p50={np.median(pt_depth):.2f}m  max={pt_depth.max():.2f}m")

# --- ONNX Runtime (CUDA EP) ---
print(f"\nLoading ONNX model with CUDA EP ...")
sess_opts = ort.SessionOptions()
sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
sess = ort.InferenceSession(ONNX, sess_opts,
                            providers=["CUDAExecutionProvider", "CPUExecutionProvider"])
print(f"  Active provider: {sess.get_providers()}")

img_np = img_tensor.numpy()

# Warmup
print(f"Warming up ({N_WARMUP} runs) ...")
for _ in range(N_WARMUP):
    ort_depth = sess.run(["depth"], {"image": img_np})[0]

# Numerical check
max_diff = np.abs(ort_depth - pt_depth).max()
mean_diff = np.abs(ort_depth - pt_depth).mean()
print(f"\nNumerical check vs PyTorch:")
print(f"  Max abs diff:  {max_diff:.4f} m")
print(f"  Mean abs diff: {mean_diff:.4f} m")
print(f"  ORT depth p50: {np.median(ort_depth):.2f}m  max: {ort_depth.max():.2f}m")

# Benchmark
print(f"\nBenchmarking ORT CUDA ({N_BENCH} frames) ...")
times = []
for _ in range(N_BENCH):
    t0 = time.perf_counter()
    sess.run(["depth"], {"image": img_np})
    times.append(time.perf_counter() - t0)

print(f"\n{'='*50}")
print(f"ORT CUDA EP:  {np.mean(times)*1000:.1f} ± {np.std(times)*1000:.1f} ms/frame  ({1/np.mean(times):.2f} fps)")
print(f"PyTorch FP32: ~392 ms/frame  (2.55 fps)  [from earlier benchmark]")
print(f"Speedup vs PyTorch: {392 / (np.mean(times)*1000):.2f}×")
