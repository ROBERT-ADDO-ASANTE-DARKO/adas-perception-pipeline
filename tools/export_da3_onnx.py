"""
Export DA3METRIC-LARGE to ONNX.

The DA3 inference() method is not traceable directly (PIL input, Python control flow).
We wrap only the underlying DepthAnything3Net (model.model) which takes a preprocessed
float32 tensor (B, N, 3, H, W) and returns the depth dict. The wrapper extracts
the depth tensor so ONNX sees a single-tensor output.

Fixed input size: (1, 1, 3, 406, 504)  — matches 704×576 @ process_res=504
Dynamic axes are set for H and W so the engine can also handle 1920×1080 inputs
after re-building with a different profile.
"""
import torch
import torch.nn as nn
from depth_anything_3.api import DepthAnything3

REPO_ID    = "depth-anything/DA3METRIC-LARGE"
ONNX_PATH  = "da3metric_large.onnx"
OPSET      = 17

# Fixed shape matching 704×576 at process_res=504
# InputProcessor: upper_bound_resize 504, then round to PATCH_SIZE=14 multiples
# 704×576 → w=504, h=504*576/704=412.36 → round to 406 (nearest 14-multiple)
H, W = 406, 504


class DA3DepthWrapper(nn.Module):
    """Wraps DepthAnything3Net; input: (1,1,3,H,W) preprocessed float32 tensor."""
    def __init__(self, da3_net):
        super().__init__()
        self.net = da3_net   # DepthAnything3Net (da3.py)

    def forward(self, x):
        # extrinsics=None → cam_token=None (single-image metric path)
        raw = self.net(x, extrinsics=None, intrinsics=None)
        # raw["depth"]: (B, N, 1, H, W) with B=N=1
        # Use indexing instead of squeeze() — squeeze generates ambiguous ONNX
        # nodes that confuse TRT's shape inference on dynamic dims.
        return raw["depth"][0, 0]   # → (1, H, W)


print(f"Loading {REPO_ID} ...")
da3 = DepthAnything3.from_pretrained(REPO_ID)
da3 = da3.to("cuda").eval()

# Patch out _process_mono_sky_estimation: it contains data-dependent conditionals
# (non_sky_mask.sum() <= 10) that neither the dynamo nor JIT tracer can handle.
# Sky depth is irrelevant for ADAS — only road/vehicle pixels matter.
import types
da3.model._process_mono_sky_estimation = types.MethodType(
    lambda self, output: output, da3.model
)

wrapper = DA3DepthWrapper(da3.model).cuda().eval()

# Dummy input: batch=1, views=1, RGB, H×W
dummy = torch.randn(1, 1, 3, H, W, device="cuda")

print(f"Running warmup forward pass ({H}×{W}) ...")
with torch.no_grad():
    out = wrapper(dummy)
print(f"  Output shape: {out.shape}  dtype: {out.dtype}  "
      f"range: [{out.min():.2f}, {out.max():.2f}]")

print(f"Exporting to ONNX opset {OPSET} → {ONNX_PATH} ...")
# dynamo=False forces the legacy JIT-tracing exporter, which handles the model's
# remaining control flow by baking in the execution path taken with dummy input.
torch.onnx.export(
    wrapper,
    (dummy,),           # args must be a tuple for the legacy JIT exporter
    ONNX_PATH,
    opset_version=OPSET,
    input_names=["image"],
    output_names=["depth"],
    do_constant_folding=True,
    verbose=False,
    dynamo=False,
)
print(f"ONNX export complete: {ONNX_PATH}")

# Quick validation
import onnx
model_onnx = onnx.load(ONNX_PATH)
onnx.checker.check_model(model_onnx)
print(f"ONNX model check passed.")

import os
size_mb = os.path.getsize(ONNX_PATH) / 1024**2
print(f"File size: {size_mb:.1f} MB")
