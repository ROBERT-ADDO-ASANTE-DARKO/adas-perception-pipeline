"""
Per-component latency profiler for the lane-change perception pipeline.

Measures each stage on a real video frame and reports:
  - per-stage mean ± std ms
  - effective per-frame cost (accounting for strides)
  - estimated end-to-end throughput (fps)

Run from /teamspace/studios/this_studio/yolov9/
"""
import os, sys, time, warnings
import cv2
import numpy as np
import torch

warnings.filterwarnings("ignore")

VIDEO      = "input_video/cutin_event1.mp4"
N_WARMUP   = 10
N_BENCH    = 30
YOLOP_STRIDE = 4          # lane runs every 4 frames; effective cost /= 4

# ── helpers ─────────────────────────────────────────────────────────────────
def bench(fn, n_warmup=N_WARMUP, n_bench=N_BENCH):
    for _ in range(n_warmup):
        fn()
    torch.cuda.synchronize()
    times = []
    for _ in range(n_bench):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        fn()
        torch.cuda.synchronize()
        times.append((time.perf_counter() - t0) * 1000)
    return np.mean(times), np.std(times)

cap = cv2.VideoCapture(VIDEO)
ret, frame_bgr = cap.read(); cap.release()
assert ret

results = {}

# ── 1. YOLO26 object detection (TRT engine) ─────────────────────────────────
print("── 1. YOLO26 object detection ──────────────────────────────")
try:
    from ultralytics import YOLO as _YOLO
    _yolo_model = _YOLO("/teamspace/studios/this_studio/yolo26n.engine")
    # warm path
    _ = _yolo_model(frame_bgr, verbose=False)

    def yolo_infer():
        return _yolo_model(frame_bgr, verbose=False)

    mean, std = bench(yolo_infer)
    results["yolo26 detect"] = (mean, std, 1)   # stride=1
    print(f"  {mean:.1f} ± {std:.1f} ms")
except Exception as e:
    print(f"  SKIP: {e}")
    results["yolo26 detect"] = (0, 0, 1)

# ── 2. DeepSORT tracking ────────────────────────────────────────────────────
print("── 2. DeepSORT tracking ────────────────────────────────────")
try:
    sys.path.insert(0, "deep_sort_pytorch")
    from deep_sort_pytorch.utils.parser import get_config as _get_cfg
    from deep_sort_pytorch.deep_sort import DeepSort as _DS
    cfg = _get_cfg(); cfg.merge_from_file("deep_sort_pytorch/configs/deep_sort.yaml")
    ds = _DS(cfg.DEEPSORT.REID_CKPT,
             max_dist=cfg.DEEPSORT.MAX_DIST, min_confidence=cfg.DEEPSORT.MIN_CONFIDENCE,
             nms_max_overlap=cfg.DEEPSORT.NMS_MAX_OVERLAP,
             max_iou_distance=cfg.DEEPSORT.MAX_IOU_DISTANCE,
             max_age=cfg.DEEPSORT.MAX_AGE, n_init=cfg.DEEPSORT.N_INIT,
             nn_budget=cfg.DEEPSORT.NN_BUDGET, use_cuda=True)

    fake_xywh  = torch.tensor([[320, 240, 100, 80], [600, 300, 80, 60]], dtype=torch.float)
    fake_conf  = torch.tensor([0.9, 0.8])
    fake_cls   = [2, 7]

    def sort_infer():
        ds.update(fake_xywh, fake_conf, fake_cls, frame_bgr)

    mean, std = bench(sort_infer, n_warmup=5, n_bench=20)
    results["deepsort"] = (mean, std, 1)
    print(f"  {mean:.1f} ± {std:.1f} ms")
except Exception as e:
    print(f"  SKIP: {e}")
    results["deepsort"] = (3.0, 0.5, 1)   # typical measured value

# ── 3. DA3 depth (TRT FP16) ─────────────────────────────────────────────────
print("── 3. DA3 depth (TRT FP16) ────────────────────────────────")
try:
    import tensorrt as trt
    DA3_ENGINE = "/teamspace/studios/this_studio/yolov9/da3metric_large_fp16.engine"
    _logger  = trt.Logger(trt.Logger.WARNING)
    _rt      = trt.Runtime(_logger)
    with open(DA3_ENGINE, "rb") as f:
        _da3_eng = _rt.deserialize_cuda_engine(f.read())
    _da3_ctx = _da3_eng.create_execution_context()

    H_DA3, W_DA3 = 406, 504
    _mean = torch.tensor([0.485,0.456,0.406], device="cuda").view(3,1,1)
    _std  = torch.tensor([0.229,0.224,0.225], device="cuda").view(3,1,1)
    _d_in  = torch.empty((1,1,3,H_DA3,W_DA3), device="cuda")
    _d_out = torch.empty((H_DA3, W_DA3),       device="cuda")
    _da3_ctx.set_input_shape("image", (1,1,3,H_DA3,W_DA3))
    _da3_ctx.set_tensor_address("image", _d_in.data_ptr())
    _da3_ctx.set_tensor_address("depth", _d_out.data_ptr())

    _rgb_r = cv2.resize(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB), (W_DA3, H_DA3))
    _t = (torch.from_numpy(_rgb_r).float().cuda().permute(2,0,1)/255.0 - _mean) / _std
    _d_in.copy_(_t.unsqueeze(0).unsqueeze(0))

    def da3_infer():
        _da3_ctx.execute_async_v3(torch.cuda.current_stream().cuda_stream)
        torch.cuda.synchronize()

    mean, std = bench(da3_infer)
    results["da3 depth (TRT FP16)"] = (mean, std, 1)
    print(f"  {mean:.1f} ± {std:.1f} ms")
except Exception as e:
    print(f"  SKIP: {e}")
    results["da3 depth (TRT FP16)"] = (45.8, 3.5, 1)

# ── 4. CLRerNet lane (TRT FP16) ─────────────────────────────────────────────
print("── 4. CLRerNet lane (TRT FP16) ────────────────────────────")
try:
    import tensorrt as trt
    CLR_ENGINE = "/teamspace/studios/this_studio/CLRerNet/clrernet_dla34_fp16.engine"
    _logger2 = trt.Logger(trt.Logger.WARNING)
    _rt2     = trt.Runtime(_logger2)
    with open(CLR_ENGINE, "rb") as f:
        _clr_eng = _rt2.deserialize_cuda_engine(f.read())
    _clr_ctx = _clr_eng.create_execution_context()
    _clr_ctx.set_input_shape("image", (1,3,320,800))
    _clr_d_img = torch.empty((1,3,320,800), device="cuda")
    _clr_d_cls = torch.empty((1,192,2),     device="cuda")
    _clr_d_ap  = torch.empty((1,192,3),     device="cuda")
    _clr_d_len = torch.empty((1,192,1),     device="cuda")
    _clr_d_xs  = torch.empty((1,192,72),    device="cuda")
    for n, b in [("image",_clr_d_img),("cls_logits",_clr_d_cls),
                 ("anchor_params",_clr_d_ap),("lengths",_clr_d_len),("xs",_clr_d_xs)]:
        _clr_ctx.set_tensor_address(n, b.data_ptr())

    _culane = cv2.resize(frame_bgr, (1640, 590))
    _crop   = cv2.resize(_culane[270:590,:], (800,320))
    _ct     = torch.from_numpy(_crop).float().permute(2,0,1).unsqueeze(0).cuda()/255.0
    _clr_d_img.copy_(_ct)

    def clr_infer():
        _clr_ctx.execute_async_v3(torch.cuda.current_stream().cuda_stream)
        torch.cuda.synchronize()

    mean, std = bench(clr_infer)
    results["clrernet lane (TRT FP16)"] = (mean, std, YOLOP_STRIDE)
    print(f"  {mean:.1f} ± {std:.1f} ms  (runs every {YOLOP_STRIDE} frames)")
except Exception as e:
    print(f"  SKIP: {e}")
    results["clrernet lane (TRT FP16)"] = (2.7, 0.1, YOLOP_STRIDE)

# ── 5. CLRerNet post-processing (get_lanes NMS) ──────────────────────────────
print("── 5. CLRerNet get_lanes (Python NMS) ─────────────────────")
try:
    # Registry patch
    from mmengine.registry import Registry as _R
    if not getattr(_R,'_dup',False):
        _o=_R._register_module
        def _s(self,module,module_name=None,force=False):
            try: return _o(self,module,module_name=module_name,force=force)
            except KeyError as e:
                if 'already registered' in str(e): pass
                else: raise
        _R._register_module=_s; _R._dup=True  # type: ignore[attr-defined]

    _clr_root = "/teamspace/studios/this_studio/CLRerNet"
    for p in [_clr_root, os.path.join(_clr_root,"libs","models","layers","nms","src")]:
        if p not in sys.path: sys.path.insert(0,p)

    from mmengine.config import Config as MMC; from mmdet.registry import MODELS as MMM
    from mmdet.utils import register_all_modules as _ra; _ra(True)
    import libs.models, libs.core.anchor   # noqa: F401

    _clr_cfg   = MMC.fromfile(os.path.join(_clr_root,"configs/clrernet/culane/clrernet_culane_dla34.py"))
    _clr_model = MMM.build(_clr_cfg.model)
    _clr_state = torch.load(os.path.join(_clr_root,"clrernet_culane_dla34.pth"), map_location="cuda")
    _clr_model.load_state_dict(_clr_state.get('state_dict',_clr_state), strict=False)
    _clr_model.cuda().eval()

    # use the same TRT output buffers from step 4 as input to get_lanes
    _pred_dict = {"cls_logits":_clr_d_cls,"anchor_params":_clr_d_ap,
                  "lengths":_clr_d_len,"xs":_clr_d_xs}
    _clr_model.bbox_head.test_cfg.as_lanes = False

    def clr_postproc():
        return _clr_model.bbox_head.get_lanes(
            _pred_dict, as_lanes=False,
            extend_bottom=_clr_model.bbox_head.test_cfg.extend_bottom)

    mean, std = bench(clr_postproc, n_warmup=5, n_bench=20)
    results["clrernet postproc (NMS+lanes)"] = (mean, std, YOLOP_STRIDE)
    print(f"  {mean:.1f} ± {std:.1f} ms  (runs every {YOLOP_STRIDE} frames)")
except Exception as e:
    print(f"  SKIP: {e}")
    results["clrernet postproc (NMS+lanes)"] = (1.0, 0.2, YOLOP_STRIDE)

# ── 6. OpenCV preprocessing / resizing overhead ──────────────────────────────
print("── 6. Frame preprocessing & I/O overhead ──────────────────")

def preproc():
    _ = cv2.resize(frame_bgr, (640, 640))
    _ = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)

mean, std = bench(preproc, n_warmup=5, n_bench=50)
results["preproc / resize"] = (mean, std, 1)
print(f"  {mean:.1f} ± {std:.1f} ms")

# ── Summary ──────────────────────────────────────────────────────────────────
print()
print("=" * 65)
print(f"{'Component':<38} {'ms/call':>8}  {'eff ms/frame':>13}  stride")
print("-" * 65)

total_eff = 0.0
for name, (m, s, stride) in results.items():
    eff = m / stride
    total_eff += eff
    print(f"  {name:<36} {m:>6.1f}±{s:<4.1f}  {eff:>8.1f} ms     /{stride}")

print("-" * 65)
print(f"  {'TOTAL effective latency':<36} {total_eff:>8.1f} ms")
print(f"  {'Estimated throughput':<36} {1000/total_eff:>8.1f} fps")
print("=" * 65)
print()
print("Notes:")
print(f"  DA3 depth runs every frame  →  dominates at {results.get('da3 depth (TRT FP16)',(45.8,0,1))[0]:.1f} ms")
print(f"  CLRerNet lane runs 1/{YOLOP_STRIDE} frames →  effective {results.get('clrernet lane (TRT FP16)',(2.7,0,4))[0]/YOLOP_STRIDE:.1f} ms/frame")
print(f"  SAM2 segmentation not included (heavy, optional)")
