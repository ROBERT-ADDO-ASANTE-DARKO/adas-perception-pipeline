"""
Experiment: Does SAM 2 masking improve 3D bounding box accuracy?

Methodology
-----------
For each of 5 video frames, for each detected vehicle:

  Condition A — Standard (current pipeline):
    depth sampled from the middle-band crop of the bounding box.

  Condition B — SAM 2 masked:
    same depth map, but non-vehicle pixels zeroed before sampling,
    so estimate_box only sees confirmed vehicle depth values.

Metrics (no LiDAR ground truth → proxy metrics):
  1. Depth z         — the estimated distance in metres.
  2. Δz              — difference between conditions (meters shifted).
  3. Dimensional plausibility — Euclidean distance of (w,h,l) from KITTI class prior.
  4. Reprojection IoU — the 3D box projected back to 2D vs. the original detection box.
                        A perfectly fitting 3D box → IoU ~ 1.0.

Output
------
  yolov9/box3d_comparison/  — one panel image per frame.
"""

import sys, math
from pathlib import Path
from collections import defaultdict

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from transformers import DPTFeatureExtractor, DPTForDepthEstimation
from ultralytics.models.sam import SAM   # type: ignore[attr-defined]
from ultralytics.models.yolo import YOLO # type: ignore[attr-defined]

# ── Inline dependencies from lane_change_perception ─────────────────────────
REPO = Path(__file__).resolve().parent.parent  # repo root

class YawKalman:
    def __init__(self):
        self.kf = cv2.KalmanFilter(2, 1)
        self.kf.transitionMatrix    = np.array([[1, 1], [0, 1]], dtype=np.float32)
        self.kf.measurementMatrix   = np.array([[1, 0]], dtype=np.float32)
        self.kf.processNoiseCov     = np.array([[1e-3, 0], [0, 1e-4]], dtype=np.float32)
        self.kf.measurementNoiseCov = np.array([[1e-2]], dtype=np.float32)
        self.kf.errorCovPost        = np.eye(2, dtype=np.float32) * 0.1
        self.kf.statePost           = np.zeros((2, 1), dtype=np.float32)
    def predict(self): return float(self.kf.predict()[0])
    def correct(self, yaw):
        yaw = (yaw + np.pi) % (2 * np.pi) - np.pi
        return float(self.kf.correct(np.array([[yaw]], dtype=np.float32))[0])

class PositionKalman:
    def __init__(self):
        self.kf = cv2.KalmanFilter(4, 2)
        self.kf.transitionMatrix    = np.array([[1,0,1,0],[0,1,0,1],[0,0,1,0],[0,0,0,1]], dtype=np.float32)
        self.kf.measurementMatrix   = np.array([[1,0,0,0],[0,1,0,0]], dtype=np.float32)
        self.kf.processNoiseCov     = np.eye(4, dtype=np.float32) * 1e-2
        self.kf.measurementNoiseCov = np.eye(2, dtype=np.float32) * 1e-1
        self.kf.errorCovPost        = np.eye(4, dtype=np.float32) * 0.1
        self.kf.statePost           = np.zeros((4, 1), dtype=np.float32)
    def predict(self): pred = self.kf.predict(); return int(pred[0]), int(pred[1])
    def correct(self, x, y):
        c = self.kf.correct(np.array([[x],[y]], dtype=np.float32))
        return int(c[0]), int(c[1])

# Import only BBox3DEstimator by surgically exec-ing just the class block
import ast, textwrap
_src = Path(REPO / "lane_change_perception.py").read_text()
_tree = ast.parse(_src)
_cls_node = next(n for n in ast.walk(_tree)
                 if isinstance(n, ast.ClassDef) and n.name == "Stabilized3DBoundingBox")
_cls_src = textwrap.dedent(ast.get_source_segment(_src, _cls_node))
_ns = {"np": np, "math": math, "defaultdict": defaultdict,
       "deque": __import__("collections").deque,
       "YawKalman": YawKalman, "PositionKalman": PositionKalman}
exec(compile(_cls_src, "<Stabilized3DBoundingBox>", "exec"), _ns)
BBox3DEstimator = _ns["Stabilized3DBoundingBox"]

# ── Config ────────────────────────────────────────────────────────────────────
VIDEO_PATH   = REPO / "highway_drive.mp4"
YOLO_WEIGHTS = REPO / "yolo11n.pt"
SAM_WEIGHTS  = REPO / "sam2_s.pt"
OUT_DIR      = REPO / "box3d_comparison"
N_FRAMES     = 5
VEHICLE_CLS  = {2: "car", 3: "motorcycle", 5: "bus", 7: "truck"}
DEVICE       = "cuda" if torch.cuda.is_available() else "cpu"
OUT_DIR.mkdir(exist_ok=True)

# ── Depth model ───────────────────────────────────────────────────────────────
print("Loading Intel DPT depth model...")
dpt_proc  = DPTFeatureExtractor.from_pretrained("Intel/dpt-large")
dpt_model: DPTForDepthEstimation = DPTForDepthEstimation.from_pretrained(  # type: ignore[assignment]
    "Intel/dpt-large").to(DEVICE)
dpt_model.eval()

def estimate_depth(bgr: np.ndarray) -> np.ndarray:
    pil = Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    inp = {k: v.to(DEVICE) for k, v in dpt_proc(images=pil, return_tensors="pt").items()}
    with torch.no_grad():
        pred = dpt_model(**inp).predicted_depth
        if pred.ndim == 3:
            pred = pred.unsqueeze(1)
    return F.interpolate(pred, size=bgr.shape[:2], mode="bicubic",
                         align_corners=False).squeeze().cpu().numpy().astype(np.float32)

# ── Detection + segmentation models ──────────────────────────────────────────
print("Loading YOLO + SAM 2...")
yolo = YOLO(str(YOLO_WEIGHTS))
sam  = SAM(str(SAM_WEIGHTS))

# ── Helpers ───────────────────────────────────────────────────────────────────
def get_sam_mask(masks_obj, idx, shape):
    if masks_obj is None or idx >= len(masks_obj):
        return None
    m    = masks_obj[idx]
    data = m.data if hasattr(m, "data") else m
    raw  = data.cpu().numpy().squeeze() if isinstance(data, torch.Tensor) else np.array(data).squeeze()
    arr  = raw.astype(bool)
    if arr.shape != shape:
        arr = cv2.resize(arr.astype(np.uint8), (shape[1], shape[0]),
                         interpolation=cv2.INTER_NEAREST).astype(bool)
    return arr

def reprojection_iou(corners_2d, det_box, frame_shape):
    """IoU between the axis-aligned bbox of projected 3D corners and the 2D detection."""
    H, W = frame_shape[:2]
    corners_2d = np.clip(corners_2d, [0, 0], [W-1, H-1])
    px1, py1 = corners_2d.min(axis=0)
    px2, py2 = corners_2d.max(axis=0)
    dx1, dy1, dx2, dy2 = det_box
    ix1, iy1 = max(px1, dx1), max(py1, dy1)
    ix2, iy2 = min(px2, dx2), min(py2, dy2)
    inter = max(0, ix2-ix1) * max(0, iy2-iy1)
    proj_area = (px2-px1) * (py2-py1)
    det_area  = (dx2-dx1) * (dy2-dy1)
    union = proj_area + det_area - inter
    return inter / union if union > 0 else 0.0

def dim_plausibility(box, class_id, CLASS_DIMS, DEFAULT_DIMS):
    """Euclidean distance of (w,h,l) from KITTI class prior — lower is better."""
    ph, pw, pl = CLASS_DIMS.get(class_id, DEFAULT_DIMS)
    return math.sqrt((box['w']-pw)**2 + (box['h']-ph)**2 + (box['l']-pl)**2)

def draw_wireframe(img, corners_2d, color, thickness=2):
    """Draw KITTI-style 3D box wireframe given 8 projected corners."""
    def line(a, b):
        cv2.line(img, tuple(corners_2d[a]), tuple(corners_2d[b]), color, thickness)
    # Bottom face
    for i in range(4):
        line(i, (i+1) % 4)
    # Top face
    for i in range(4, 8):
        line(i, 4 + (i-4+1) % 4)
    # Verticals
    for i in range(4):
        line(i, i+4)

def draw_label(img, pt, text, color):
    cv2.putText(img, text, pt, cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0,0,0), 3)
    cv2.putText(img, text, pt, cv2.FONT_HERSHEY_SIMPLEX, 0.42, color, 1)

# ── Sample frames ─────────────────────────────────────────────────────────────
cap   = cv2.VideoCapture(str(VIDEO_PATH))
total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
fps   = cap.get(cv2.CAP_PROP_FPS)
step  = max(1, total // (N_FRAMES + 1))
frames = {}
for i in range(N_FRAMES):
    idx = step * (i + 1)
    cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
    ok, fr = cap.read()
    if ok:
        frames[idx] = fr
cap.release()
print(f"Sampled {len(frames)} frames ({total} total, {fps:.1f} fps)\n")

# ── Experiment ────────────────────────────────────────────────────────────────
SEP = "─" * 100
all_results = []

for frame_num, (fidx, frame) in enumerate(frames.items(), 1):
    H, W = frame.shape[:2]
    print(f"{SEP}")
    print(f"Frame {frame_num}/5  (index {fidx},  t={fidx/fps:.1f}s)")
    print(SEP)

    depth_map = estimate_depth(frame)

    # Fresh estimators per frame (no temporal history leaking between conditions)
    est_std = BBox3DEstimator()   # standard depth sampling
    est_sam = BBox3DEstimator()   # SAM 2 masked depth sampling

    # Detections
    det  = yolo(frame, verbose=False)[0]
    boxes, classes = [], []
    if det.boxes is not None:
        for box in det.boxes:
            cls = int(box.cls[0])
            if cls in VEHICLE_CLS:
                boxes.append(list(map(int, box.xyxy[0].tolist())))
                classes.append(cls)

    if not boxes:
        print("  No vehicles — skipping.\n")
        continue

    # SAM 2 masks
    sam_res  = sam.predict(frame, bboxes=boxes, verbose=False)
    sam_masks = sam_res[0].masks

    print(f"  Detected {len(boxes)} vehicle(s): {[VEHICLE_CLS[c] for c in classes]}\n")
    header = (f"  {'Obj':<5} {'Class':<12} {'Cond':<8} "
              f"{'z(m)':>7} {'w(m)':>6} {'h(m)':>6} {'l(m)':>7} "
              f"{'Dim-err':>8} {'Reproj-IoU':>11}")
    print(header)
    print("  " + "─" * (len(header) - 2))

    frame_vis_std = frame.copy()
    frame_vis_sam = frame.copy()

    for j, (box, cls) in enumerate(zip(boxes, classes)):
        label = VEHICLE_CLS[cls]
        track_id = j  # synthetic track id per frame

        # ── Condition A: standard ────────────────────────────────────────────
        box_a = est_std.estimate_box(box, depth_map, cls, track_id)

        # ── Condition B: SAM 2 masked depth ──────────────────────────────────
        mask = get_sam_mask(sam_masks, j, (H, W))
        if mask is not None and mask.any():
            masked_depth = depth_map.copy()
            masked_depth[~mask] = 0.0          # zero out background pixels
        else:
            masked_depth = depth_map            # no mask → identical to standard

        box_b = est_sam.estimate_box(box, masked_depth, cls, track_id)

        # ── Metrics ──────────────────────────────────────────────────────────
        CD = est_std.CLASS_DIMS
        DD = est_std.DEFAULT_DIMS

        def row(tag, bx, color):
            if bx is None:
                print(f"  {j:<5} {label:<12} {tag:<8}  (box estimation failed)")
                return None, 0.0
            dp  = dim_plausibility(bx, cls, CD, DD)
            c3d = est_std.box_to_corners_3d(bx)
            c2d = est_std.project_3d_to_2d(c3d)
            iou = reprojection_iou(c2d, box, (H, W))
            print(f"  {j:<5} {label:<12} {tag:<8} "
                  f"{bx['z']:>7.2f} {bx['w']:>6.2f} {bx['h']:>6.2f} {bx['l']:>7.2f} "
                  f"{dp:>8.3f} {iou:>11.4f}")
            draw_wireframe(frame_vis_std if tag == 'std' else frame_vis_sam, c2d, color)
            x1, y1, x2, y2 = box
            draw_label(frame_vis_std if tag == 'std' else frame_vis_sam,
                       (x1, y2 + 14),
                       f"z={bx['z']:.1f}m iou={iou:.2f}", color)
            return bx, iou

        clr_std = (0, 80, 255)    # red-orange for standard
        clr_sam = (0, 230, 80)    # green for SAM 2

        bx_a, iou_a = row('std', box_a, clr_std)
        bx_b, iou_b = row('sam2', box_b, clr_sam)

        if bx_a and bx_b:
            dz   = bx_b['z'] - bx_a['z']
            ddim = dim_plausibility(bx_b, cls, CD, DD) - dim_plausibility(bx_a, cls, CD, DD)
            diou = iou_b - iou_a
            print(f"  {'':5} {'':12} {'Δ':<8} "
                  f"{dz:>+7.2f} {'':>6} {'':>6} {'':>7} "
                  f"{ddim:>+8.3f} {diou:>+11.4f}  "
                  f"{'▲ SAM better' if diou > 0.005 else ('▼ std better' if diou < -0.005 else '≈ equal')}")
            all_results.append(dict(
                frame=frame_num, obj=j, label=label,
                z_std=bx_a['z'], z_sam=bx_b['z'], dz=dz,
                dim_std=dim_plausibility(bx_a, cls, CD, DD),
                dim_sam=dim_plausibility(bx_b, cls, CD, DD),
                iou_std=iou_a, iou_sam=iou_b,
            ))
        print()

    # ── Visualisation: side-by-side panel ────────────────────────────────────
    # Draw 2D detection boxes on both panels for reference
    for i, (bx, cl) in enumerate(zip(boxes, classes)):
        color = (200, 200, 200)
        x1, y1, x2, y2 = bx
        for vis in (frame_vis_std, frame_vis_sam):
            cv2.rectangle(vis, (x1, y1), (x2, y2), color, 1)

    def add_title(img, txt, color):
        cv2.rectangle(img, (0, 0), (320, 34), (15, 15, 15), -1)
        cv2.putText(img, txt, (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.72, color, 2)

    add_title(frame_vis_std, "Standard depth sampling", clr_std)
    add_title(frame_vis_sam, "SAM 2 masked depth",      clr_sam)

    panel = np.concatenate([frame_vis_std, frame_vis_sam], axis=1)

    # Metrics legend strip
    legend_h = 32
    legend   = np.full((legend_h, panel.shape[1], 3), 20, dtype=np.uint8)
    cv2.putText(legend,
                "Metrics: z=estimated distance  |  Dim-err=deviation from KITTI prior  "
                "|  Reproj-IoU=how well 3D box projects back onto 2D detection",
                (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (180, 180, 180), 1)
    canvas = np.concatenate([panel, legend], axis=0)

    out_path = OUT_DIR / f"frame_{frame_num:02d}_idx{fidx}.jpg"
    cv2.imwrite(str(out_path), canvas, [cv2.IMWRITE_JPEG_QUALITY, 93])
    print(f"  Saved → {out_path}\n")

# ── Summary ───────────────────────────────────────────────────────────────────
print(SEP)
print("SUMMARY")
print(SEP)
if all_results:
    n = len(all_results)
    avg = lambda k: np.mean([r[k] for r in all_results])
    sam_better_iou = sum(1 for r in all_results if r['iou_sam'] > r['iou_std'] + 0.005)
    sam_better_dim = sum(1 for r in all_results if r['dim_sam'] < r['dim_std'] - 0.01)
    print(f"  Objects evaluated        : {n}")
    print(f"  Avg z  — standard        : {avg('z_std'):.2f} m")
    print(f"  Avg z  — SAM 2           : {avg('z_sam'):.2f} m")
    print(f"  Avg |Δz|                 : {np.mean([abs(r['dz']) for r in all_results]):.3f} m")
    print(f"  Avg dim-error — standard : {avg('dim_std'):.4f} m")
    print(f"  Avg dim-error — SAM 2    : {avg('dim_sam'):.4f} m")
    print(f"  Avg reproj IoU — standard: {avg('iou_std'):.4f}")
    print(f"  Avg reproj IoU — SAM 2   : {avg('iou_sam'):.4f}")
    print(f"  SAM better reproj IoU    : {sam_better_iou}/{n}")
    print(f"  SAM better dim plausibility: {sam_better_dim}/{n}")
print(f"\nOutput images → {OUT_DIR.resolve()}")
print(SEP)
