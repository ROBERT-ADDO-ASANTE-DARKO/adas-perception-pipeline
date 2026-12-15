"""
clrernet_collision_experiment.py

Compares collision threat classifications under:
  A — YOLOP-style WIDE ego_lane_bounds  (CLRerNet bounds inflated ±40 % per side)
  B — CLRerNet TIGHT+WIDENED bounds     (CLRerNet lane lines + widened edge margins)

CLRerNet detects lane LINES at mid-perspective (~20-25 m), so its raw lane width
(~101-129 px) understates the near-field drivable width.  The edge zone uses
CLR_EDGE_MARGIN = 1.0 × lane_width on each side, restoring correct cut-in coverage.

Depth: Depth Anything V3 Metric (DA3) — returns absolute metric metres.

Three truck cut-in events in video-1749239504000-outside.mp4:
  Event 1  frame  56  (t=3.7 s)
  Event 2  frame 1776 (t=118.4 s)
  Event 3  frame 2588 (t=172.5 s)

Run from: /teamspace/studios/this_studio/yolov9/
Output:   yolov9/clrernet_collision_comparison/
"""

import os, sys, tempfile
from collections import deque
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image

# ── paths ─────────────────────────────────────────────────────────────────────
_YOLOV9  = Path(__file__).resolve().parent.parent  # repo root
_ROOT    = _YOLOV9.parent
_CLRNET  = _ROOT / "CLRerNet"

VIDEO        = _YOLOV9 / "video-1749239504000-outside.mp4"
YOLO_WEIGHTS = _YOLOV9 / "yolo11n.pt"
CLR_CFG      = _CLRNET / "configs/clrernet/culane/clrernet_culane_dla34.py"
CLR_CKPT     = _CLRNET / "clrernet_culane_dla34.pth"
OUT_DIR      = _YOLOV9 / "clrernet_collision_comparison"
OUT_DIR.mkdir(exist_ok=True)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
FPS    = 15.0

# ── events (frame window must give ≥ 5 frames before cut-in for velocity) ───
EVENTS = [
    {"name": "Event_1", "cut_in": 56,   "window": (20,   75)},
    {"name": "Event_2", "cut_in": 1776, "window": (1740, 1800)},
    {"name": "Event_3", "cut_in": 2588, "window": (2550, 2610)},
]
VEHICLE_CLS   = {2: "car", 3: "motorcycle", 5: "bus", 7: "truck"}
YOLOP_INFLATE   = 0.40   # fraction of lane_width added to each side for YOLOP sim
CLR_EDGE_MARGIN = 1.00   # factor × lane_width added to each side for CLRerNet edge zone
                          # (compensates for perspective narrowing in mid-field detection)

# ── collision thresholds (mirrors CollisionDetectionSystem) ──────────────────
CLOSE_RANGE  = 15.0  # m
MEDIUM_RANGE = 25.0  # m
MAX_THREAT   = 40.0  # m
THREAT_COLORS = {
    "critical": (0, 0, 255),
    "warning":  (0, 165, 255),
    "caution":  (0, 220, 220),
}


# ══════════════════════════════════════════════════════════════════════════════
# 1 — CLRerNet (standalone, no import from lane_change_perception.py)
# ══════════════════════════════════════════════════════════════════════════════
def _patch_mmengine_duplicates():
    try:
        from mmengine.registry import Registry as _R
        if getattr(_R, "_dup_patch", False):
            return
        _orig = _R._register_module

        def _safe(self, module, module_name=None, force=False):
            try:
                return _orig(self, module, module_name=module_name, force=force)
            except KeyError as e:
                if "already registered" in str(e):
                    pass
                else:
                    raise

        _R._register_module = _safe
        _R._dup_patch = True
    except Exception:
        pass


def _lanes_to_mask(lanes, img_shape, thickness=5):
    h, w = img_shape[:2]
    mask = np.zeros((h, w), dtype=np.uint8)
    for lane in lanes:
        pts = [
            (int(round(float(p[0]))), int(round(float(p[1]))))
            for p in lane
            if 0 <= p[0] < w and 0 <= p[1] < h
        ]
        for i in range(len(pts) - 1):
            cv2.line(mask, pts[i], pts[i + 1], 1, thickness)
    return mask


def _process_lane_mask(raw, target_shape):
    if not isinstance(raw, np.ndarray):
        raw = np.array(raw)
    binary = (raw >= 1).astype(np.uint8) * 255
    if binary.shape[:2] != target_shape[:2]:
        binary = cv2.resize(
            binary, (target_shape[1], target_shape[0]), interpolation=cv2.INTER_NEAREST
        )
    k = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, k)
    binary = cv2.dilate(binary, cv2.getStructuringElement(cv2.MORPH_RECT, (3, 5)))
    return binary


class CLRerNetDetector:
    CW, CH = 1640, 590   # CULane canonical size

    def __init__(self):
        _patch_mmengine_duplicates()

        if _CLRNET.exists() and str(_CLRNET) not in sys.path:
            sys.path.insert(0, str(_CLRNET))
        _nms_src = _CLRNET / "libs/models/layers/nms/src"
        if _nms_src.exists() and str(_nms_src) not in sys.path:
            sys.path.insert(0, str(_nms_src))

        from mmengine.config import Config as MMCfg
        from mmdet.registry import MODELS as MMModels
        from mmdet.utils import register_all_modules
        register_all_modules(init_default_scope=True)
        from libs.api.inference import inference_one_image

        self._infer = inference_one_image
        cfg = MMCfg.fromfile(str(CLR_CFG))
        self.model = MMModels.build(cfg.model)
        state = torch.load(str(CLR_CKPT), map_location=DEVICE)
        self.model.load_state_dict(state.get("state_dict", state), strict=False)
        self.model.cfg = cfg
        self.model.bbox_head.test_cfg.score_thr = 0.20
        self.model.to(DEVICE).eval()
        print("✅ CLRerNet loaded")

    def lane_mask(self, bgr):
        H, W = bgr.shape[:2]
        resized = cv2.resize(bgr, (self.CW, self.CH))
        with tempfile.NamedTemporaryFile(suffix=".jpg", delete=False) as tmp:
            tmp_path = tmp.name
        cv2.imwrite(tmp_path, resized)
        try:
            _, raw_lanes = self._infer(self.model, tmp_path)
        finally:
            os.unlink(tmp_path)

        sx, sy = W / self.CW, H / self.CH
        scaled = [[(x * sx, y * sy) for (x, y) in lane] for lane in raw_lanes]
        raw  = _lanes_to_mask(scaled, bgr.shape, thickness=5)
        mask = _process_lane_mask(raw, bgr.shape)
        return mask, scaled


# ══════════════════════════════════════════════════════════════════════════════
# 2 — Lane bounds from binary mask (histogram method from detect_lanes)
# ══════════════════════════════════════════════════════════════════════════════
def extract_bounds_from_mask(lane_mask):
    """Return (left_px, right_px) or None via column-sum histogram."""
    h, w = lane_mask.shape[:2]
    gray = cv2.cvtColor(lane_mask, cv2.COLOR_BGR2GRAY) if lane_mask.ndim == 3 else lane_mask
    _, binary = cv2.threshold(gray, 127, 255, cv2.THRESH_BINARY)
    if np.sum(binary) < 50:
        return None
    roi = binary[int(h * 0.30): int(h * 0.80), :]
    col_sums = np.sum(roi > 0, axis=0).astype(np.float32)
    smooth = np.convolve(col_sums, np.ones(5) / 5, mode="same")
    center = w // 2
    L, R = smooth[:center], smooth[center:]

    left_x = right_x = None
    if L.max() > 5:
        left_x = int(np.mean(np.where(L > L.max() * 0.5)[0]))
    if R.max() > 5:
        right_x = int(center + np.mean(np.where(R > R.max() * 0.5)[0]))

    if left_x is None and right_x is None:
        return None
    if left_x  is None: left_x  = max(0,     right_x - 380)
    if right_x is None: right_x = min(w - 1, left_x  + 380)
    return (left_x, right_x)


# ══════════════════════════════════════════════════════════════════════════════
# 3 — Depth estimation (Depth Anything V3 — metric, absolute metres)
# ══════════════════════════════════════════════════════════════════════════════
print("Loading Depth Anything V3 (metric)...")
from depth_anything_3.api import DepthAnything3 as _DA3Api
_da3 = _DA3Api.from_pretrained("depth-anything/DA3METRIC-LARGE").to(device=DEVICE).eval()


def estimate_depth_map(bgr):
    """Return a metric depth map (float32, metres) at the original frame resolution."""
    pil = Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    with torch.no_grad():
        pred = _da3.inference([pil])
        depth = pred.depth[0]
        if isinstance(depth, torch.Tensor):
            depth = depth.cpu().numpy().astype(np.float32)
        else:
            depth = np.array(depth, dtype=np.float32)
    if depth.shape != bgr.shape[:2]:
        depth = cv2.resize(depth, (bgr.shape[1], bgr.shape[0]),
                           interpolation=cv2.INTER_LINEAR)
    return depth


def sample_depth_box(depth_map, x1, y1, x2, y2):
    h, w = depth_map.shape[:2]
    cx = (x1 + x2) // 2
    sw = min(40, (x2 - x1) // 2)
    sh = min(20, (y2 - y1) // 4)
    ys, ye = max(0, y2 - sh), min(h, y2 + 3)
    xs, xe = max(0, cx - sw), min(w, cx + sw)
    patch = depth_map[ys:ye, xs:xe].flatten()
    valid = patch[(patch > 0.5) & (patch < 100)]
    return float(np.median(valid)) if len(valid) >= 5 else None


def depth_from_bbox_proxy(x1, y1, x2, y2, frame_w):
    """Rough metric depth when no DPT map is available."""
    h_px = max(1, y2 - y1)
    focal = frame_w * 0.85     # ~70° HFOV dashcam
    return max(1.0, focal * 1.5 / h_px)   # assume 1.5 m vehicle height


# ══════════════════════════════════════════════════════════════════════════════
# 4 — YOLO vehicle detector
# ══════════════════════════════════════════════════════════════════════════════
print("Loading YOLO...")
from ultralytics.models.yolo import YOLO as _YOLO
_yolo = _YOLO(str(YOLO_WEIGHTS))


def detect_vehicles(bgr):
    """Return list of {'box': [x1,y1,x2,y2], 'label': str}."""
    res = _yolo(bgr, verbose=False)[0]
    out = []
    if res.boxes is not None:
        for b in res.boxes:
            cls = int(b.cls[0])
            if cls in VEHICLE_CLS:
                out.append({
                    "box":   list(map(int, b.xyxy[0].tolist())),
                    "label": VEHICLE_CLS[cls],
                })
    return out


# ══════════════════════════════════════════════════════════════════════════════
# 5 — Simple IoU-based tracker (no DeepSORT dependency)
# ══════════════════════════════════════════════════════════════════════════════
class SimpleTracker:
    def __init__(self, max_history=12):
        self._next  = 0
        self._tracks = {}    # tid -> {'box', 'label', 'cx_hist': deque}
        self._mhist  = max_history

    @staticmethod
    def _iou(a, b):
        ix1 = max(a[0], b[0]); iy1 = max(a[1], b[1])
        ix2 = min(a[2], b[2]); iy2 = min(a[3], b[3])
        inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
        union = (a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - inter
        return inter / union if union > 0 else 0.0

    def update(self, detections):
        """
        detections: list of {'box', 'label'}
        Returns: list of {'tid', 'box', 'label', 'cx_hist'}
        """
        active = set()

        for det in detections:
            box = det["box"]
            # find best IoU match
            best_iou, best_tid = 0.25, None
            for tid, tr in self._tracks.items():
                if tid in active:
                    continue
                iou = self._iou(box, tr["box"])
                if iou > best_iou:
                    best_iou, best_tid = iou, tid

            if best_tid is None:
                best_tid = self._next
                self._next += 1
                self._tracks[best_tid] = {
                    "box": box,
                    "label": det["label"],
                    "cx_hist": deque(maxlen=self._mhist),
                }

            cx = (box[0] + box[2]) // 2
            self._tracks[best_tid]["box"]   = box
            self._tracks[best_tid]["label"] = det["label"]
            self._tracks[best_tid]["cx_hist"].append(cx)
            active.add(best_tid)

        # drop stale tracks
        for tid in list(self._tracks):
            if tid not in active:
                del self._tracks[tid]

        return [
            {
                "tid":     tid,
                "box":     self._tracks[tid]["box"],
                "label":   self._tracks[tid]["label"],
                "cx_hist": list(self._tracks[tid]["cx_hist"]),
            }
            for tid in active
        ]

    def lateral_vel(self, tid):
        if tid not in self._tracks:
            return 0.0
        hist = list(self._tracks[tid]["cx_hist"])
        if len(hist) < 5:
            return 0.0
        return (hist[-1] - hist[0]) / (len(hist) - 1)   # px / frame


# ══════════════════════════════════════════════════════════════════════════════
# 6 — Threat classification (mirrors _classify_lane_position + _assess_collision_threat)
# ══════════════════════════════════════════════════════════════════════════════
def classify_lane_pos(cx, bounds, edge_factor=0.2):
    """
    edge_factor: fraction of lane_width that defines the edge zones.
    Use 0.2 for YOLOP (lane width already near-field scale).
    Use CLR_EDGE_MARGIN for CLRerNet (compensates for perspective narrowing).
    """
    if bounds is None:
        return "unknown"
    L, R = bounds
    W = R - L
    margin = W * edge_factor
    if L <= cx <= R:
        return "ego"
    elif L - margin <= cx < L:
        return "left_edge"
    elif R < cx <= R + margin:
        return "right_edge"
    elif cx < L - margin:
        return "left"
    else:
        return "right"


def assess_threat(cx, depth, lat_vel, bounds, edge_factor=0.2):
    """
    Returns (level, threat_type, message) or None.
    depth in metres, lat_vel in px/frame.
    """
    if bounds is None:
        return None
    d = depth if depth is not None else 10.0    # fallback
    if d > MAX_THREAT:
        return None

    L, R = bounds
    pos = classify_lane_pos(cx, bounds, edge_factor)

    if pos in ("left_edge", "right_edge") and d < MEDIUM_RANGE:

        if pos == "right_edge" and lat_vel < -1.0:
            dist_px = cx - R
            if dist_px > 0:
                ttc = dist_px / (abs(lat_vel) * FPS) if abs(lat_vel) > 0.5 else None
                if ttc and d < CLOSE_RANGE and ttc < 3.0:
                    return ("critical", "lateral_right",
                            f"Cutting from RIGHT  {d:.1f}m TTC={ttc:.1f}s")
                if ttc and ttc < 5.0:
                    return ("warning", "lateral_right",
                            f"Merging from RIGHT  {d:.1f}m TTC={ttc:.1f}s")

        if pos == "left_edge" and lat_vel > 1.0:
            dist_px = L - cx
            if dist_px > 0:
                ttc = dist_px / (lat_vel * FPS) if lat_vel > 0.5 else None
                if ttc and d < CLOSE_RANGE and ttc < 3.0:
                    return ("critical", "lateral_left",
                            f"Cutting from LEFT  {d:.1f}m TTC={ttc:.1f}s")
                if ttc and ttc < 5.0:
                    return ("warning", "lateral_left",
                            f"Merging from LEFT  {d:.1f}m TTC={ttc:.1f}s")

    elif pos == "ego" and d < CLOSE_RANGE:
        return ("warning", "frontal", f"In ego lane  {d:.1f}m")

    elif pos in ("left", "right") and d < 8.0:
        side = "LEFT" if pos == "left" else "RIGHT"
        return ("caution", "blind_spot", f"Blind spot {side}  {d:.1f}m")

    return None


# ══════════════════════════════════════════════════════════════════════════════
# 7 — Visualisation helper
# ══════════════════════════════════════════════════════════════════════════════
def draw_panel(frame, bounds, vehicles_with_threats, all_vehicles, title, t_color,
               edge_factor=0.2):
    vis = frame.copy()
    H, W = vis.shape[:2]

    if bounds:
        L, R  = bounds
        LW    = R - L
        margin = int(LW * edge_factor)
        # ego lane — solid white
        cv2.line(vis, (L, 0), (L, H), (255, 255, 255), 3)
        cv2.line(vis, (R, 0), (R, H), (255, 255, 255), 3)
        # edge zones — dashed yellow (wider when CLR_EDGE_MARGIN > 0.2)
        for xedge in [L - margin, R + margin]:
            for y in range(0, H, 20):
                cv2.line(vis, (xedge, y), (xedge, min(y + 10, H)), (0, 220, 220), 1)
        # adjacent lane lines — dashed blue
        for xadj in [L - LW, R + LW]:
            for y in range(0, H, 20):
                cv2.line(vis, (xadj, y), (xadj, min(y + 10, H)), (255, 100, 0), 2)
        cv2.putText(vis, "EGO", (L + 8, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255,255,255), 2)
        cv2.putText(vis, f"edge±{margin}px", (L + 8, 46),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.38, (0, 220, 220), 1)

    threat_tids = {v["tid"] for v, _ in vehicles_with_threats}

    # draw all vehicles grey first
    for v in all_vehicles:
        if v["tid"] in threat_tids:
            continue
        x1, y1, x2, y2 = v["box"]
        pos = classify_lane_pos(v["cx"], bounds, edge_factor)
        cv2.rectangle(vis, (x1, y1), (x2, y2), (150, 150, 150), 1)
        tag = f"{v['label']} {v['lat_vel']:+.1f}"
        cv2.putText(vis, tag, (x1 + 2, y1 - 4),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.38, (170, 170, 170), 1)
        pos_tag = f"[{pos}]"
        cv2.putText(vis, pos_tag, (x1 + 2, y2 + 12),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.35, (130, 130, 130), 1)

    # draw threat vehicles
    for v, thr in vehicles_with_threats:
        x1, y1, x2, y2 = v["box"]
        level  = thr[0]
        color  = THREAT_COLORS.get(level, (200, 200, 200))
        thick  = 4 if level == "critical" else 2
        cv2.rectangle(vis, (x1, y1), (x2, y2), color, thick)
        tag = f"{v['label']} {v['depth']:.1f}m [{thr[1]}]"
        cv2.rectangle(vis, (x1, y1 - 18), (x1 + len(tag) * 8 + 4, y1), (20, 20, 20), -1)
        cv2.putText(vis, tag, (x1 + 2, y1 - 4),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.44, color, 1)
        msg_y = min(y2 + 18, H - 4)
        cv2.putText(vis, thr[2][:60], (x1, msg_y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.36, color, 1)

    # title bar
    cv2.rectangle(vis, (0, 0), (460, 34), (15, 15, 15), -1)
    cv2.putText(vis, title, (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, t_color, 2)
    return vis


# ══════════════════════════════════════════════════════════════════════════════
# 8 — Main processing loop
# ══════════════════════════════════════════════════════════════════════════════
SEP = "─" * 90
print("\nLoading CLRerNet…")
clr = CLRerNetDetector()

cap0 = cv2.VideoCapture(str(VIDEO))
TOTAL  = int(cap0.get(cv2.CAP_PROP_FRAME_COUNT))
VID_FPS = cap0.get(cv2.CAP_PROP_FPS)
cap0.release()
print(f"Video: {TOTAL} frames @ {VID_FPS:.1f} fps\n")

summary_rows = []

for ev in EVENTS:
    ev_name  = ev["name"]
    cut_in   = ev["cut_in"]
    w_start, w_end = ev["window"]
    w_end = min(w_end, TOTAL - 1)

    print(f"\n{SEP}")
    print(f"{ev_name}  cut-in frame={cut_in} (t={cut_in/FPS:.1f}s)  "
          f"window=[{w_start}, {w_end}]")
    print(SEP)

    # ── Read frames ──────────────────────────────────────────────────────────
    cap = cv2.VideoCapture(str(VIDEO))
    frames = {}
    for fi in range(w_start, w_end + 1):
        cap.set(cv2.CAP_PROP_POS_FRAMES, fi)
        ok, fr = cap.read()
        if ok:
            frames[fi] = fr
    cap.release()
    print(f"  Loaded {len(frames)} frames")

    if cut_in not in frames:
        print(f"  ⚠ Cut-in frame {cut_in} not in video — skipping event")
        continue

    # ── CLRerNet bounds (average over cut-in ± 2 frames) ────────────────────
    clr_bounds_list = []
    for fi in [cut_in - 2, cut_in - 1, cut_in, cut_in + 1, cut_in + 2]:
        if fi not in frames:
            continue
        try:
            mask, _ = clr.lane_mask(frames[fi])
            b = extract_bounds_from_mask(mask)
            if b and (b[1] - b[0]) > 50:
                clr_bounds_list.append(b)
        except Exception as e:
            print(f"  [CLRerNet] frame {fi} error: {e}")

    if clr_bounds_list:
        avg_L = int(np.mean([b[0] for b in clr_bounds_list]))
        avg_R = int(np.mean([b[1] for b in clr_bounds_list]))
        tight = (avg_L, avg_R)
    else:
        # fallback: center third of frame
        W_frame = frames[cut_in].shape[1]
        tight = (W_frame // 3, 2 * W_frame // 3)
        print("  ⚠ CLRerNet returned no lanes — using centre-third fallback")

    lane_w  = tight[1] - tight[0]
    inflate = int(lane_w * YOLOP_INFLATE)
    wide    = (tight[0] - inflate, tight[1] + inflate)
    clr_edge_px = int(lane_w * CLR_EDGE_MARGIN)
    print(f"  CLRerNet tight: {tight}  width={lane_w}px  edge±{clr_edge_px}px")
    print(f"  YOLOP-wide:     {wide}  (inflated ±{inflate}px)")

    # ── DA3 depth for cut-in frame only ─────────────────────────────────────
    print(f"  Running DA3 depth on cut-in frame {cut_in}…")
    depth_map = estimate_depth_map(frames[cut_in])

    # ── Track vehicles across window to build lateral velocity history ───────
    tracker = SimpleTracker(max_history=12)
    ci_data = []    # vehicle records at cut-in frame

    for fi in sorted(frames):
        dets  = detect_vehicles(frames[fi])
        tracked = tracker.update(dets)

        if fi == cut_in:
            fr_W = frames[fi].shape[1]
            for tv in tracked:
                x1, y1, x2, y2 = tv["box"]
                cx      = (x1 + x2) // 2
                lat_vel = tracker.lateral_vel(tv["tid"])
                depth   = sample_depth_box(depth_map, x1, y1, x2, y2)
                if depth is None:
                    depth = depth_from_bbox_proxy(x1, y1, x2, y2, fr_W)
                ci_data.append({
                    "tid":     tv["tid"],
                    "box":     tv["box"],
                    "label":   tv["label"],
                    "cx":      cx,
                    "lat_vel": lat_vel,
                    "depth":   depth,
                })

    print(f"\n  Cut-in frame {cut_in}: {len(ci_data)} vehicles tracked")

    # ── Classify threats under both conditions ───────────────────────────────
    header = (f"  {'TID':>4} {'Label':<12} {'cx':>5} {'lat_vel':>8} {'depth':>7}  "
              f"{'CLR-pos':>11} {'CLR-threat':>12} |  "
              f"{'WIDE-pos':>11} {'WIDE-threat':>12}")
    print(header)
    print("  " + "─" * 100)

    tight_threats = []   # (vehicle_dict, threat_tuple)
    wide_threats  = []
    tight_tp = tight_fp = wide_tp = wide_fp = extra_wide = 0

    for v in ci_data:
        cx      = v["cx"]
        lat_vel = v["lat_vel"]
        depth   = v["depth"]
        label   = v["label"]

        pos_t  = classify_lane_pos(cx, tight, CLR_EDGE_MARGIN)
        pos_w  = classify_lane_pos(cx, wide,  0.2)
        thr_t  = assess_threat(cx, depth, lat_vel, tight, CLR_EDGE_MARGIN)
        thr_w  = assess_threat(cx, depth, lat_vel, wide,  0.2)

        tstr_t = f"[{thr_t[1]}]" if thr_t else "—"
        tstr_w = f"[{thr_w[1]}]" if thr_w else "—"

        print(f"  {v['tid']:>4} {label:<12} {cx:>5} {lat_vel:>+8.2f} "
              f"{depth:>7.1f}m  {pos_t:>11} {tstr_t:>12} |  "
              f"{pos_w:>11} {tstr_w:>12}")

        # A truck moving right→left (lat_vel < 0) is the expected true positive
        is_cutin = (label == "truck" and lat_vel < -1.0)

        if thr_t:
            tight_threats.append((v, thr_t))
            if is_cutin:  tight_tp += 1
            else:         tight_fp += 1

        if thr_w:
            wide_threats.append((v, thr_w))
            if is_cutin:  wide_tp += 1
            else:         wide_fp += 1

        if thr_w and not thr_t:
            extra_wide += 1    # alerts added solely by lane inflation

    print(f"\n  CLRerNet tight+widened  TP={tight_tp}  FP={tight_fp}")
    print(f"  YOLOP-wide              TP={wide_tp}   FP={wide_fp}  "
          f"(+{extra_wide} extra alert(s) from lane inflation)")

    summary_rows.append({
        "event":      ev_name,
        "tight_tp":   tight_tp,  "tight_fp": tight_fp,
        "wide_tp":    wide_tp,   "wide_fp":  wide_fp,
        "extra_wide": extra_wide,
    })

    # ── Visualise ────────────────────────────────────────────────────────────
    panel_tight = draw_panel(
        frames[cut_in], tight, tight_threats, ci_data,
        f"CLRerNet tight+widened (edge±{clr_edge_px}px)", (80, 220, 80),
        edge_factor=CLR_EDGE_MARGIN,
    )
    panel_wide = draw_panel(
        frames[cut_in], wide, wide_threats, ci_data,
        "YOLOP-WIDE", (100, 180, 255),
        edge_factor=0.2,
    )

    W_fr = frames[cut_in].shape[1]
    legend = np.full((30, W_fr * 2, 3), 18, dtype=np.uint8)
    leg_txt = (
        f"{ev_name}  frame={cut_in} t={cut_in/FPS:.1f}s  |  "
        f"CLRerNet+wide-edge TP={tight_tp} FP={tight_fp}  |  "
        f"YOLOP-wide TP={wide_tp} FP={wide_fp}  (+{extra_wide} extra)"
    )
    cv2.putText(legend, leg_txt, (10, 20),
                cv2.FONT_HERSHEY_SIMPLEX, 0.44, (170, 170, 170), 1)

    canvas = np.concatenate(
        [np.concatenate([panel_tight, panel_wide], axis=1), legend], axis=0
    )
    out_path = OUT_DIR / f"{ev_name}_frame{cut_in}.jpg"
    cv2.imwrite(str(out_path), canvas, [cv2.IMWRITE_JPEG_QUALITY, 93])
    print(f"\n  Saved → {out_path}")


# ══════════════════════════════════════════════════════════════════════════════
# 9 — Summary
# ══════════════════════════════════════════════════════════════════════════════
print(f"\n{SEP}")
print("SUMMARY")
print(SEP)
print(f"  {'Event':<12}  {'CLR+edge TP':>11} {'CLR+edge FP':>12}  {'WIDE TP':>8} {'WIDE FP':>8}  {'WIDE extras':>12}")
print("  " + "─" * 65)
for r in summary_rows:
    print(f"  {r['event']:<12}  {r['tight_tp']:>11} {r['tight_fp']:>12}  "
          f"{r['wide_tp']:>8} {r['wide_fp']:>8}  {r['extra_wide']:>12}")
print(f"\nOutput images → {OUT_DIR.resolve()}")
print(SEP)
