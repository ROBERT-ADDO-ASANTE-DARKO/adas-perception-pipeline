"""
Experiment: Does SAM 2 masking change distance estimates and collision alerts
            in dense traffic?

Conditions
----------
  A — Box sampling  : depth sampled from a small patch near vehicle bottom-center
                      (replicates _sample_vehicle_depth, the path feeding collision alerts)
  B — SAM 2 masked  : same logic, but only pixels inside the SAM 2 mask are considered

Metrics per vehicle per frame
------------------------------
  distance_m    — estimated distance (median of valid depths)
  confidence    — 1 / (1 + 2*std)
  risk_level    — safe / caution / warning / critical   (from assess_risk())
  alert_changed — True when risk level differs between A and B  ← key finding

Collision thresholds (from CarFollowingSystem)
----------------------------------------------
  critical_dist_ratio  = 0.70   → distance < 70% of safe_dist  → RED
  warning_dist_ratio   = 1.00   → distance < 100% of safe_dist → ORANGE
  ttc_critical         = 2.0 s
  ttc_warning          = 3.5 s
  ego_speed assumed    = 50 km/h (dense city traffic)
  safe_distance        = max(5, (50/3.6) * 2.5) ≈ 34.7 m

Output
------
  yolov9/collision_comparison/  — one side-by-side panel per frame
"""

from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from transformers import DPTFeatureExtractor, DPTForDepthEstimation
from ultralytics.models.sam import SAM   # type: ignore[attr-defined]
from ultralytics.models.yolo import YOLO # type: ignore[attr-defined]

# ── Config ────────────────────────────────────────────────────────────────────
VIDEO_PATH   = Path(__file__).resolve().parent.parent / "video-1749239504000-outside.mp4"
YOLO_WEIGHTS = Path(__file__).resolve().parent.parent / "yolo11n.pt"
SAM_WEIGHTS  = Path(__file__).resolve().parent.parent / "sam2_s.pt"
OUT_DIR      = Path(__file__).resolve().parent.parent / "collision_comparison"
# Manually selected dense-traffic frames (from edge-density scan)
TARGET_FRAMES = [1035, 1080, 1170, 2340, 2430]
VEHICLE_CLS  = {2: "car", 3: "motorcycle", 5: "bus", 7: "truck"}
DEVICE       = "cuda" if torch.cuda.is_available() else "cpu"

# Collision thresholds (mirror CarFollowingSystem defaults)
EGO_SPEED_KMH          = 50.0
TIME_HEADWAY           = 2.5
MIN_SAFE_DIST          = 5.0
CRITICAL_DIST_RATIO    = 0.70
WARNING_DIST_RATIO     = 1.00
TTC_CRITICAL           = 2.0
TTC_WARNING            = 3.5
SAFE_DIST = max(MIN_SAFE_DIST, (EGO_SPEED_KMH / 3.6) * TIME_HEADWAY)

RISK_COLOR = {
    "safe":     (0, 200, 0),
    "caution":  (0, 220, 220),
    "warning":  (0, 165, 255),
    "critical": (0, 0, 255),
    "unknown":  (128, 128, 128),
}

OUT_DIR.mkdir(exist_ok=True)

# ── Depth model ───────────────────────────────────────────────────────────────
print("Loading Intel DPT depth model...")
dpt_proc  = DPTFeatureExtractor.from_pretrained("Intel/dpt-large")
dpt_model = DPTForDepthEstimation.from_pretrained("Intel/dpt-large").to(DEVICE)  # type: ignore[union-attr]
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

# ── Detection + segmentation ──────────────────────────────────────────────────
print("Loading YOLO + SAM 2...")
yolo = YOLO(str(YOLO_WEIGHTS))
sam  = SAM(str(SAM_WEIGHTS))

# ── Core depth sampling (mirrors _sample_vehicle_depth) ───────────────────────
def sample_depth(depth_map, x1, y1, x2, y2):
    h, w = depth_map.shape[:2]
    center_x = (x1 + x2) // 2
    bottom_y  = y2
    sw = min(40, (x2 - x1) // 2)
    sh = min(20, (y2 - y1) // 4)
    ys = max(0, bottom_y - sh);  ye = min(h, bottom_y + 3)
    xs = max(0, center_x - sw);  xe = min(w, center_x + sw)
    patch = depth_map[ys:ye, xs:xe].flatten()
    valid = patch[(patch > 0.5) & (patch < 100)]
    if len(valid) < 5:
        return None, 0.0
    med  = float(np.median(valid))
    std  = float(np.std(valid))
    conf = float(np.clip(1.0 / (1.0 + std * 2.0), 0.0, 1.0))
    return med, conf

def sample_depth_masked(depth_map, mask, x1, y1, x2, y2):
    """Same as sample_depth but restrict to SAM 2 mask pixels first."""
    if mask is None or not mask.any():
        return sample_depth(depth_map, x1, y1, x2, y2)
    masked = depth_map.copy()
    masked[~mask] = 0.0
    return sample_depth(masked, x1, y1, x2, y2)

def assess_risk(distance, safe_dist):
    if distance is None:
        return "unknown"
    ratio = distance / safe_dist
    if ratio < CRITICAL_DIST_RATIO:
        return "critical"
    elif ratio < WARNING_DIST_RATIO:
        return "warning"
    elif ratio < 1.2:
        return "caution"
    return "safe"

def get_mask(masks_obj, idx, shape):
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

# ── Sample frames ─────────────────────────────────────────────────────────────
cap   = cv2.VideoCapture(str(VIDEO_PATH))
total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
fps   = cap.get(cv2.CAP_PROP_FPS)
frames = {}
for idx in TARGET_FRAMES:
    cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
    ok, fr = cap.read()
    if ok:
        frames[idx] = fr
cap.release()
print(f"Sampled {len(frames)} frames ({total} total, {fps:.1f} fps)")
print(f"EGO speed: {EGO_SPEED_KMH} km/h  →  safe distance: {SAFE_DIST:.1f} m\n")

# ── Experiment ────────────────────────────────────────────────────────────────
SEP = "─" * 102
all_results = []

for frame_num, (fidx, frame) in enumerate(frames.items(), 1):
    H, W = frame.shape[:2]
    print(f"{SEP}")
    print(f"Frame {frame_num}/5  (index {fidx}, t={fidx/fps:.1f}s)")
    print(SEP)

    depth_map = estimate_depth(frame)

    det  = yolo(frame, verbose=False)[0]
    boxes, classes = [], []
    if det.boxes is not None:
        for b in det.boxes:
            cls = int(b.cls[0])
            if cls in VEHICLE_CLS:
                boxes.append(list(map(int, b.xyxy[0].tolist())))
                classes.append(cls)

    if not boxes:
        print("  No vehicles — skipping.\n")
        continue

    sam_res   = sam.predict(frame, bboxes=boxes, verbose=False)
    sam_masks = sam_res[0].masks

    n = len(boxes)
    print(f"  {n} vehicle(s) detected: {[VEHICLE_CLS[c] for c in classes]}\n")
    print(f"  {'#':<4} {'Class':<12} {'Cond':<8} {'Dist(m)':>8} {'Conf':>7} "
          f"{'Risk':<10} {'Alert?':>7} {'Changed?':>9}")
    print("  " + "─" * 75)

    vis_box = frame.copy()
    vis_sam = frame.copy()

    # Overlay SAM masks on both panels with soft tint
    for j in range(n):
        mask = get_mask(sam_masks, j, (H, W))
        if mask is not None:
            color = tuple(np.random.RandomState(j + 42).randint(60, 220, 3).tolist())
            for vis in (vis_box, vis_sam):
                tint = vis.copy(); tint[mask] = color
                cv2.addWeighted(tint, 0.35, vis, 0.65, 0, vis)

    changed_count = 0

    for j, (box, cls) in enumerate(zip(boxes, classes)):
        x1, y1, x2, y2 = box
        label = VEHICLE_CLS[cls]
        mask  = get_mask(sam_masks, j, (H, W))

        # ── Condition A: box sampling ────────────────────────────────────────
        dist_a, conf_a = sample_depth(depth_map, x1, y1, x2, y2)
        risk_a = assess_risk(dist_a, SAFE_DIST)
        alert_a = risk_a in ("warning", "critical")

        # ── Condition B: SAM 2 masked ────────────────────────────────────────
        dist_b, conf_b = sample_depth_masked(depth_map, mask, x1, y1, x2, y2)
        risk_b = assess_risk(dist_b, SAFE_DIST)
        alert_b = risk_b in ("warning", "critical")

        changed = risk_a != risk_b
        if changed:
            changed_count += 1

        def fmt_d(v): return f"{v:8.2f}" if v else "    N/A "
        def fmt_c(v): return f"{v:7.4f}"

        print(f"  {j:<4} {label:<12} {'box':<8} {fmt_d(dist_a)} {fmt_c(conf_a)} "
              f"{'['+risk_a+']':<10} {'YES' if alert_a else 'no':>7} "
              f"{'◀ CHANGED' if changed else '':>9}")
        print(f"  {'':4} {'':12} {'sam2':<8} {fmt_d(dist_b)} {fmt_c(conf_b)} "
              f"{'['+risk_b+']':<10} {'YES' if alert_b else 'no':>7}")
        if dist_a and dist_b:
            dd = dist_b - dist_a
            dc = conf_b - conf_a
            print(f"  {'':4} {'':12} {'Δ':<8} {dd:>+8.2f} {dc:>+7.4f}")
        print()

        # Draw boxes + labels on panels
        color_a = RISK_COLOR[risk_a]
        color_b = RISK_COLOR[risk_b]
        outline = (0, 0, 200) if changed else (180, 180, 180)

        for vis, color, dist, risk in [
            (vis_box, color_a, dist_a, risk_a),
            (vis_sam, color_b, dist_b, risk_b),
        ]:
            cv2.rectangle(vis, (x1, y1), (x2, y2), color, 2)
            if changed:
                cv2.rectangle(vis, (x1-3, y1-3), (x2+3, y2+3), (0, 0, 255), 1)
            dist_str = f"{dist:.1f}m" if dist else "N/A"
            tag = f"{label} {dist_str} [{risk}]"
            cv2.rectangle(vis, (x1, y1 - 18), (x1 + len(tag)*8 + 4, y1), (20, 20, 20), -1)
            cv2.putText(vis, tag, (x1 + 2, y1 - 4),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.44, color, 1)

        all_results.append(dict(
            frame=frame_num, obj=j, label=label,
            dist_box=dist_a, conf_box=conf_a, risk_box=risk_a,
            dist_sam=dist_b, conf_sam=conf_b, risk_sam=risk_b,
            alert_changed=changed,
        ))

    if changed_count:
        print(f"  ⚠ {changed_count}/{n} vehicle(s) had DIFFERENT risk levels between conditions.\n")
    else:
        print(f"  All {n} vehicle(s) had identical risk levels in both conditions.\n")

    # ── Build panel ───────────────────────────────────────────────────────────
    def title_bar(img, txt, color):
        cv2.rectangle(img, (0, 0), (370, 34), (15, 15, 15), -1)
        cv2.putText(img, txt, (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)

    title_bar(vis_box, "Box-only depth sampling",  (100, 180, 255))
    title_bar(vis_sam, "SAM 2 masked depth",       (80,  220,  80))

    # Risk legend strip
    legend = np.full((28, W * 2, 3), 18, dtype=np.uint8)
    legend_txt = (f"safe distance={SAFE_DIST:.1f}m @ {EGO_SPEED_KMH}km/h  |  "
                  f"critical<{CRITICAL_DIST_RATIO*100:.0f}%  warning<{WARNING_DIST_RATIO*100:.0f}%  "
                  f"caution<120%  |  red outline = risk level changed")
    cv2.putText(legend, legend_txt, (10, 19),
                cv2.FONT_HERSHEY_SIMPLEX, 0.4, (170, 170, 170), 1)

    canvas = np.concatenate(
        [np.concatenate([vis_box, vis_sam], axis=1), legend], axis=0)

    out_path = OUT_DIR / f"frame_{frame_num:02d}_idx{fidx}.jpg"
    cv2.imwrite(str(out_path), canvas, [cv2.IMWRITE_JPEG_QUALITY, 93])
    print(f"  Saved → {out_path}\n")

# ── Summary ───────────────────────────────────────────────────────────────────
print(SEP)
print("SUMMARY")
print(SEP)
if all_results:
    n       = len(all_results)
    valid   = [r for r in all_results if r['dist_box'] and r['dist_sam']]
    changed = [r for r in all_results if r['alert_changed']]

    avg = lambda k: np.mean([r[k] for r in valid]) if valid else 0

    print(f"  Vehicles evaluated          : {n}")
    print(f"  Avg distance — box          : {avg('dist_box'):.2f} m")
    print(f"  Avg distance — SAM 2        : {avg('dist_sam'):.2f} m")
    print(f"  Avg |Δ distance|            : {np.mean([abs(r['dist_sam']-r['dist_box']) for r in valid if r['dist_box'] and r['dist_sam']]):.3f} m")
    print(f"  Avg confidence — box        : {avg('conf_box'):.4f}")
    print(f"  Avg confidence — SAM 2      : {avg('conf_sam'):.4f}")
    print(f"  Avg Δ confidence            : {avg('conf_sam') - avg('conf_box'):+.4f}")
    print(f"  Risk level changed          : {len(changed)}/{n}")
    if changed:
        print(f"\n  Changed cases:")
        for r in changed:
            arrow = "↑" if r['risk_sam'] in ("warning","critical") else "↓"
            print(f"    Frame {r['frame']} obj{r['obj']} {r['label']:12} "
                  f"box={r['risk_box']:8}  →  sam2={r['risk_sam']:8}  {arrow}  "
                  f"dist box={r['dist_box']:.1f}m  sam2={r['dist_sam']:.1f}m")
print(f"\nOutput images → {OUT_DIR.resolve()}")
print(SEP)
