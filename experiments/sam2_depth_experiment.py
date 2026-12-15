"""
Experiment: Depth confidence WITH vs WITHOUT SAM 2 masks
Samples 5 frames from a driving video, runs YOLO detection + SAM 2 segmentation,
then computes depth confidence for each detected vehicle under both conditions.
"""

import cv2
import numpy as np
import torch
from pathlib import Path
from PIL import Image
from ultralytics.models.sam import SAM  # type: ignore[attr-defined]
from ultralytics.models.yolo import YOLO  # type: ignore[attr-defined]
from transformers import DPTFeatureExtractor, DPTForDepthEstimation
import torch.nn.functional as F

# ── Config ────────────────────────────────────────────────────────────────────
VIDEO_PATH   = Path(__file__).resolve().parent.parent / "highway_drive.mp4"
YOLO_WEIGHTS = Path(__file__).resolve().parent.parent / "yolo11n.pt"
SAM_WEIGHTS  = Path(__file__).resolve().parent.parent / "sam2_s.pt"
N_FRAMES     = 5
VEHICLE_CLASSES = {2: "car", 3: "motorcycle", 5: "bus", 7: "truck"}
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# ── Depth confidence (same formula as _sample_vehicle_depth) ─────────────────
def depth_confidence(depth_pixels: np.ndarray):
    valid = depth_pixels[(depth_pixels > 0.5) & (depth_pixels < 100)]
    if len(valid) < 5:
        return None, None, 0.0
    median = float(np.median(valid))
    std    = float(np.std(valid))
    conf   = float(np.clip(1.0 / (1.0 + std * 2.0), 0.0, 1.0))
    return median, std, conf

# ── Depth estimator (Intel DPT) ───────────────────────────────────────────────
print("Loading Intel DPT depth model...")
dpt_processor = DPTFeatureExtractor.from_pretrained("Intel/dpt-large")
dpt_model: DPTForDepthEstimation = DPTForDepthEstimation.from_pretrained("Intel/dpt-large").to(DEVICE)  # type: ignore[assignment]
dpt_model.eval()

def estimate_depth(bgr_frame: np.ndarray) -> np.ndarray:
    rgb = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2RGB)
    pil = Image.fromarray(rgb)
    inputs = {k: v.to(DEVICE) for k, v in dpt_processor(images=pil, return_tensors="pt").items()}
    with torch.no_grad():
        pred = dpt_model(**inputs).predicted_depth
        if pred.ndim == 3:
            pred = pred.unsqueeze(1)
    depth = F.interpolate(pred, size=bgr_frame.shape[:2], mode="bicubic", align_corners=False)
    return depth.squeeze().cpu().numpy().astype(np.float32)

# ── Models ────────────────────────────────────────────────────────────────────
print("Loading YOLO + SAM 2...")
yolo = YOLO(str(YOLO_WEIGHTS))
sam  = SAM(str(SAM_WEIGHTS))

# ── Sample frames ─────────────────────────────────────────────────────────────
cap = cv2.VideoCapture(str(VIDEO_PATH))
total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
fps   = cap.get(cv2.CAP_PROP_FPS)
step  = max(1, total // (N_FRAMES + 1))
frame_indices = [step * (i + 1) for i in range(N_FRAMES)]

frames = {}
for idx in frame_indices:
    cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
    ok, frame = cap.read()
    if ok:
        frames[idx] = frame
cap.release()
print(f"Sampled {len(frames)} frames from {VIDEO_PATH.name} ({total} total, {fps:.1f} fps)\n")

# ── Experiment ────────────────────────────────────────────────────────────────
SEP = "─" * 90
results = []

for frame_num, (fidx, frame) in enumerate(frames.items(), 1):
    print(f"{SEP}")
    print(f"Frame {frame_num}/5  (index {fidx}, t={fidx/fps:.1f}s)")
    print(SEP)

    # Depth map
    depth_map = estimate_depth(frame)

    # YOLO detection — vehicles only
    det_results = yolo(frame, verbose=False)[0]
    boxes, classes = [], []
    if det_results.boxes is not None:
        for box in det_results.boxes:
            cls = int(box.cls[0])
            if cls in VEHICLE_CLASSES:
                x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
                boxes.append([x1, y1, x2, y2])
                classes.append(cls)

    if not boxes:
        print("  No vehicles detected — skipping frame.\n")
        continue

    # SAM 2 segmentation prompted by YOLO boxes
    sam_results = sam.predict(frame, bboxes=boxes, verbose=False)
    masks_raw   = sam_results[0].masks  # Ultralytics Masks object or None

    print(f"  Detected {len(boxes)} vehicle(s): {[VEHICLE_CLASSES[c] for c in classes]}\n")
    print(f"  {'Obj':<6} {'Class':<12} {'Condition':<12} {'Pixels':>8} {'Contam%':>8} "
          f"{'Median(m)':>10} {'Std(m)':>8} {'Confidence':>11}")
    print(f"  {'---':<6} {'-----':<12} {'---------':<12} {'------':>8} {'-------':>8} "
          f"{'--------':>10} {'------':>8} {'----------':>11}")

    frame_results = []

    for j, (box, cls) in enumerate(zip(boxes, classes)):
        x1, y1, x2, y2 = box
        label = VEHICLE_CLASSES[cls]

        # ── WITHOUT SAM 2: full bounding box ─────────────────────────────────
        box_patch = depth_map[y1:y2, x1:x2]
        med_box, std_box, conf_box = depth_confidence(box_patch.flatten())

        # ── WITH SAM 2: masked pixels only ───────────────────────────────────
        mask_arr = None
        if masks_raw is not None and j < len(masks_raw):
            m = masks_raw[j]
            data = m.data if hasattr(m, "data") else m
            raw = data.cpu().numpy().squeeze() if isinstance(data, torch.Tensor) else np.array(data).squeeze()
            mask_arr = raw.astype(bool)
            if mask_arr.shape != depth_map.shape:
                # SAM sometimes returns masks at detection-crop resolution; resize
                mask_arr = cv2.resize(
                    mask_arr.astype(np.uint8),
                    (depth_map.shape[1], depth_map.shape[0]),
                    interpolation=cv2.INTER_NEAREST
                ).astype(bool)

        if mask_arr is not None and mask_arr.any():
            mask_pixels = depth_map[mask_arr]
            med_sam, std_sam, conf_sam = depth_confidence(mask_pixels)

            # Contamination: fraction of box pixels NOT in SAM mask
            box_mask_region = mask_arr[y1:y2, x1:x2]
            box_total        = box_mask_region.size
            box_inside_mask  = box_mask_region.sum()
            contam_pct_box   = 100.0 * (1 - box_inside_mask / max(box_total, 1))
        else:
            med_sam, std_sam, conf_sam = None, None, 0.0
            contam_pct_box = 0.0

        n_box_px  = (box_patch.flatten() > 0.5).sum()
        n_mask_px = int(mask_arr.sum()) if mask_arr is not None else 0

        def fmt(v):
            return f"{v:.3f}" if v is not None else "  N/A "

        print(f"  {j:<6} {label:<12} {'box_only':<12} {n_box_px:>8} {contam_pct_box:>7.1f}% "
              f"{fmt(med_box):>10} {fmt(std_box):>8} {conf_box:>10.4f}")
        print(f"  {'':<6} {'':<12} {'SAM2_mask':<12} {n_mask_px:>8} {'0.0':>7}% "
              f"{fmt(med_sam):>10} {fmt(std_sam):>8} {conf_sam:>10.4f}")

        delta = conf_sam - conf_box if conf_sam else 0.0
        direction = "▲ SAM better" if delta > 0.01 else ("▼ box better" if delta < -0.01 else "≈ equal")
        print(f"  {'':6} {'':12} {'Δ confidence':<12} {'':>8} {'':>8} {'':>10} {'':>8} "
              f"{delta:>+10.4f}  {direction}")
        print()

        frame_results.append(dict(
            frame=frame_num, obj=j, label=label,
            conf_box=conf_box, conf_sam=conf_sam,
            std_box=std_box, std_sam=std_sam,
            contam_pct=contam_pct_box, delta=delta
        ))

    results.extend(frame_results)

# ── Summary ───────────────────────────────────────────────────────────────────
print(SEP)
print("SUMMARY")
print(SEP)
if results:
    valid = [r for r in results if r["conf_sam"] is not None]
    if valid:
        avg_box = np.mean([r["conf_box"] for r in valid])
        avg_sam = np.mean([r["conf_sam"] for r in valid])
        avg_contam = np.mean([r["contam_pct"] for r in valid])
        avg_delta  = np.mean([r["delta"]    for r in valid])
        improved   = sum(1 for r in valid if r["delta"] > 0.01)
        degraded   = sum(1 for r in valid if r["delta"] < -0.01)
        tied       = len(valid) - improved - degraded

        print(f"  Objects evaluated  : {len(valid)}")
        print(f"  Avg box confidence : {avg_box:.4f}")
        print(f"  Avg SAM confidence : {avg_sam:.4f}")
        print(f"  Avg Δ confidence   : {avg_delta:+.4f}")
        print(f"  Avg box contamination : {avg_contam:.1f}% background pixels in bbox")
        print(f"  SAM better / tied / worse : {improved} / {tied} / {degraded}")
    else:
        print("  No SAM masks were produced for any detected vehicle.")
else:
    print("  No vehicles were detected across all frames.")
print(SEP)
