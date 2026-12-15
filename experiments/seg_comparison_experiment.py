"""
Experiment: YOLO26-seg vs SAM 2 vs box-only — depth confidence comparison.
Saves one side-by-side panel image per frame to yolov9/seg_comparison/.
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
VIDEO_PATH      = Path(__file__).resolve().parent.parent / "highway_drive.mp4"
YOLO_DET_W      = Path(__file__).resolve().parent.parent / "yolo11n.pt"
YOLO_SEG_W      = "yolo26n-seg.pt"   # downloaded on first use
SAM_WEIGHTS     = Path(__file__).resolve().parent.parent / "sam2_s.pt"
OUT_DIR         = Path(__file__).resolve().parent.parent / "seg_comparison"
N_FRAMES        = 5
VEHICLE_CLASSES = {2: "car", 3: "motorcycle", 5: "bus", 7: "truck"}
DEVICE          = "cuda" if torch.cuda.is_available() else "cpu"

OUT_DIR.mkdir(exist_ok=True)

# ── Depth confidence ──────────────────────────────────────────────────────────
def depth_confidence(pixels: np.ndarray):
    valid = pixels[(pixels > 0.5) & (pixels < 100)]
    if len(valid) < 5:
        return None, None, 0.0
    med  = float(np.median(valid))
    std  = float(np.std(valid))
    conf = float(np.clip(1.0 / (1.0 + std * 2.0), 0.0, 1.0))
    return med, std, conf

# ── Depth estimator ───────────────────────────────────────────────────────────
print("Loading Intel DPT depth model...")
dpt_proc  = DPTFeatureExtractor.from_pretrained("Intel/dpt-large")
dpt_model: DPTForDepthEstimation = DPTForDepthEstimation.from_pretrained(  # type: ignore[assignment]
    "Intel/dpt-large").to(DEVICE)
dpt_model.eval()

def estimate_depth(bgr: np.ndarray) -> np.ndarray:
    pil = Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    inputs = {k: v.to(DEVICE) for k, v in dpt_proc(images=pil, return_tensors="pt").items()}
    with torch.no_grad():
        pred = dpt_model(**inputs).predicted_depth
        if pred.ndim == 3:
            pred = pred.unsqueeze(1)
    return F.interpolate(pred, size=bgr.shape[:2], mode="bicubic",
                         align_corners=False).squeeze().cpu().numpy().astype(np.float32)

# ── Models ────────────────────────────────────────────────────────────────────
print("Loading YOLO-det, YOLO26-seg, SAM 2...")
yolo_det = YOLO(str(YOLO_DET_W))
yolo_seg = YOLO(YOLO_SEG_W)
sam      = SAM(str(SAM_WEIGHTS))

# ── Helpers ───────────────────────────────────────────────────────────────────
def extract_mask(masks_obj, idx: int, shape) -> np.ndarray | None:
    if masks_obj is None or idx >= len(masks_obj):
        return None
    m    = masks_obj[idx]
    data = m.data if hasattr(m, "data") else m
    raw  = data.cpu().numpy().squeeze() if isinstance(data, torch.Tensor) else np.array(data).squeeze()
    arr  = raw.astype(bool)
    if arr.shape != shape:
        arr = cv2.resize(arr.astype(np.uint8),
                         (shape[1], shape[0]),
                         interpolation=cv2.INTER_NEAREST).astype(bool)
    return arr

PALETTE = [
    (0,   200, 255),
    (255, 100,   0),
    (0,   230,   0),
    (180,   0, 255),
    (255, 220,   0),
    (0,   180, 180),
]

def overlay_masks(base_bgr, masks, alpha=0.45):
    out = base_bgr.copy()
    for i, mask in enumerate(masks):
        if mask is None:
            continue
        color = PALETTE[i % len(PALETTE)]
        tinted = out.copy()
        tinted[mask] = color
        out = cv2.addWeighted(tinted, alpha, out, 1 - alpha, 0)
    return out

def draw_boxes(img, boxes, classes, confs=None):
    out = img.copy()
    for i, (box, cls) in enumerate(zip(boxes, classes)):
        x1, y1, x2, y2 = box
        color = PALETTE[i % len(PALETTE)]
        cv2.rectangle(out, (x1, y1), (x2, y2), color, 2)
        label = VEHICLE_CLASSES.get(cls, str(cls))
        if confs:
            label += f" {confs[i]:.2f}"
        cv2.putText(out, label, (x1, max(y1 - 6, 12)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)
    return out

def conf_bar(width, confs_dict: dict, obj_labels: list) -> np.ndarray:
    """Render a horizontal bar chart comparing per-object confidence across conditions."""
    n_obj   = len(obj_labels)
    bar_h   = 28
    pad     = 10
    label_w = 110
    bar_w   = width - label_w - pad * 3
    conditions  = list(confs_dict.keys())
    cond_colors = {"box_only": (160, 160, 160), "yolo_seg": (255, 140, 0), "sam2": (0, 200, 255)}
    cond_h = bar_h * len(conditions) + 4

    panel = np.ones((n_obj * cond_h + pad * 2 + 24, width, 3), dtype=np.uint8) * 30
    cv2.putText(panel, "Depth confidence per object", (pad, 18),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (220, 220, 220), 1)

    for oi, obj_lbl in enumerate(obj_labels):
        y_base = pad + 24 + oi * cond_h
        cv2.putText(panel, obj_lbl, (pad, y_base + bar_h),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 200, 200), 1)
        for ci, cond in enumerate(conditions):
            conf_val = confs_dict[cond][oi] if oi < len(confs_dict[cond]) else 0.0
            if conf_val is None:
                conf_val = 0.0
            y = y_base + ci * bar_h
            filled = int(conf_val * bar_w)
            color  = cond_colors.get(cond, (180, 180, 180))
            cv2.rectangle(panel, (label_w, y + 2), (label_w + filled, y + bar_h - 2), color, -1)
            cv2.rectangle(panel, (label_w, y + 2), (label_w + bar_w,  y + bar_h - 2), (80, 80, 80), 1)
            txt = f"{cond}: {conf_val:.3f}"
            cv2.putText(panel, txt, (label_w + filled + 4, y + bar_h - 6),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1)

    return panel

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
print(f"Sampled {len(frames)} frames  ({total} total, {fps:.1f} fps)\n")

# ── Experiment ────────────────────────────────────────────────────────────────
SEP      = "─" * 95
all_results = []

for frame_num, (fidx, frame) in enumerate(frames.items(), 1):
    H, W = frame.shape[:2]
    print(f"{SEP}")
    print(f"Frame {frame_num}/5  (index {fidx}, t={fidx/fps:.1f}s)")
    print(SEP)

    depth_map = estimate_depth(frame)

    # ── Detection (YOLO11n) ───────────────────────────────────────────────────
    det  = yolo_det(frame, verbose=False)[0]
    boxes, classes = [], []
    if det.boxes is not None:
        for box in det.boxes:
            cls = int(box.cls[0])
            if cls in VEHICLE_CLASSES:
                boxes.append(list(map(int, box.xyxy[0].tolist())))
                classes.append(cls)

    if not boxes:
        print("  No vehicles detected — skipping.\n")
        continue

    # ── SAM 2 masks ───────────────────────────────────────────────────────────
    sam_res    = sam.predict(frame, bboxes=boxes, verbose=False)
    sam_masks  = sam_res[0].masks

    # ── YOLO26-seg masks ──────────────────────────────────────────────────────
    seg_res       = yolo_seg(frame, verbose=False, classes=list(VEHICLE_CLASSES.keys()))[0]
    seg_masks_raw = seg_res.masks
    seg_boxes_raw = seg_res.boxes

    # Match YOLO-seg detections to det-boxes via IoU
    def iou(a, b):
        ax1, ay1, ax2, ay2 = a
        bx1, by1, bx2, by2 = b
        ix1, iy1 = max(ax1, bx1), max(ay1, by1)
        ix2, iy2 = min(ax2, bx2), min(ay2, by2)
        inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
        ua = (ax2-ax1)*(ay2-ay1) + (bx2-bx1)*(by2-by1) - inter
        return inter / ua if ua > 0 else 0.0

    seg_matched: list[np.ndarray | None] = [None] * len(boxes)
    if seg_boxes_raw is not None and seg_masks_raw is not None:
        seg_xyxy = [list(map(int, seg_boxes_raw.xyxy[k].tolist()))
                    for k in range(len(seg_boxes_raw))]
        used = set()
        for di, det_box in enumerate(boxes):
            best_iou, best_si = 0.0, -1
            for si, sb in enumerate(seg_xyxy):
                if si in used:
                    continue
                v = iou(det_box, sb)
                if v > best_iou:
                    best_iou, best_si = v, si
            if best_iou > 0.3 and best_si >= 0:
                seg_matched[di] = extract_mask(seg_masks_raw, best_si, (H, W))
                used.add(best_si)

    # ── Per-object confidence ─────────────────────────────────────────────────
    obj_labels   = []
    confs_box, confs_seg, confs_sam = [], [], []

    print(f"  {'Obj':<5} {'Class':<12} {'Condition':<12} {'Contam%':>8} "
          f"{'Median(m)':>10} {'Std(m)':>8} {'Confidence':>11}")
    print(f"  {'---':<5} {'-----':<12} {'---------':<12} {'-------':>8} "
          f"{'--------':>10} {'------':>8} {'----------':>11}")

    for j, (box, cls) in enumerate(zip(boxes, classes)):
        x1, y1, x2, y2 = box
        label = VEHICLE_CLASSES.get(cls, str(cls))
        obj_labels.append(f"obj{j} {label}")

        # box-only
        patch = depth_map[y1:y2, x1:x2].flatten()
        _, _, cb = depth_confidence(patch)
        confs_box.append(cb)

        def contam(mask):
            if mask is None:
                return 0.0
            region = mask[y1:y2, x1:x2]
            return 100.0 * (1 - region.sum() / max(region.size, 1))

        def fmt(v): return f"{v:.3f}" if v is not None else "  N/A "

        # YOLO-seg mask
        sm = seg_matched[j]
        if sm is not None and sm.any():
            _, _, cs = depth_confidence(depth_map[sm])
            ct_s = contam(sm)
        else:
            cs, ct_s = 0.0, 0.0
        confs_seg.append(cs)

        # SAM 2 mask
        am = extract_mask(sam_masks, j, (H, W))
        if am is not None and am.any():
            _, _, ca = depth_confidence(depth_map[am])
            ct_a = contam(am)
        else:
            ca, ct_a = 0.0, 0.0
        confs_sam.append(ca)

        box_ct = contam(sm if sm is not None else am)  # contamination in box vs any mask
        # Re-compute box contamination vs sam mask for display
        box_contam_vs_sam = ct_a

        print(f"  {j:<5} {label:<12} {'box_only':<12} {box_contam_vs_sam:>7.1f}% {fmt(None):>10} {'':>8} {cb:>10.4f}")
        print(f"  {'':5} {'':12} {'yolo_seg':<12} {ct_s:>7.1f}% {'':>10} {'':>8} {cs:>10.4f}")
        print(f"  {'':5} {'':12} {'sam2':<12} {ct_a:>7.1f}% {'':>10} {'':>8} {ca:>10.4f}")
        print()

        all_results.append(dict(frame=frame_num, obj=j, label=label,
                                cb=cb, cs=cs, ca=ca))

    # ── Visualization panels ──────────────────────────────────────────────────
    panel_w = W
    p1 = draw_boxes(frame, boxes, classes)
    p2 = overlay_masks(draw_boxes(frame, boxes, classes), seg_matched)
    p3 = overlay_masks(draw_boxes(frame, boxes, classes),
                       [extract_mask(sam_masks, j, (H, W)) for j in range(len(boxes))])

    # Add condition labels
    for panel, title in [(p1, "Box only"), (p2, "YOLO26-seg masks"), (p3, "SAM 2 masks")]:
        cv2.rectangle(panel, (0, 0), (260, 32), (20, 20, 20), -1)
        cv2.putText(panel, title, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255, 255, 255), 2)

    top_row = np.concatenate([p1, p2, p3], axis=1)

    # Confidence bar chart spanning full width
    bar = conf_bar(top_row.shape[1],
                   {"box_only": confs_box, "yolo_seg": confs_seg, "sam2": confs_sam},
                   obj_labels)

    canvas = np.concatenate([top_row, bar], axis=0)

    out_path = OUT_DIR / f"frame_{frame_num:02d}_idx{fidx}.jpg"
    cv2.imwrite(str(out_path), canvas, [cv2.IMWRITE_JPEG_QUALITY, 92])
    print(f"  Saved → {out_path}\n")

# ── Summary ───────────────────────────────────────────────────────────────────
print(SEP)
print("SUMMARY")
print(SEP)
if all_results:
    avg = lambda key: np.mean([r[key] for r in all_results])
    print(f"  Objects evaluated       : {len(all_results)}")
    print(f"  Avg confidence — box    : {avg('cb'):.4f}")
    print(f"  Avg confidence — yolo26-seg : {avg('cs'):.4f}  (Δ {avg('cs')-avg('cb'):+.4f} vs box)")
    print(f"  Avg confidence — SAM 2  : {avg('ca'):.4f}  (Δ {avg('ca')-avg('cb'):+.4f} vs box)")
    better_seg = sum(1 for r in all_results if r['cs'] > r['cb'] + 0.01)
    better_sam = sum(1 for r in all_results if r['ca'] > r['cb'] + 0.01)
    sam_vs_seg = sum(1 for r in all_results if r['ca'] > r['cs'] + 0.01)
    print(f"  YOLO-seg better than box: {better_seg}/{len(all_results)}")
    print(f"  SAM 2  better than box  : {better_sam}/{len(all_results)}")
    print(f"  SAM 2  better than seg  : {sam_vs_seg}/{len(all_results)}")
print(f"\nOutput images → {OUT_DIR.resolve()}")
print(SEP)
