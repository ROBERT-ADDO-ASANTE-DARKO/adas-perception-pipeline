"""
calibrate_camera_auto.py — Estimate camera intrinsics from dashcam footage.

Uses FAST corners + Lucas-Kanade optical flow across multiple frame pairs to
build a set of 2D correspondences, then estimates focal length via the
fundamental matrix method (Kruppa equations with known principal point).

Assumes:
  - Single focal length (fx = fy)
  - Principal point at image centre (cx = W/2, cy = H/2)
  - No distortion modelling (approximation OK for VO pipeline)

Output: camera_intrinsics.txt in the same format as calibration_output/

Usage:
  python calibrate_camera_auto.py \\
      --frames  path/to/frames/ \\
      --output  calibration_output/motive_dc53_1920x1420/ \\
      --pairs   30            # number of frame pairs to sample
      --spacing 5             # frames between each pair
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import cv2
import numpy as np


# ── Feature tracking ──────────────────────────────────────────────────────────

def detect_corners(gray: np.ndarray, max_corners: int = 400) -> np.ndarray:
    pts = cv2.goodFeaturesToTrack(
        gray, maxCorners=max_corners, qualityLevel=0.01, minDistance=8,
        blockSize=5,
    )
    return pts if pts is not None else np.zeros((0, 1, 2), dtype=np.float32)


def track_lk(gray_a: np.ndarray, gray_b: np.ndarray,
             pts_a: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    if len(pts_a) == 0:
        return np.zeros((0, 1, 2)), np.zeros((0,), dtype=bool)
    pts_b, status, _ = cv2.calcOpticalFlowPyrLK(
        gray_a, gray_b, pts_a, None,
        winSize=(21, 21), maxLevel=3,
        criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01),
    )
    ok = (status.ravel() == 1)
    return pts_b, ok


# ── Focal length from fundamental matrix ─────────────────────────────────────

def focal_from_F(F: np.ndarray, W: int, H: int) -> float | None:
    """
    Estimate focal length f from fundamental matrix F assuming:
      K = diag(f, f, 1) with principal point at image centre.

    Method: Kruppa equations. If the numerical solution is invalid (complex
    or negative), returns None.
    """
    cx, cy = W / 2.0, H / 2.0

    # Shift F so principal point is at origin: F' = T^T F T  where T shifts cx,cy
    T = np.array([[1, 0, -cx], [0, 1, -cy], [0, 0, 1]], dtype=np.float64)
    Fp = T.T @ F @ T

    # Kruppa equations in simplified form (equal focal, no skew):
    # f^2 = -e1*e2*f11 / (e1^2*f22 + e2^2*f11) ... several forms
    # Robust approach: use Hartley's method via SVD of F
    # E = K^T F K   =>   for K = f*I (simplified):
    #   E = f^2 * Fp
    # E should be a valid Essential matrix (s1 ≈ s2, s3 = 0).
    # We scan f and pick the value that makes s1 ≈ s2.

    # Sweep f over plausible range for the image width
    best_f = None
    best_err = 1e9
    for f in np.arange(0.3 * W, 1.5 * W, 5.0):
        Kn = np.diag([f, f, 1.0])
        E  = Kn.T @ Fp @ Kn
        sv = np.linalg.svd(E, compute_uv=False)
        # Good Essential matrix: sv[0] ≈ sv[1], sv[2] ≈ 0
        err = abs(sv[0] - sv[1]) / (sv[0] + 1e-9)
        if err < best_err:
            best_err = err
            best_f   = f

    if best_err > 0.15:   # poor fit
        return None
    return best_f


# ── Lens distortion estimation ────────────────────────────────────────────────

def estimate_distortion_k1(pts_a: np.ndarray, pts_b: np.ndarray,
                            W: int, H: int, fx: float) -> float:
    """
    Rough k1 (barrel/pincushion) estimate by checking straight-line residuals.
    Points far from centre should move more than predicted by pinhole if k1 != 0.
    Returns k1 (negative = barrel distortion).
    """
    cx, cy = W / 2.0, H / 2.0
    radii_a = np.linalg.norm(pts_a[:, 0] - np.array([cx, cy]), axis=1)
    # The displacement magnitude should be roughly constant regardless of radius
    # for pinhole; deviation with radius implies distortion.
    disp = np.linalg.norm(pts_b[:, 0] - pts_a[:, 0], axis=1)
    # Fit: disp ≈ a + b * r^2 (first-order distortion effect on flow)
    r2 = (radii_a / (W / 2.0)) ** 2
    A  = np.stack([np.ones_like(r2), r2], axis=1)
    try:
        coef, _, _, _ = np.linalg.lstsq(A, disp, rcond=None)
        # k1 ≈ -2 * coef[1] / coef[0]  (approximate mapping)
        k1 = -coef[1] / (coef[0] + 1e-6)
        return float(np.clip(k1, -0.2, 0.1))
    except Exception:
        return 0.0


# ── Main calibration ──────────────────────────────────────────────────────────

def calibrate(frames_dir: Path, output_dir: Path,
              n_pairs: int = 30, spacing: int = 5,
              min_inliers: int = 40) -> dict:

    frame_paths = sorted(frames_dir.glob("frame_*.png"))
    if not frame_paths:
        frame_paths = sorted(frames_dir.glob("frame_*.jpg"))
    if not frame_paths:
        raise FileNotFoundError(f"No frames found in {frames_dir}")

    print(f"Found {len(frame_paths)} frames. Sampling {n_pairs} pairs (spacing={spacing}).")

    # Read first frame to get image size
    img0 = cv2.imread(str(frame_paths[0]))
    H, W = img0.shape[:2]
    print(f"Image size: {W}×{H}")

    # Sample frame pairs
    max_start = len(frame_paths) - spacing - 1
    if max_start < n_pairs:
        n_pairs = max_start
    step = max(1, max_start // n_pairs)
    starts = list(range(0, min(max_start, step * n_pairs), step))[:n_pairs]

    focal_estimates: list[float] = []
    all_pts_a: list[np.ndarray] = []
    all_pts_b: list[np.ndarray] = []

    for i in starts:
        img_a = cv2.imread(str(frame_paths[i]))
        img_b = cv2.imread(str(frame_paths[i + spacing]))
        gray_a = cv2.cvtColor(img_a, cv2.COLOR_BGR2GRAY)
        gray_b = cv2.cvtColor(img_b, cv2.COLOR_BGR2GRAY)

        pts_a = detect_corners(gray_a)
        pts_b, ok = track_lk(gray_a, gray_b, pts_a)

        pts_a = pts_a[ok]
        pts_b = pts_b[ok]
        if len(pts_a) < min_inliers:
            continue

        # Fundamental matrix
        F, mask = cv2.findFundamentalMat(
            pts_a[:, 0], pts_b[:, 0],
            cv2.FM_RANSAC, ransacReprojThreshold=1.5, confidence=0.999,
        )
        if F is None or mask is None:
            continue

        inliers = mask.ravel() == 1
        if inliers.sum() < min_inliers:
            continue

        f_est = focal_from_F(F, W, H)
        if f_est is not None and 0.3 * W < f_est < 1.5 * W:
            focal_estimates.append(f_est)
            all_pts_a.extend(pts_a[inliers].tolist())
            all_pts_b.extend(pts_b[inliers].tolist())

    if not focal_estimates:
        raise RuntimeError("Could not estimate focal length — insufficient feature matches.")

    focal_arr = np.array(focal_estimates)
    fx = float(np.median(focal_arr))
    fy = fx   # assume square pixels
    cx = W / 2.0
    cy = H / 2.0
    calib_nfx = fx / W

    # Estimate k1
    k1 = 0.0
    if len(all_pts_a) > 100:
        pa = np.array(all_pts_a)
        pb = np.array(all_pts_b)
        k1 = estimate_distortion_k1(pa, pb, W, H, fx)

    print(f"\n  Focal estimates:  {len(focal_estimates)} pairs  "
          f"median={fx:.1f}  std={focal_arr.std():.1f}  "
          f"range=[{focal_arr.min():.0f}, {focal_arr.max():.0f}]")
    print(f"  fx={fx:.1f}  fy={fy:.1f}  cx={cx:.1f}  cy={cy:.1f}")
    print(f"  calib_nfx={calib_nfx:.4f}")
    print(f"  k1≈{k1:.4f}  k2=0.000  (rough estimate, no target)")

    # Write calibration file
    output_dir.mkdir(parents=True, exist_ok=True)
    cal_path = output_dir / "camera_intrinsics.txt"
    with open(cal_path, "w") as f:
        f.write(f"Image Size: {W}x{H}\n")
        f.write(f"fx: {fx:.1f} px\n")
        f.write(f"fy: {fy:.1f} px\n")
        f.write(f"cx: {cx:.1f} px\n")
        f.write(f"cy: {cy:.1f} px\n")
        f.write(f"k1: {k1:.4f}\n")
        f.write(f"k2: 0.0000\n")
        f.write(f"# Auto-calibrated from {len(frame_paths)} frames "
                f"({n_pairs} pairs, spacing={spacing})\n")
        f.write(f"# calib_nfx={calib_nfx:.4f}\n")

    print(f"\n  Written: {cal_path}")

    return dict(W=W, H=H, fx=fx, fy=fy, cx=cx, cy=cy,
                k1=k1, calib_nfx=calib_nfx, n_estimates=len(focal_estimates))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames",  required=True, help="Frames directory")
    ap.add_argument("--output",  required=True, help="Output calibration directory")
    ap.add_argument("--pairs",   type=int, default=30, help="Frame pairs to sample")
    ap.add_argument("--spacing", type=int, default=5,  help="Frames between pair")
    args = ap.parse_args()
    calibrate(Path(args.frames), Path(args.output), args.pairs, args.spacing)


if __name__ == "__main__":
    main()
