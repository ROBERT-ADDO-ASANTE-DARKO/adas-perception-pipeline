import argparse
import os
import platform
import sys
from pathlib import Path
import math
import torch
import numpy as np
from deep_sort_pytorch.utils.parser import get_config
from deep_sort_pytorch.deep_sort import DeepSort
from collections import deque
from transformers import pipeline
import time
from PIL import Image

_REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_REPO_ROOT / "YOLOP"))
sys.path.insert(0, str(_REPO_ROOT / "Depth-Anything-V2"))

from lib.config import cfg
from lib.models import get_net
from lib.dataset import LoadImages, LoadStreams
from lib.core.general import non_max_suppression, scale_coords
from lib.utils import plot_one_box, show_seg_result
import torchvision.transforms as transforms
import cv2

FILE = Path(__file__).resolve()
ROOT = FILE.parents[0]  # YOLO root directory
if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))  # add ROOT to PATH
ROOT = Path(os.path.relpath(ROOT, Path.cwd()))  # relative

from models.common import DetectMultiBackend
from utils.dataloaders import IMG_FORMATS, VID_FORMATS, LoadImages, LoadScreenshots, LoadStreams
from utils.general import (LOGGER, Profile, check_file, check_img_size, check_imshow, check_requirements, colorstr, cv2,
                           increment_path, non_max_suppression, print_args, scale_boxes, strip_optimizer, xyxy2xywh)
from utils.plots import Annotator, colors, save_one_box
from utils.torch_utils import select_device, smart_inference_mode

import csv

from ultralytics import SAM

# Load SAM 2 (choose small, base, or large depending on speed/accuracy needs)
sam_model = SAM("sam2_s.pt")

from ultralytics.models.sam import SAM2DynamicInteractivePredictor

# Initialize SAM2 Dynamic Interactive Predictor
overrides = dict(
    conf=0.01, 
    task="segment", 
    mode="predict", 
    imgsz=1024, 
    model="sam2_t.pt",  # or sam2_s.pt, sam2_b.pt, sam2_l.pt
    save=False
)
sam_predictor = SAM2DynamicInteractivePredictor(overrides=overrides, max_obj_num=10)

# Setup log path
depth_log_path = Path("depth_log.csv")
if not depth_log_path.exists():
    with open(depth_log_path, mode='w', newline='') as file:
        writer = csv.writer(file)
        writer.writerow([
            "frame_id", "object_id", "class_id", "label", "bbox_width_px",
            "raw_depth_m", "corrected_depth_m", "fx_estimated", "fx_nominal"
        ])

calibrated_pixels_per_meter = None  # will be set dynamically from first car

previous_depths = {}

'''
class DepthEstimator:
    def __init__(self, model_name="Intel/dpt-large"):
        """
        Initialize depth estimation model
        Options: "Intel/dpt-large", "Intel/dpt-hybrid-midas", "nielsr/dpt-large"
        """
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.depth_estimator = pipeline(
            "depth-estimation", 
            model=model_name,
            device=0 if torch.cuda.is_available() else -1
        )
        
    def estimate_depth(self, image):
        """
        Estimate depth map from RGB image.
        Returns: 
        - raw depth map (in meters)
        - visualized depth (uint8 3-channel)
        """
        rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        pil_image = Image.fromarray(rgb_image)

        # Run depth estimation
        depth_result = self.depth_estimator(pil_image)
        depth_map = np.array(depth_result["depth"])  # in meters

        # Normalize for visualization only
        depth_vis = cv2.normalize(depth_map, None, 0, 255, cv2.NORM_MINMAX)
        depth_vis = np.uint8(depth_vis)
        depth_vis = cv2.applyColorMap(depth_vis, cv2.COLORMAP_PLASMA)

        return depth_map, depth_vis
    
    def get_object_distance(self, depth_map, bbox, camera_params=None):
        """
        Calculate average distance of object from bounding box region
        
        Args:
            depth_map: Raw depth map from model
            bbox: Bounding box coordinates (x1, y1, x2, y2)
            camera_params: Optional camera calibration parameters
        
        Returns:
            distance_meters: Estimated distance in meters
        """
        x1, y1, x2, y2 = [int(coord) for coord in bbox]
        
        # Extract depth values from bounding box region
        roi_depth = depth_map[y1:y2, x1:x2]
        
        # Use median depth to avoid outliers
        median_depth = np.median(roi_depth)
        
        # Convert relative depth to real-world distance
        # This is a simplified conversion - in practice you'd need camera calibration
        # For now, we'll use an empirical scaling factor
        distance_meters = self.depth_to_distance(median_depth, camera_params)
        
        return distance_meters
    
    def depth_to_distance(self, depth_value, camera_params=None):
        """
        Convert depth map value to real-world distance
        This is simplified - real implementation would use camera intrinsics
        """
        # Empirical conversion for typical automotive cameras
        # You would calibrate this based on your specific camera setup
        max_distance = 100  # Maximum detection distance in meters
        min_distance = 1    # Minimum detection distance in meters
        
        # Invert and scale depth value
        normalized_depth = depth_value / np.max(depth_value) if hasattr(depth_value, '__len__') else depth_value
        distance = min_distance + (max_distance - min_distance) * (1 - normalized_depth)
        
        return max(distance, min_distance)
'''

import torch
import numpy as np
import cv2
from PIL import Image
import torch.nn.functional as F

# Optional imports if using Depth Anything V2
try:
    from depth_anything_v2.dpt import DepthAnythingV2
    from huggingface_hub import hf_hub_download
except ImportError:
    DepthAnythingV2 = None

try:
    from depth_anything_3.api import DepthAnything3
except ImportError:
    DepthAnything3 = None

try:
    import tensorrt as _trt_mod
    _TRT_AVAILABLE = True
except ImportError:
    _TRT_AVAILABLE = False

from transformers import DPTFeatureExtractor, DPTForDepthEstimation


class DepthEstimator:
    def __init__(self, model_type="intel-dpt", device=None, **kwargs):
        """
        Unified monocular depth estimator.

        Args:
            model_type (str): "intel-dpt", "depth-anything-v2", "depth-anything-v3",
                              or "depth-anything-v3-trt"
            device (str): "cuda" or "cpu"
            trt_engine_path (str): path to .engine file (for depth-anything-v3-trt)
        """
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model_type = model_type.lower()

        if self.model_type == "intel-dpt":
            print("🧠 Loading Intel DPT depth model...")
            model_name = "Intel/dpt-large"
            self.processor = DPTFeatureExtractor.from_pretrained(model_name)
            self.model = DPTForDepthEstimation.from_pretrained(model_name).to(self.device)
            self.model.eval()

        elif self.model_type == "depth-anything-v2":
            if DepthAnythingV2 is None:
                raise ImportError("Depth Anything V2 not installed. Clone from https://github.com/DepthAnything/Depth-Anything-V2")

            if self.device == "cpu":
                print("⚠️  depth-anything-v2 is optimised for CUDA. Running on CPU — Flash Attention backends will be skipped.")
                # Silence xformers "not supported" chatter for CPU-incompatible kernels
                import logging
                logging.getLogger("xformers").setLevel(logging.ERROR)

            print("🧠 Loading Depth Anything V2 (Base, ViT-B encoder)...")
            self.model = DepthAnythingV2(
                encoder="vitb",
                features=128,
                out_channels=[96, 192, 384, 768]
            ).to(self.device)

            # Load pretrained weights from Hugging Face Hub
            weights_path = hf_hub_download(
                repo_id="depth-anything/Depth-Anything-V2-Base",
                filename="depth_anything_v2_vitb.pth",
                repo_type="model"
            )
            state_dict = torch.load(weights_path, map_location=self.device)
            self.model.load_state_dict(state_dict)
            self.model.eval()

        elif self.model_type == "depth-anything-v3":
            if DepthAnything3 is None:
                raise ImportError(
                    "Depth Anything V3 not installed. Install with: pip install depth-anything-3"
                )

            print("🧠 Loading Depth Anything V3 Mono (Large)...")
            # DA3Mono-Large is optimized for single-image depth estimation
            #self.model = DepthAnything3.from_pretrained("depth-anything/DA3NESTED-GIANT-LARGE")
            self.model = DepthAnything3.from_pretrained("depth-anything/DA3METRIC-LARGE")
            self.model = self.model.to(device=self.device)
            self.model.eval()

        elif self.model_type == "depth-anything-v3-trt":
            if not _TRT_AVAILABLE:
                raise ImportError("TensorRT not available. Install tensorrt package.")
            import os
            engine_path = kwargs.get("trt_engine_path", "da3metric_large_fp16.engine")
            if not os.path.isfile(engine_path):
                raise FileNotFoundError(f"TRT engine not found: {engine_path}")
            print(f"[DepthEstimator] Loading TRT engine: {engine_path} ...")
            _logger = _trt_mod.Logger(_trt_mod.Logger.WARNING)
            _runtime = _trt_mod.Runtime(_logger)
            with open(engine_path, "rb") as f:
                self._trt_engine = _runtime.deserialize_cuda_engine(f.read())
            self._trt_ctx = self._trt_engine.create_execution_context()
            # Fixed engine shape: (1, 1, 3, 406, 504)
            self._trt_H, self._trt_W = 406, 504
            self._trt_ctx.set_input_shape("image", (1, 1, 3, self._trt_H, self._trt_W))
            self._trt_input  = torch.empty((1, 1, 3, self._trt_H, self._trt_W),
                                           dtype=torch.float32, device="cuda")
            self._trt_output = torch.empty((self._trt_H, self._trt_W),
                                           dtype=torch.float32, device="cuda")
            self._trt_ctx.set_tensor_address("image", self._trt_input.data_ptr())
            self._trt_ctx.set_tensor_address("depth", self._trt_output.data_ptr())
            # Precompute ImageNet normalization constants as CUDA tensors for speed
            self._trt_mean = torch.tensor([0.485, 0.456, 0.406],
                                          device="cuda").view(3, 1, 1)
            self._trt_std  = torch.tensor([0.229, 0.224, 0.225],
                                          device="cuda").view(3, 1, 1)
            print(f"[DepthEstimator] TRT engine ready (input {self._trt_H}×{self._trt_W})")

        else:
            raise ValueError(f"Unsupported model_type: {self.model_type}")

    def estimate_depth(self, image_bgr):
        """
        Estimate depth map and a colorized visualization.
        Works for Intel DPT, Depth Anything V2, and Depth Anything V3.
        """
        if self.model_type == "intel-dpt":
            from PIL import Image

            image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
            pil_image = Image.fromarray(image_rgb)

            inputs = self.processor(images=pil_image, return_tensors="pt")
            inputs = {k: v.to(self.device) for k, v in inputs.items()}

            with torch.no_grad():
                outputs = self.model(**inputs)
                depth_pred = outputs.predicted_depth
                if depth_pred.ndim == 3:
                    depth_pred = depth_pred.unsqueeze(1)

            depth_resized = F.interpolate(
                depth_pred,
                size=image_bgr.shape[:2],
                mode="bicubic",
                align_corners=False
            ).squeeze().cpu().numpy().astype(np.float32)

        elif self.model_type == "depth-anything-v2":
            # The model directly accepts OpenCV BGR or RGB images
            with torch.no_grad():
                if self.device == "cpu":
                    # Flash Attention backends (fa2, fa3, cutlass) require CUDA.
                    # Force PyTorch's plain math kernel to avoid the warnings/errors.
                    try:
                        from torch.nn.attention import sdpa_kernel, SDPBackend
                        with sdpa_kernel(SDPBackend.MATH):
                            depth_resized = self.model.infer_image(image_bgr)
                    except (ImportError, AttributeError):
                        # Older PyTorch — fall back; xformers will warn but still work
                        depth_resized = self.model.infer_image(image_bgr)
                else:
                    depth_resized = self.model.infer_image(image_bgr)
                depth_resized = depth_resized.astype(np.float32)

        elif self.model_type == "depth-anything-v3":
            from PIL import Image

            image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
            pil_image = Image.fromarray(image_rgb)

            with torch.no_grad():
                prediction = self.model.inference([pil_image])

                # DA3 returns a Prediction object (NOT a dict)
                depth_tensor = prediction.depth[0]   # [H, W]

                if isinstance(depth_tensor, torch.Tensor):
                    depth_resized = depth_tensor.cpu().numpy().astype(np.float32)
                else:
                    depth_resized = depth_tensor.astype(np.float32)

                if depth_resized.shape != image_bgr.shape[:2]:
                    depth_resized = cv2.resize(
                        depth_resized,
                        (image_bgr.shape[1], image_bgr.shape[0]),
                        interpolation=cv2.INTER_LINEAR
                    )

        elif self.model_type == "depth-anything-v3-trt":
            orig_h, orig_w = image_bgr.shape[:2]
            # Preprocess: resize to engine's fixed (406, 504), normalize
            rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
            rgb_r = cv2.resize(rgb, (self._trt_W, self._trt_H),
                               interpolation=cv2.INTER_LINEAR)
            t = torch.from_numpy(rgb_r).float().to("cuda").permute(2, 0, 1) / 255.0
            t = (t - self._trt_mean) / self._trt_std
            self._trt_input.copy_(t.unsqueeze(0).unsqueeze(0))
            # Run TRT inference
            stream = torch.cuda.current_stream().cuda_stream
            self._trt_ctx.execute_async_v3(stream)
            torch.cuda.synchronize()
            depth_trt = self._trt_output.cpu().numpy()   # (406, 504) float32
            # Upsample back to original frame resolution
            if (orig_h, orig_w) != (self._trt_H, self._trt_W):
                depth_resized = cv2.resize(depth_trt, (orig_w, orig_h),
                                           interpolation=cv2.INTER_LINEAR)
            else:
                depth_resized = depth_trt

        # Normalize for visualization
        depth_vis = cv2.normalize(depth_resized, None, 0, 255, cv2.NORM_MINMAX)
        depth_vis = np.uint8(depth_vis)
        depth_vis = cv2.applyColorMap(depth_vis, cv2.COLORMAP_PLASMA)

        return depth_resized, depth_vis

import numpy as np
import cv2

class YawKalman:
    def __init__(self):
        self.kf = cv2.KalmanFilter(2, 1)  # [yaw, delta_yaw]
        self.kf.transitionMatrix = np.array([[1, 1], [0, 1]], dtype=np.float32)
        self.kf.measurementMatrix = np.array([[1, 0]], dtype=np.float32)
        self.kf.processNoiseCov = np.array([[1e-3, 0], [0, 1e-4]], dtype=np.float32)
        self.kf.measurementNoiseCov = np.array([[1e-2]], dtype=np.float32)
        self.kf.errorCovPost = np.eye(2, dtype=np.float32) * 0.1
        self.kf.statePost = np.zeros((2, 1), dtype=np.float32)

    def predict(self):
        pred = self.kf.predict()
        return float(pred[0])

    def correct(self, measured_yaw):
        # Wrap angle to [-pi, pi]
        yaw = (measured_yaw + np.pi) % (2 * np.pi) - np.pi
        corrected = self.kf.correct(np.array([[yaw]], dtype=np.float32))
        return float(corrected[0])

class PositionKalman:
    def __init__(self):
        self.kf = cv2.KalmanFilter(4, 2)  # [x, y, dx, dy]
        self.kf.transitionMatrix = np.array([
            [1, 0, 1, 0],
            [0, 1, 0, 1],
            [0, 0, 1, 0],
            [0, 0, 0, 1]
        ], dtype=np.float32)

        self.kf.measurementMatrix = np.array([
            [1, 0, 0, 0],
            [0, 1, 0, 0]
        ], dtype=np.float32)

        self.kf.processNoiseCov = np.eye(4, dtype=np.float32) * 1e-2
        self.kf.measurementNoiseCov = np.eye(2, dtype=np.float32) * 1e-1
        self.kf.errorCovPost = np.eye(4, dtype=np.float32) * 0.1
        self.kf.statePost = np.zeros((4, 1), dtype=np.float32)

    def predict(self):
        pred = self.kf.predict()
        return int(pred[0]), int(pred[1])

    def correct(self, measured_x, measured_y):
        meas = np.array([[measured_x], [measured_y]], dtype=np.float32)
        corrected = self.kf.correct(meas)
        return int(corrected[0]), int(corrected[1])

from collections import deque
import numpy as np
import cv2
from scipy.spatial import cKDTree  # Faster implementation
from collections import defaultdict

class EnhancedPseudoLidarBEV:
    def __init__(self, canvas_size=400, scale=5.0, buffer_size=15, max_range=80.0):
        self.canvas_size = canvas_size
        self.scale = scale
        self.buffer = deque(maxlen=buffer_size)
        self.max_range = max_range
        self.center_x = canvas_size // 2
        self.center_y = canvas_size - 20
        self.height_colormap = cv2.COLORMAP_JET
        self.grid_spacing = 10
        self.grid_color = (50, 50, 50)
        self.vehicle_history = defaultdict(lambda: deque(maxlen=20))
        self.clean_frame = None  # will be set externally before update_and_overlay

    def depth_to_bev_points(self, depth_map, K, clean_rgb_frame=None):
        h, w = depth_map.shape
        fx, fy = K[0, 0], K[1, 1]
        cx, cy = K[0, 2], K[1, 2]
        ys, xs = np.meshgrid(np.arange(h), np.arange(w), indexing='ij')
        mask = (ys > h * 0.4) & (depth_map > 0.1) & (depth_map < self.max_range)

        z = depth_map[mask]
        x = (xs[mask] - cx) * z / fx
        y = (ys[mask] - cy) * z / fy

        if clean_rgb_frame is not None:
            colors = clean_rgb_frame[ys[mask], xs[mask]]
        else:
            norm_height = np.clip((y + 2.0) / 4.0, 0, 1)
            colors = (norm_height * 255).astype(np.uint8)
            colors = cv2.applyColorMap(colors, self.height_colormap)
            colors = colors.squeeze()

        return np.column_stack((x, y, z)), colors

    def render_bev(self, points, colors=None):
        """
        Render a top-down BEV canvas from 2D or 3D point input.
        If points include y (height), it's ignored in rendering.
        """
        canvas = np.zeros((self.canvas_size, self.canvas_size, 3), dtype=np.uint8)
        self._draw_grid(canvas)

        if len(points) == 0:
            return canvas

        # If 3D points: extract x and z only
        if points.shape[1] == 3:
            x, z = points[:, 0], points[:, 2]
        elif points.shape[1] == 2:
            x, z = points[:, 0], points[:, 1]
        else:
            raise ValueError("Expected point shape (N, 2) or (N, 3), got: " + str(points.shape))

        canvas_x = (self.center_x + x * self.scale).astype(int)
        canvas_y = (self.center_y - z * self.scale).astype(int)

        valid = (canvas_x >= 0) & (canvas_x < self.canvas_size) & \
                (canvas_y >= 0) & (canvas_y < self.canvas_size)

        canvas_x = canvas_x[valid]
        canvas_y = canvas_y[valid]

        if colors is not None:
            colors = colors[valid]
            for x_px, y_px, color in zip(canvas_x, canvas_y, colors):
                cv2.circle(canvas, (x_px, y_px), 1, color.tolist(), -1)
        else:
            for x_px, y_px in zip(canvas_x, canvas_y):
                cv2.circle(canvas, (x_px, y_px), 1, (0, 255, 255), -1)

        return canvas

    def _draw_grid(self, canvas):
        for x in range(-50, 51, self.grid_spacing):
            canvas_x = int(self.center_x + x * self.scale)
            if 0 <= canvas_x < self.canvas_size:
                cv2.line(canvas, (canvas_x, 0), (canvas_x, self.canvas_size), self.grid_color, 1)
                cv2.putText(canvas, f"{abs(x)}m", (canvas_x - 15, self.canvas_size - 5),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)

        for z in range(0, int(self.max_range) + 1, self.grid_spacing):
            canvas_y = int(self.center_y - z * self.scale)
            if 0 <= canvas_y < self.canvas_size:
                cv2.line(canvas, (0, canvas_y), (self.canvas_size, canvas_y), self.grid_color, 1)
                cv2.putText(canvas, f"{z}m", (10, canvas_y - 5),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)

    def update_vehicle_positions(self, tracked_boxes, categories, depth_map, K):
        for i, box in enumerate(tracked_boxes):
            x1, y1, x2, y2 = map(int, box)
            cx = (x1 + x2) // 2
            cy = y2
            if 0 <= cy < depth_map.shape[0] and 0 <= cx < depth_map.shape[1]:
                z = depth_map[cy, cx]
                if 0.1 < z < self.max_range:
                    fx = K[0, 0]
                    cx0 = K[0, 2]
                    x = (cx - cx0) * z / fx
                    class_id = categories[i]
                    color = colorLabels(class_id) if 'colorLabels' in globals() else (0, 0, 255)
                    track_id = i  # ideally replace with real track ID
                    self.vehicle_history[track_id].append((x, z, color))

    def draw_vehicle_trails(self, canvas):
        for track_id, history in self.vehicle_history.items():
            if len(history) < 2:
                continue
            points = []
            for x, z, color in history:
                cx = int(self.center_x + x * self.scale)
                cy = int(self.center_y - z * self.scale)
                points.append((cx, cy))
                cv2.circle(canvas, (cx, cy), 3, color, -1)
            for i in range(1, len(points)):
                alpha = i / len(points)
                faded = tuple(int(c * alpha) for c in history[i][2])
                cv2.line(canvas, points[i - 1], points[i], faded, 1)

    def update_and_overlay(self, frame, depth_map, K, tracked_boxes=None, 
                           categories=None, overlay_pos=(10, 10)):
        if self.clean_frame is not None:
            points, colors = self.depth_to_bev_points(depth_map, K, self.clean_frame)
        else:
            points, colors = self.depth_to_bev_points(depth_map, K)

        self.buffer.append((points, colors))

        all_points = np.vstack([p for p, _ in self.buffer]) if self.buffer else np.array([])
        all_colors = np.vstack([c for _, c in self.buffer]) if self.buffer else None
        bev_map = self.render_bev(all_points, all_colors)

        # === Draw bounding boxes in BEV
        if tracked_boxes is not None and categories is not None:
            for i, box in enumerate(tracked_boxes):
                x1, y1, x2, y2 = map(int, box)
                cx = (x1 + x2) // 2
                cy = y2
                if 0 <= cy < depth_map.shape[0] and 0 <= cx < depth_map.shape[1]:
                    z = depth_map[cy, cx]
                    if 0.1 < z < self.max_range:
                        fx = K[0, 0]
                        cx0 = K[0, 2]
                        x = (cx - cx0) * z / fx
                        canvas_x = int(self.center_x + x * self.scale)
                        canvas_y = int(self.center_y - z * self.scale)
                        box_px = int(1.5 * self.scale)
                        color = colorLabels(categories[i]) if 'colorLabels' in globals() else (0, 0, 255)
                        cv2.rectangle(bev_map,
                                      (canvas_x - box_px, canvas_y - box_px),
                                      (canvas_x + box_px, canvas_y + box_px),
                                      color, 1)

            # Optional: Draw trails
            self.update_vehicle_positions(tracked_boxes, categories, depth_map, K)
            #self.draw_vehicle_trails(bev_map)

        #self._add_bev_legend(bev_map)

        h_bev, w_bev = bev_map.shape[:2]
        h_frame, w_frame = frame.shape[:2]
        x_offset = 10
        y_offset = h_frame - h_bev - 10
        if y_offset < 0:
            y_offset = 0
            scale_factor = h_frame / h_bev
            bev_map = cv2.resize(bev_map, (int(w_bev * scale_factor), h_frame))
            h_bev, w_bev = bev_map.shape[:2]

        try:
            frame[y_offset:y_offset + h_bev, x_offset:x_offset + w_bev] = bev_map
            cv2.putText(frame, "BEV Point Cloud", (x_offset, y_offset - 5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        except Exception as e:
            print(f"Warning: BEV overlay failed - {str(e)}")

        return frame

    def export_to_ply(self, filepath="bev_cloud.ply"):
        """
        Export the accumulated pseudo-lidar BEV point cloud as a .ply file.
        Points are in (x, 0, z) format with RGB color.
        """
        if not self.buffer:
            print("No points to export.")
            return

        all_points = np.vstack([p for p, _ in self.buffer])
        all_colors = np.vstack([c for _, c in self.buffer])
        
        # Format to (x, y=0, z) and RGB
        points_xyz = np.column_stack((all_points[:, 0], np.zeros_like(all_points[:, 0]), all_points[:, 1]))
        colors_rgb = all_colors[:, :3]

        # Write header
        with open(filepath, 'w') as f:
            f.write("ply\n")
            f.write("format ascii 1.0\n")
            f.write(f"element vertex {len(points_xyz)}\n")
            f.write("property float x\n")
            f.write("property float y\n")
            f.write("property float z\n")
            f.write("property uchar red\n")
            f.write("property uchar green\n")
            f.write("property uchar blue\n")
            f.write("end_header\n")
            
            for (x, y, z), (r, g, b) in zip(points_xyz, colors_rgb):
                f.write(f"{x:.3f} {y:.3f} {z:.3f} {r} {g} {b}\n")

        print(f"✅ PLY point cloud saved to {filepath}")

    def export_full_pointcloud_to_ply(self, filepath="full_cloud.ply", K=None):
        """
        Export full 3D pseudo-lidar point cloud (x, y, z, r, g, b) to a .ply file.
        Uses most recent RGBD buffer and reprojects height (y).
        """
        if not self.buffer:
            print("⚠️ No data in buffer to export.")
            return

        all_points = []
        all_colors = []

        for (xz, colors) in self.buffer:
            if xz.shape[1] == 2:
                print("⚠️ Only XZ data available; can't export full 3D without Y.")
                return

        print("⚠️ This method assumes full (x, y, z) input; please modify depth_to_bev_points to return y.")

        # --- OPTIONAL: If you've already computed (x, y, z), change buffer structure and use this block:
        # for (xyz, colors) in self.buffer:
        #     all_points.append(xyz)
        #     all_colors.append(colors)
        #
        # all_points = np.vstack(all_points)
        # all_colors = np.vstack(all_colors)

        # --- Example fallback to 2.5D using zeros for Y-axis:
        for (xz, colors) in self.buffer:
            xz = np.asarray(xz)
            xyz = np.column_stack((xz[:, 0], np.zeros_like(xz[:, 0]), xz[:, 1]))
            all_points.append(xyz)
            all_colors.append(colors)

        all_points = np.vstack(all_points)
        all_colors = np.vstack(all_colors)

        with open(filepath, 'w') as f:
            f.write("ply\n")
            f.write("format ascii 1.0\n")
            f.write(f"element vertex {len(all_points)}\n")
            f.write("property float x\n")
            f.write("property float y\n")
            f.write("property float z\n")
            f.write("property uchar red\n")
            f.write("property uchar green\n")
            f.write("property uchar blue\n")
            f.write("end_header\n")

            for (x, y, z), (r, g, b) in zip(all_points, all_colors):
                f.write(f"{x:.3f} {y:.3f} {z:.3f} {r} {g} {b}\n")

        print(f"✅ Full 3D point cloud saved to {filepath}")

    def export_bev_pointcloud_to_ply(self, filepath="output/bev_topdown.ply"):
        """
        Export BEV-style oriented 3D point cloud: (x, y_bev, z_height) with RGB
        """
        import os
        os.makedirs(os.path.dirname(filepath), exist_ok=True)

        if not self.buffer:
            print("⚠️ No data in buffer.")
            return

        all_points = []
        all_colors = []

        for (xyz, colors) in self.buffer:
            if xyz.shape[1] == 2:
                print("⚠️ Only XZ available. Cannot rotate to BEV without Y.")
                return
            all_points.append(xyz)
            all_colors.append(colors)

        all_points = np.vstack(all_points)
        all_colors = np.vstack(all_colors)

        # Rotate: x → x, y → z_bev, z → y_bev
        x = all_points[:, 0]
        y = all_points[:, 1]
        z = all_points[:, 2]
        x_bev = x
        y_bev = z  # forward becomes vertical
        z_bev = -y  # camera-down becomes BEV up

        points_bev = np.column_stack((x_bev, y_bev, z_bev))

        with open(filepath, 'w') as f:
            f.write("ply\n")
            f.write("format ascii 1.0\n")
            f.write(f"element vertex {len(points_bev)}\n")
            f.write("property float x\n")
            f.write("property float y\n")
            f.write("property float z\n")
            f.write("property uchar red\n")
            f.write("property uchar green\n")
            f.write("property uchar blue\n")
            f.write("end_header\n")
            for (x, y, z), (r, g, b) in zip(points_bev, all_colors):
                f.write(f"{x:.3f} {y:.3f} {z:.3f} {r} {g} {b}\n")

        print(f"✅ Saved BEV-oriented point cloud to: {filepath}")

    def export_pointcloud_with_3d_boxes(
        self, points_xyz, colors_rgb,
        box_list,
        filepath="output/pointcloud_with_boxes.ply"
    ):
        """
        points_xyz: N x 3 array of point cloud
        colors_rgb: N x 3 array of RGB values
        box_list: list of (center, size, yaw, color)
        """
        os.makedirs(os.path.dirname(filepath), exist_ok=True)

        verts = list(points_xyz)
        colors = list(colors_rgb)
        lines = []

        for box_id, (center, size, yaw, color) in enumerate(box_list):
            box_pts, box_lines, box_color = get_bbox_lines(center, size, yaw, color)
            idx_offset = len(verts)
            verts.extend(box_pts)
            colors.extend([box_color] * len(box_pts))
            lines.extend([(i0 + idx_offset, i1 + idx_offset) for i0, i1 in box_lines])

        with open(filepath, 'w') as f:
            f.write("ply\n")
            f.write("format ascii 1.0\n")
            f.write(f"element vertex {len(verts)}\n")
            f.write("property float x\nproperty float y\nproperty float z\n")
            f.write("property uchar red\nproperty uchar green\nproperty uchar blue\n")
            f.write(f"element edge {len(lines)}\n")
            f.write("property int vertex1\nproperty int vertex2\n")
            f.write("end_header\n")
            for (x, y, z), (r, g, b) in zip(verts, colors):
                f.write(f"{x:.3f} {y:.3f} {z:.3f} {r} {g} {b}\n")
            for v1, v2 in lines:
                f.write(f"{v1} {v2}\n")

        print(f"✅ Exported 3D point cloud + boxes to {filepath}")

import os
import numpy as np
import open3d as o3d

class TexturedPointCloudExporter:
    def __init__(self, output_dir='output', max_range=80.0):
        self.output_dir = output_dir
        self.max_range = max_range
        os.makedirs(self.output_dir, exist_ok=True)

    def export(self, depth_map, rgb_image, K, filename='textured_pointcloud.ply',
            tracked_boxes=None, categories=None, use_semantic=False):
        """
        Generate and save a textured or semantic-colored point cloud.

        Args:
            depth_map (np.ndarray): Depth map (float32, meters)
            rgb_image (np.ndarray): RGB image (uint8, HxWx3)
            K (np.ndarray): 3x3 camera intrinsics matrix
            filename (str): Name of output .ply file
            tracked_boxes (list): Detected bounding boxes [x1, y1, x2, y2]
            categories (list): Corresponding category IDs
            use_semantic (bool): If True, recolor points by category instead of texture
        """
        h, w = depth_map.shape
        fx, fy = K[0, 0], K[1, 1]
        cx, cy = K[0, 2], K[1, 2]

        # Create pixel coordinate grid
        ys, xs = np.meshgrid(np.arange(h), np.arange(w), indexing='ij')
        z = depth_map.astype(np.float32)

        # Mask invalid depths
        valid = (z > 0.1) & (z < self.max_range)
        x = (xs - cx) * z / fx
        y = (ys - cy) * z / fy

        # Form 3D coordinates
        xyz = np.stack((x[valid], -y[valid], z[valid]), axis=-1)  # Flip y for Open3D convention

        # Default: use RGB texture
        colors = rgb_image[valid].astype(np.float32) / 255.0

        if use_semantic and tracked_boxes is not None and categories is not None:
            # Initialize all as gray
            colors[:] = [0.5, 0.5, 0.5]

            for i, box in enumerate(tracked_boxes):
                x1, y1, x2, y2 = map(int, box)
                class_id = int(categories[i])

                # Map to 2D mask indices
                mask = (xs >= x1) & (xs <= x2) & (ys >= y1) & (ys <= y2) & valid

                # Assign semantic colors
                if class_id == 2:   # car
                    colors[mask[valid]] = [1.0, 0.0, 0.0]   # red
                elif class_id == 7: # truck
                    colors[mask[valid]] = [0.0, 0.0, 1.0]   # blue
                elif class_id == 0: # person
                    colors[mask[valid]] = [1.0, 1.0, 0.0]   # yellow
                else:
                    colors[mask[valid]] = [0.5, 0.5, 0.5]   # gray fallback

        # Create Open3D point cloud
        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(xyz)
        pcd.colors = o3d.utility.Vector3dVector(colors)

        # Optional: Downsample and remove noise
        pcd = pcd.voxel_down_sample(voxel_size=0.1)
        pcd, _ = pcd.remove_statistical_outlier(nb_neighbors=20, std_ratio=2.0)

        # Save
        ply_path = os.path.join(self.output_dir, filename)
        o3d.io.write_point_cloud(ply_path, pcd)
        print(f"✅ Saved {'semantic' if use_semantic else 'textured'} point cloud: {ply_path}")

        return ply_path

    # Points sampled along each box edge so wireframes are visible in any PLY viewer.
    # PLY's 'element edge' is ignored by CloudCompare, MeshLab, and Potree —
    # sampled points are universally rendered.
    _EDGE_SAMPLES = 20

    def export_with_3d_boxes(self, depth_map, rgb_image, K, filename, boxes):
        """
        Export a textured point cloud with 3D bounding box wireframes as a
        single PLY file.  Each box edge is emitted as _EDGE_SAMPLES densely
        sampled coloured points so the wireframe is visible in any viewer
        (CloudCompare, MeshLab, Potree) without relying on 'element edge'.

        boxes: list of (corners_8x3, color) from
               Stabilized3DBoundingBox.get_boxes_for_ply().
        """
        os.makedirs(self.output_dir, exist_ok=True)

        h, w = depth_map.shape
        fx, fy = K[0, 0], K[1, 1]
        cx, cy = K[0, 2], K[1, 2]

        ys, xs = np.meshgrid(np.arange(h), np.arange(w), indexing='ij')
        z = depth_map.astype(np.float32)

        # Sky removal:
        # 1. Row mask — skip the top 35% of the image (always sky in dashcam)
        horizon_row = int(h * 0.35)
        # 2. After projection, drop points more than 3 m above camera (sky leakage)
        camera_height_m = 1.4   # approximate dashcam mount height
        max_height_above_ground = camera_height_m + 3.0  # metres

        valid = (z > 0.1) & (z < self.max_range) & (ys >= horizon_row)

        x_cam = (xs - cx) * z / fx
        y_cam = (ys - cy) * z / fy

        # y_cam is positive downward; -y_cam is positive upward.
        # Points above camera: -y_cam > max_height_above_ground
        height_above_cam = -y_cam   # positive = above camera optical centre
        valid = valid & (height_above_cam < max_height_above_ground)

        pts_xyz = np.stack((x_cam[valid], -y_cam[valid], z[valid]), axis=-1)
        pts_rgb = rgb_image[valid].astype(np.uint8)

        # Downsample and denoise via Open3D, then extract raw arrays for writing
        import open3d as o3d
        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(pts_xyz)
        pcd.colors = o3d.utility.Vector3dVector(pts_rgb.astype(np.float32) / 255.0)
        pcd = pcd.voxel_down_sample(voxel_size=0.1)
        pcd, _ = pcd.remove_statistical_outlier(nb_neighbors=20, std_ratio=2.0)
        pts_xyz = np.asarray(pcd.points)
        pts_rgb = (np.asarray(pcd.colors) * 255).astype(np.uint8)

        # Append densely sampled points along each box edge
        box_edges = Stabilized3DBoundingBox._BOX_EDGES
        n = self._EDGE_SAMPLES
        ts = np.linspace(0.0, 1.0, n)

        extra_xyz = []
        extra_rgb = []
        for corners, color in boxes:
            for s, e in box_edges:
                p0, p1 = corners[s], corners[e]
                for t in ts:
                    extra_xyz.append(p0 + t * (p1 - p0))
                    extra_rgb.append(color)

        all_xyz = np.concatenate([pts_xyz, np.array(extra_xyz)], axis=0) if extra_xyz else pts_xyz
        all_rgb = np.concatenate([pts_rgb, np.array(extra_rgb, dtype=np.uint8)], axis=0) if extra_rgb else pts_rgb

        ply_path = os.path.join(self.output_dir, filename)
        with open(ply_path, 'w') as f:
            f.write("ply\nformat ascii 1.0\n")
            f.write(f"element vertex {len(all_xyz)}\n")
            f.write("property float x\nproperty float y\nproperty float z\n")
            f.write("property uchar red\nproperty uchar green\nproperty uchar blue\n")
            f.write("end_header\n")
            for (px, py, pz), (r, g, b) in zip(all_xyz, all_rgb):
                f.write(f"{px:.3f} {py:.3f} {pz:.3f} {int(r)} {int(g)} {int(b)}\n")

        print(f"✅ Saved point cloud + {len(boxes)} 3D box wireframes ({n} pts/edge): {ply_path}")
        return ply_path

import numpy as np
import cv2
import math
from collections import deque, defaultdict

class Stabilized3DBoundingBox:
    """
    KITTI-style 3D bounding box estimator using metric depth from Depth Anything V2.

    Key difference from the previous implementation:
    - Width and height are measured directly from the depth-lifted 2D frustum,
      not from a scaled template.
    - The 3D box center is computed from actual observed geometry, not just
      the unprojected bottom-center pixel.
    - Length uses a class prior but is corrected by depth gradient across the
      detection box to account for vehicle heading angle.
    - All box parameters match KITTI format:
        (h, w, l, x, y, z, rotation_y) in camera coordinates (metres),
        where (x,y,z) is the bottom-face center of the box.
    """

    # Class-prior dimensions (h, w, l) in metres — KITTI averages
    CLASS_DIMS = {
        0:  (1.75, 0.60, 0.80),   # person
        2:  (1.52, 1.63, 3.88),   # car
        3:  (1.50, 0.60, 1.76),   # motorbike
        5:  (3.20, 2.50, 11.0),   # bus
        7:  (3.00, 2.40,  8.0),   # truck
    }
    DEFAULT_DIMS = (1.52, 1.63, 3.88)  # car fallback

    def __init__(self, K=None):
        if K is not None:
            self.K = K
        else:
            # Intrinsics for 704x576 frame, 70 deg FOV
            fx, fy = 400, 400
            cx, cy = 315.497368, 306.921191
            self.K = np.array([[fx, 0, cx],
                               [0, fy, cy],
                               [0,  0,  1]], dtype=np.float64)

        self.object_states = defaultdict(lambda: {
            # Depth history for temporal smoothing
            'depth_history': deque(maxlen=7),
            # Smoothed KITTI box params: [h, w, l, x, y, z, ry]
            'box_ema': None,
            # Position and yaw Kalman filters
            'yaw_kalman':  YawKalman(),
            'pos_kalman':  PositionKalman(),
            # For yaw estimation from motion
            'position_history': deque(maxlen=5),
            'confidence': 0.0,
            'last_corners_2d': None,
        })
        self.ema_alpha = 0.45

    # ------------------------------------------------------------------
    # Core: lift 2D detection to KITTI 3D box using metric depth
    # ------------------------------------------------------------------

    def estimate_box(self, bbox, depth_map, class_id, track_id):
        """
        Estimate a KITTI-style 3D box from a 2D detection and metric depth map.

        Returns dict with keys: h, w, l, x, y, z, ry
        All in camera coordinates (metres). (x,y,z) = bottom-face center.
        """
        x1, y1, x2, y2 = map(int, bbox)
        fx = self.K[0, 0];  fy = self.K[1, 1]
        cx = self.K[0, 2];  cy = self.K[1, 2]
        frame_h, frame_w = depth_map.shape[:2]

        # ---- 0. Partial detection guard ----
        # If the box spans more than 45% of frame width or starts within 20px
        # of the frame edge, it is likely a partial detection (bonnet, clipped
        # vehicle) that will produce an unreliably large frustum. Skip it.
        box_w_px = x2 - x1
        box_h_px = y2 - y1
        if box_w_px > frame_w * 0.45:
            return None
        if x1 < 20 or x2 > frame_w - 20:
            return None

        # ---- 1. Robust depth at the object ----
        # Sample the middle vertical band of the box (avoid very top which
        # catches sky/background and very bottom which catches road surface).
        y_sample_start = y1 + box_h_px // 3
        y_sample_end   = y1 + box_h_px * 2 // 3
        y_sample_start = max(0, min(y_sample_start, frame_h - 1))
        y_sample_end   = max(0, min(y_sample_end,   frame_h))
        y_end   = min(y2, frame_h)
        x_start = max(0, x1);  x_end = min(x2, frame_w)

        roi_depth = depth_map[y_sample_start:y_sample_end, x_start:x_end]
        valid_depths = roi_depth[(roi_depth > 1.5) & (roi_depth < 120.0)]

        if len(valid_depths) < 5:
            return None

        # Median of the middle band is more stable than a low percentile now
        # that we are no longer sampling the ground-contact row.
        z = float(np.median(valid_depths))
        z = self.stabilize_depth(track_id, z)

        # ---- 2. Lift 2D box corners to 3D camera space ----
        corners_2d = np.array([
            [x1, y1], [x2, y1],
            [x2, y2], [x1, y2],
        ], dtype=np.float64)

        X = (corners_2d[:, 0] - cx) * z / fx
        Y = (corners_2d[:, 1] - cy) * z / fy
        pts3d = np.stack([X, Y, np.full(4, z)], axis=1)

        # ---- 3. Measure observed width and height in metres ----
        observed_w = float(np.linalg.norm(pts3d[1] - pts3d[0]))
        observed_h = float(np.linalg.norm(pts3d[3] - pts3d[0]))

        # ---- 4. Blend observation with class prior ----
        prior_h, prior_w, prior_l = self.CLASS_DIMS.get(class_id, self.DEFAULT_DIMS)

        blend = 0.70
        w = blend * observed_w + (1 - blend) * prior_w
        h = blend * observed_h + (1 - blend) * prior_h

        # Hard clamp: never more than 1.5x the class prior (catches frustum blowup)
        w = min(w, prior_w * 1.5)
        h = min(h, prior_h * 1.5)

        # ---- 5. Estimate yaw ----
        cx_px = (x1 + x2) / 2.0
        cy_px = (y1 + y2) / 2.0
        ry = self._estimate_yaw(track_id, cx_px, cy_px, bbox, depth_map,
                                x_start, x_end, y_sample_start, y_sample_end,
                                fx, cx, z)

        # ---- 6. Estimate length from depth spread + prior ----
        # At long range (>25m) depth spread becomes unreliable — fall back
        # entirely to the class prior to avoid blowup like id=28 at 36m.
        near_z = float(np.percentile(valid_depths, 10))
        far_z  = float(np.percentile(valid_depths, 90))
        depth_spread = max(far_z - near_z, 0.0)

        if z < 25.0:
            cos_ry = max(abs(math.cos(ry)), 0.15)
            estimated_l = depth_spread / cos_ry
            l = 0.40 * estimated_l + 0.60 * prior_l
        else:
            # Beyond 25m monocular depth spread is too noisy — use prior only
            l = prior_l

        l = np.clip(l, prior_l * 0.5, prior_l * 1.8)  # hard bounds either way

        # ---- 7. Compute 3D center (bottom-face center in camera coords) ----
        # Bottom-center pixel unprojected at z gives the ground contact point
        # of the visible face. Shift back by l/2 along heading direction.
        bx = (cx_px - cx) * z / fx     # 3D x at bottom-center
        by = (y2    - cy) * z / fy     # 3D y at bottom of box (ground level)

        # Shift center backward by half the length along the vehicle heading
        x3d = bx - (l / 2.0) * math.sin(ry)
        y3d = by                             # ground plane
        z3d = z  + (l / 2.0) * math.cos(ry)

        box = {'h': h, 'w': w, 'l': l, 'x': x3d, 'y': y3d, 'z': z3d, 'ry': ry}

        # ---- 8. Temporal smoothing ----
        box = self._smooth_box(track_id, box)
        return box

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def stabilize_depth(self, track_id, raw_z):
        state = self.object_states[track_id]
        hist = state['depth_history']
        if hist:
            median_z = float(np.median(hist))
            if abs(raw_z - median_z) > 6.0:
                raw_z = median_z   # reject outlier
        hist.append(raw_z)
        weights = np.linspace(0.5, 1.0, len(hist))
        return float(np.average(list(hist), weights=weights))

    def _estimate_yaw(self, track_id, cx_px, cy_px, bbox,
                      depth_map, xs, xe, ys, ye, fx, cx_intr, z):
        """
        Estimate rotation_y (yaw around camera Y axis, KITTI convention).

        Design principle: for a dashcam, most vehicles drive roughly parallel
        to the ego vehicle (ry ~ 0). The heuristic of using the ray angle
        from principal point was incorrectly treating lateral image position
        as heading, causing boxes to rotate away from the true orientation.

        Strategy:
          - Default strongly to ry=0 (parallel traffic assumption).
          - Override only when sustained lateral motion across multiple frames
            provides confident evidence of a non-zero heading.
          - Use the Kalman filter purely for smoothing confirmed measurements,
            not for extrapolating from noisy single-frame heuristics.
        """
        state = self.object_states[track_id]
        kf = state['yaw_kalman']
        state['position_history'].append((cx_px, cy_px))

        # Always advance the Kalman state first.
        kf.predict()

        # Motion-based yaw: requires at least 5 frames of history and
        # sustained lateral movement to override the parallel-traffic default.
        # Using 5 frames (vs 3 before) reduces noise from jittery detections.
        if len(state['position_history']) >= 5:
            positions = list(state['position_history'])

            # Measure net lateral (dx) and longitudinal (dy) pixel displacement
            # over the last 5 frames for a more stable direction estimate.
            dx = positions[-1][0] - positions[-5][0]
            dy = positions[-1][1] - positions[-5][1]
            magnitude = math.sqrt(dx**2 + dy**2)

            # Only trust motion when displacement is large enough to be
            # meaningful (>15px over 5 frames) and predominantly lateral
            # (|dx| > |dy|) — that signature indicates a genuine lane change
            # or turning manoeuvre rather than camera/detection jitter.
            if magnitude > 15.0 and abs(dx) > abs(dy) * 1.5:
                # Convert lateral pixel motion to a 3D heading angle.
                # dx in pixels / fx converts to approximate sin(ry),
                # clamped to [-0.5, 0.5] rad (~±29 deg max) to stay physical.
                raw_yaw = math.atan2(dx / fx, 1.0)
                raw_yaw = float(np.clip(raw_yaw, -0.5, 0.5))
                return kf.correct(raw_yaw)

        # Default: parallel traffic assumption — ry=0.
        # Feed 0 into the filter so it stays anchored rather than drifting.
        return kf.correct(0.0)

    def _smooth_box(self, track_id, box):
        state = self.object_states[track_id]
        vec = np.array([box['h'], box['w'], box['l'],
                        box['x'], box['y'], box['z'], box['ry']], dtype=np.float64)
        prev = state['box_ema']
        if prev is None:
            state['box_ema'] = vec
            return box
        smoothed = self.ema_alpha * vec + (1 - self.ema_alpha) * prev
        state['box_ema'] = smoothed
        keys = ['h', 'w', 'l', 'x', 'y', 'z', 'ry']
        return dict(zip(keys, smoothed.tolist()))

    # ------------------------------------------------------------------
    # 3D corners and projection
    # ------------------------------------------------------------------

    def box_to_corners_3d(self, box):
        """
        Convert KITTI box dict to 8 corners in camera coordinates.
        Corner order matches KITTI convention:
          0-3: bottom face (front-right, front-left, rear-left, rear-right)
          4-7: top face (same order)
        """
        h, w, l = box['h'], box['w'], box['l']
        x, y, z, ry = box['x'], box['y'], box['z'], box['ry']

        # Unit box corners centred at origin, bottom face at y=0
        corners = np.array([
            [ w/2, 0,    l/2],
            [-w/2, 0,    l/2],
            [-w/2, 0,   -l/2],
            [ w/2, 0,   -l/2],
            [ w/2, -h,   l/2],
            [-w/2, -h,   l/2],
            [-w/2, -h,  -l/2],
            [ w/2, -h,  -l/2],
        ], dtype=np.float64)

        # Rotate by rotation_y around Y axis
        cos_ry = math.cos(ry);  sin_ry = math.sin(ry)
        R = np.array([
            [ cos_ry, 0, sin_ry],
            [      0, 1,      0],
            [-sin_ry, 0, cos_ry],
        ])
        corners = (R @ corners.T).T

        # Translate to box center
        corners += np.array([x, y, z])
        return corners   # (8, 3)

    def project_3d_to_2d(self, points_3d):
        """Project (N,3) camera-space points to (N,2) image pixels."""
        pts = points_3d.copy()
        pts[:, 2] = np.maximum(pts[:, 2], 0.1)
        projected = self.K @ pts.T          # (3, N)
        projected /= projected[2:3, :]
        return projected[:2].T.astype(int)  # (N, 2)

    # ------------------------------------------------------------------
    # Drawing
    # ------------------------------------------------------------------

    def draw_3d_box_enhanced(self, frame, bbox, depth_map, class_id, track_id,
                              color=(0, 255, 0)):
        """
        Main entry point. Estimates a KITTI box and draws it on frame.
        Accepts depth_map (H,W float) instead of a single scalar depth.
        """
        box = self.estimate_box(bbox, depth_map, class_id, track_id)
        if box is None:
            x1, y1, x2, y2 = map(int, bbox)
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            print(f"[3DBox] estimate_box returned None for class={class_id} track={track_id}")
            return

        print(f"[3DBox] cls={class_id} id={track_id} "
              f"w={box['w']:.2f} h={box['h']:.2f} l={box['l']:.2f} "
              f"z={box['z']:.2f} ry={math.degrees(box['ry']):.1f}deg")

        corners_3d  = self.box_to_corners_3d(box)
        corners_2d  = self.project_3d_to_2d(corners_3d)
        print(f"[3DBox] corners_2d range x={corners_2d[:,0].min()}..{corners_2d[:,0].max()} "
              f"y={corners_2d[:,1].min()}..{corners_2d[:,1].max()}")
        self.object_states[track_id]['last_corners_2d'] = corners_2d

        self._draw_wireframe(frame, corners_2d, color, track_id)

        # Dimension label
        x1, y1, x2, y2 = map(int, bbox)
        label = (f"{box['w']:.1f}x{box['h']:.1f}x{box['l']:.1f}m "
                 f"@{box['z']:.1f}m ry={math.degrees(box['ry']):.0f}deg")
        cv2.putText(frame, label, (x1, y2 + 14),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.35, color, 1)

    def _draw_wireframe(self, frame, corners_2d, color, track_id):
        if len(corners_2d) < 8:
            return

        def safe_pt(pt):
            """Clamp and convert to plain Python int tuple for OpenCV."""
            return (int(np.clip(pt[0], -5000, 5000)),
                    int(np.clip(pt[1], -5000, 5000)))

        edges = [
            (0,1),(1,2),(2,3),(3,0),   # bottom face
            (4,5),(5,6),(6,7),(7,4),   # top face
            (0,4),(1,5),(2,6),(3,7),   # verticals
        ]
        # Shade front face first via blended overlay, then draw edges
        # directly on frame so they stay sharp (same as 2D boxes).
        overlay = frame.copy()
        front = np.array([safe_pt(corners_2d[i]) for i in [0, 1, 5, 4]], np.int32)
        cv2.fillPoly(overlay, [front.reshape(-1, 1, 2)], color)
        cv2.addWeighted(overlay, 0.20, frame, 0.80, 0, frame)

        # Draw edges directly — no blending, crisp lines
        for s, e in edges:
            cv2.line(frame, safe_pt(corners_2d[s]), safe_pt(corners_2d[e]), color, 2)

        for pt in corners_2d:
            cv2.circle(frame, safe_pt(pt), 3, color, -1)

    def get_last_projected_corners(self, track_id):
        return self.object_states[track_id].get('last_corners_2d', None)

    def cleanup_old_tracks(self, active_track_ids):
        inactive = set(self.object_states.keys()) - set(active_track_ids)
        for tid in inactive:
            del self.object_states[tid]

    # Box edge connectivity (KITTI 8-corner ordering)
    _BOX_EDGES = [
        (0,1),(1,2),(2,3),(3,0),   # bottom face
        (4,5),(5,6),(6,7),(7,4),   # top face
        (0,4),(1,5),(2,6),(3,7),   # verticals
    ]
    _CLASS_COLORS = {
        0: (255, 255,   0),   # person  — yellow
        2: (255,   0,   0),   # car     — red
        3: (255, 128,   0),   # motorbike — orange
        5: (128,   0, 255),   # bus     — purple
        7: (  0,   0, 255),   # truck   — blue
    }

    def get_boxes_for_ply(self, identities, categories):
        """
        Returns a list of (corners_8x3, color) for each tracked vehicle that has
        a smoothed 3D box estimate.  Corners are in PLY / Open3D convention:
        (x_right, y_up, z_forward)  —  same as TexturedPointCloudExporter uses.
        """
        boxes = []
        keys = ['h', 'w', 'l', 'x', 'y', 'z', 'ry']
        for track_id, cat in zip(identities, categories):
            state = self.object_states.get(int(track_id))
            if state is None or state['box_ema'] is None:
                continue
            box = dict(zip(keys, state['box_ema'].tolist()))
            corners = self.box_to_corners_3d(box)   # camera space: y=down
            corners[:, 1] *= -1                      # flip to y=up for PLY
            color = self._CLASS_COLORS.get(int(cat), (200, 200, 200))
            boxes.append((corners, color))
        return boxes

class AlertManager:
    def __init__(self, audio_enabled=False, log_to_file=True, cooldown=2.0):
        self.audio_enabled = audio_enabled
        self.log_to_file = log_to_file
        self.cooldown = cooldown
        self.last_alert_time = {}
        self.alert_events = []   # NEW: store alert timestamps and types
        self.log_path = Path("alerts_log.csv")

        if log_to_file and not self.log_path.exists():
            with open(self.log_path, 'w', newline='') as f:
                csv.writer(f).writerow(["timestamp", "type", "object_id", "message"])

    def _can_trigger(self, alert_type):
        now = time.time()
        if alert_type not in self.last_alert_time or now - self.last_alert_time[alert_type] > self.cooldown:
            self.last_alert_time[alert_type] = now
            return True
        return False

    def trigger(self, alert_type, message, object_id=None, frame_time=None):
        if not self._can_trigger(alert_type):
            return

        current_time = time.time()
        print(f"[⚠️ ALERT] {alert_type.upper()}: {message}")

        # Log to CSV if enabled
        if self.log_to_file:
            with open(self.log_path, 'a', newline='') as f:
                csv.writer(f).writerow([
                    time.strftime("%Y-%m-%d %H:%M:%S"),
                    alert_type, object_id, message
                ])

        # NEW: record alert time for audio embedding
        # frame_time is the timestamp (in seconds) of the current frame in the video
        if frame_time is not None:
            self.alert_events.append((frame_time, alert_type))

class RobustLaneDetector:
    """
    Robust Lane Departure Warning and Lane Change Detection System
    """
    def __init__(self, alert_manager=None, log_file="lane_behavior_log.csv"):
        self.alert_manager = alert_manager
        
        # Detection parameters
        self.departure_threshold = 0.20  # 20% deviation = departure warning
        self.lane_change_threshold = 0.35  # 35% lateral movement = lane change
        
        # Timing parameters
        self.lane_change_duration = 1.5  # seconds to confirm lane change
        self.departure_cooldown = 3.0  # seconds between departure alerts
        self.lane_change_cooldown = 5.0  # seconds between lane change alerts
        
        # History buffers
        self.lateral_position_history = deque(maxlen=30)  # ~1 second at 30fps
        self.lane_width_history = deque(maxlen=10)
        self.velocity_history = deque(maxlen=15)
        self.left_lane_history = deque(maxlen=8)   # temporal smoothing for raw lane positions
        self.right_lane_history = deque(maxlen=8)
        
        # State tracking
        self.current_state = "centered"  # "centered", "departing_left", "departing_right", "changing_left", "changing_right"
        self.state_start_time = time.time()
        self.last_departure_alert = 0
        self.last_lane_change_alert = 0
        
        # Calibration
        self.frame_width = None
        self.lane_center_baseline = None
        # Camera principal point (cx): "straight ahead" column in the image.
        # Defaults to frame_width/2; overridden in the run loop from intrinsics.
        self.camera_cx = None
        self.ego_lane_bounds = None

        # Stale-bounds persistence: hold last good detection for up to N frames
        # so a truck occlusion doesn't wipe out the ego lane window.
        self.MAX_STALE_FRAMES = 15
        self._last_good_bounds = None
        self._stale_frames = 0
        
        # CSV Logging
        self.log_file = log_file
        self.frame_count = 0
        self._initialize_csv()
        
    def _initialize_csv(self):
        """Initialize CSV file with headers"""
        import csv
        from pathlib import Path
        
        # Create file if it doesn't exist
        if not Path(self.log_file).exists():
            with open(self.log_file, 'w', newline='') as f:
                writer = csv.writer(f)
                writer.writerow([
                    "frame_id",
                    "timestamp",
                    "state",
                    "lateral_position",
                    "lateral_velocity",
                    "lane_center_px",
                    "lane_width_px",
                    "left_lane_px",
                    "right_lane_px",
                    "state_duration_sec",
                    "alert_triggered",
                    "alert_message"
                ])
            print(f"✅ Created lane behavior log: {self.log_file}")
    
    def _log_to_csv(self, frame_id, state, lateral_pos, lateral_vel, 
                    lane_center, lane_width, left_lane, right_lane, 
                    alert_triggered=False, alert_message=""):
        """Log current frame data to CSV"""
        import csv
        import time
        
        current_time = time.time()
        state_duration = current_time - self.state_start_time
        
        with open(self.log_file, 'a', newline='') as f:
            writer = csv.writer(f)
            writer.writerow([
                frame_id,
                time.strftime("%Y-%m-%d %H:%M:%S"),
                state,
                f"{lateral_pos:.4f}",
                f"{lateral_vel:.4f}",
                lane_center if lane_center else "N/A",
                lane_width if lane_width else "N/A",
                left_lane if left_lane else "N/A",
                right_lane if right_lane else "N/A",
                f"{state_duration:.2f}",
                alert_triggered,
                alert_message
            ])
    
    def _use_stale_or_clear(self):
        """On detection failure: hold last good bounds for MAX_STALE_FRAMES frames."""
        self._stale_frames += 1
        if self._stale_frames <= self.MAX_STALE_FRAMES and self._last_good_bounds is not None:
            l, r = self._last_good_bounds
            self.ego_lane_bounds = self._last_good_bounds
            self.left_lane_px    = l
            self.right_lane_px   = r
            self.lane_width_px   = r - l
            print(f"[Lane Detector] Stale bounds ({l},{r}) frame {self._stale_frames}/{self.MAX_STALE_FRAMES}")
        else:
            self.left_lane_px = self.right_lane_px = self.ego_lane_bounds = self.lane_width_px = None

    def detect_lanes(self, lane_mask):
        """
        Lane detection using column-sum histogram as primary method.
        Collapses the 2D mask to a 1D signal per column, making it robust
        to fragmented/noisy lane markings and YOLOP mask irregularities.
        Returns: left_lane, right_lane, lane_center, lane_width
        """
        h, w = lane_mask.shape[:2]
        # Always set frame_width unconditionally so calculate_lateral_position
        # never sees None, even if early frames have sparse lane pixels
        self.frame_width = w

        # --- Normalise to clean binary mask ---
        if lane_mask.ndim == 3:
            gray = cv2.cvtColor(lane_mask, cv2.COLOR_BGR2GRAY)
        else:
            gray = lane_mask.copy()

        if gray.max() <= 1:
            binary = (gray * 255).astype(np.uint8)
        else:
            binary = gray.copy()

        _, binary = cv2.threshold(binary, 127, 255, cv2.THRESH_BINARY)

        lane_pixel_count = np.sum(binary > 0)
        print(f"[Lane Detector] shape={binary.shape} non-zero={lane_pixel_count}")

        if lane_pixel_count < 50:
            print("[Lane Detector] Insufficient lane pixels")
            self._use_stale_or_clear()
            return None, None, None, None

        # --- ROI: rows 30-80% of frame height ---
        # This band captures where YOLOP lane detections are strongest.
        # The very bottom converges too tightly; the top is noisy and far.
        roi_start = int(h * 0.30)
        roi_end   = int(h * 0.80)
        roi = binary[roi_start:roi_end, :]

        roi_pixels = np.sum(roi > 0)
        print(f"[Lane Detector] ROI pixels={roi_pixels}")

        if roi_pixels < 30:
            print("[Lane Detector] Insufficient pixels in ROI")
            self._use_stale_or_clear()
            return None, None, None, None

        vehicle_center = w // 2

        # --- Column-sum histogram ---
        # Sum non-zero pixels per column across the ROI.
        # Result: 1D array of length w where peaks mark lane line positions.
        col_sums = np.sum(roi > 0, axis=0).astype(np.float32)

        # 5-column moving average: merges adjacent lane pixels without
        # flattening the peak into a wide plateau like a larger kernel would.
        smooth_kernel = 5
        col_sums_smooth = np.convolve(col_sums, np.ones(smooth_kernel) / smooth_kernel, mode='same')

        # Split at vehicle center and search each half independently
        left_half  = col_sums_smooth[:vehicle_center]
        right_half = col_sums_smooth[vehicle_center:]

        left_lane  = None
        right_lane = None

        # Take the centroid of all columns above 50% of the strongest peak.
        # More robust than picking the outermost candidate from a plateau
        # caused by dilation spreading the lane signal across many columns.
        if left_half.max() > 5:
            threshold = left_half.max() * 0.5
            candidates = np.where(left_half > threshold)[0]
            left_lane = int(np.mean(candidates))
            print(f"[Lane Detector] Histogram left lane x={left_lane}")

        if right_half.max() > 5:
            threshold = right_half.max() * 0.5
            candidates = np.where(right_half > threshold)[0]
            right_lane = int(vehicle_center + np.mean(candidates))
            print(f"[Lane Detector] Histogram right lane x={right_lane}")

        # --- Jump filter: reject detections that teleport vs. recent history ---
        # A truck cutting in will push the histogram peak inward by >50px in
        # a single frame.  Reject that side's reading; it falls through to the
        # one-sided inference path which uses history width instead.
        MAX_JUMP_PX = 50
        if left_lane is not None and len(self.left_lane_history) >= 3:
            if abs(left_lane - np.mean(self.left_lane_history)) > MAX_JUMP_PX:
                print(f"[Lane Detector] Left jumped {abs(left_lane - np.mean(self.left_lane_history)):.0f}px, rejecting")
                left_lane = None
        if right_lane is not None and len(self.right_lane_history) >= 3:
            if abs(right_lane - np.mean(self.right_lane_history)) > MAX_JUMP_PX:
                print(f"[Lane Detector] Right jumped {abs(right_lane - np.mean(self.right_lane_history)):.0f}px, rejecting")
                right_lane = None

        # --- Temporal smoothing on raw positions ---
        # Accumulate detections into short history buffers and use the mean.
        # This absorbs frame-to-frame jitter without introducing the lag
        # that a pure EMA on position would cause.
        if left_lane is not None:
            self.left_lane_history.append(left_lane)
        if right_lane is not None:
            self.right_lane_history.append(right_lane)

        # Only use smoothed value if we have at least 2 samples
        if len(self.left_lane_history) >= 2:
            left_lane = int(np.mean(self.left_lane_history))
        if len(self.right_lane_history) >= 2:
            right_lane = int(np.mean(self.right_lane_history))

        # --- Derive lane center and width ---
        if left_lane is not None and right_lane is not None:
            lane_center = (left_lane + right_lane) // 2
            lane_width  = right_lane - left_lane

            # Width sanity check against running history
            if len(self.lane_width_history) > 0:
                avg_width = np.mean(self.lane_width_history)
                if lane_width > avg_width * 1.5:
                    # Likely jumped to outer lane markings — correct using history
                    print(f"[Lane Detector] ⚠️ Width jump {lane_width} vs avg {avg_width:.0f}, correcting")
                    lane_width = int(avg_width)
                    # Anchor to whichever side is closer to center
                    if abs(left_lane - vehicle_center) < abs(right_lane - vehicle_center):
                        right_lane = left_lane + lane_width
                    else:
                        left_lane = right_lane - lane_width
                    lane_center = (left_lane + right_lane) // 2

            print(f"[Lane Detector] Both lanes: left={left_lane} right={right_lane} "
                  f"center={lane_center} width={lane_width}")

        elif left_lane is not None:
            # Only left marking visible — estimate right from lane width history
            estimated_width = int(np.mean(self.lane_width_history)) if self.lane_width_history else 350
            right_lane  = left_lane + estimated_width
            lane_center = left_lane + estimated_width // 2
            lane_width  = estimated_width
            print(f"[Lane Detector] Left only: x={left_lane}, estimated center={lane_center}")

        elif right_lane is not None:
            # Only right marking visible
            estimated_width = int(np.mean(self.lane_width_history)) if self.lane_width_history else 350
            left_lane   = right_lane - estimated_width
            lane_center = right_lane - estimated_width // 2
            lane_width  = estimated_width
            print(f"[Lane Detector] Right only: x={right_lane}, estimated center={lane_center}")

        else:
            print("[Lane Detector] No lanes detected")
            self._use_stale_or_clear()
            return None, None, None, None

        # --- Final width bounds check ---
        # Hard absolute bounds: 10%–80% of frame width.
        # 10% floor accommodates narrow apparent widths near the vanishing point.
        min_width = int(w * 0.10)
        max_width = int(w * 0.80)

        # Soft history-relative floor: if we have prior measurements, also accept
        # anything that is at least 60% of the running average (handles perspective
        # convergence gracefully without drifting to implausibly small values).
        if len(self.lane_width_history) >= 3:
            history_floor = int(np.mean(self.lane_width_history) * 0.60)
            min_width = min(min_width, history_floor)

        if not (min_width <= lane_width <= max_width):
            print(f"[Lane Detector] Invalid width {lane_width}px "
                  f"(allowed {min_width}–{max_width}px), holding stale bounds")
            self._use_stale_or_clear()
            return None, None, None, None

        # Store for external consumers (collision detection etc.)
        self.left_lane_px    = left_lane
        self.right_lane_px   = right_lane
        self.ego_lane_bounds = (left_lane, right_lane)
        self.lane_width_px   = lane_width
        self._last_good_bounds = (left_lane, right_lane)
        self._stale_frames   = 0

        print(f"[Lane Detector] ✅ Bounds=({left_lane}, {right_lane}) width={lane_width}px")
        return left_lane, right_lane, lane_center, lane_width

    def get_lane_bounds(self):
        """
        ✅ NEW: Public method to get current lane bounds
        
        Returns:
            tuple: (left_lane_px, right_lane_px) or None if no lanes detected
        """
        return self.ego_lane_bounds
    
    def get_lane_info(self):
        """
        ✅ NEW: Get comprehensive lane information
        
        Returns:
            dict: {
                'left_px': int or None,
                'right_px': int or None,
                'center_px': int or None,
                'width_px': int or None,
                'bounds': tuple or None
            }
        """
        if self.ego_lane_bounds:
            return {
                'left_px': self.left_lane_px,
                'right_px': self.right_lane_px,
                'center_px': (self.left_lane_px + self.right_lane_px) // 2 if self.left_lane_px and self.right_lane_px else None,
                'width_px': self.lane_width_px,
                'bounds': self.ego_lane_bounds
            }
        else:
            return {
                'left_px': None,
                'right_px': None,
                'center_px': None,
                'width_px': None,
                'bounds': None
            }
    
    def calculate_lateral_position(self, lane_center, lane_width):
        """
        Calculate normalized lateral position (-1.0 to 1.0).
        0.0 = perfectly centered in lane, ±1.0 = at the lane edge.

        Normalizes against lane_width/2 (not frame_width/2) so the scale
        is physically meaningful regardless of how much of the frame the
        lane occupies.
        """
        if lane_center is None or lane_width is None or lane_width == 0 or self.frame_width is None:
            return 0.0

        # Use camera principal point (cx) as the ego forward-axis column.
        # frame_width//2 is wrong when cx ≠ frame_center (common with dashcams).
        vehicle_center = self.camera_cx if self.camera_cx is not None else self.frame_width // 2
        deviation = (vehicle_center - lane_center) / (lane_width / 2)
        return np.clip(deviation, -1.0, 1.0)
    
    def calculate_lateral_velocity(self):
        """
        Calculate rate of lateral movement (normalized units/frame)
        Uses linear regression for more stable velocity estimation
        """
        if len(self.lateral_position_history) < 3:
            return 0.0
        
        # Use last 10 frames for velocity calculation (or all available if less)
        window_size = min(10, len(self.lateral_position_history))
        recent = list(self.lateral_position_history)[-window_size:]
        
        # Simple velocity: change over time
        velocity = (recent[-1] - recent[0]) / len(recent)
        
        # Apply exponential moving average for smoothing
        if len(self.velocity_history) > 0:
            prev_velocity = self.velocity_history[-1]
            smoothed_velocity = 0.3 * velocity + 0.7 * prev_velocity
        else:
            smoothed_velocity = velocity
        
        return smoothed_velocity
    
    def classify_behavior(self, lateral_pos, lateral_velocity):
        """
        Classify driving behavior based on position and velocity
        """
        current_time = time.time()

        # While lane bounds are stale (occluded or detection failure), the
        # lateral position is unreliable — hold the current state to prevent
        # spurious departure/lane-change alerts.
        if self._stale_frames > 0:
            return self.current_state

        # Absolute values for easier logic
        abs_pos = abs(lateral_pos)
        abs_vel = abs(lateral_velocity)
        
        print(f"[Classifier] Pos: {lateral_pos:+.3f}, Vel: {lateral_velocity:+.4f}, "
              f"State: {self.current_state}")
        
        # Check for lane departure (unintentional drift)
        # Both zones require active drift toward the boundary (velocity check).
        # A vehicle parked at the edge with near-zero velocity is NOT departing.
        NEAR_EDGE_THRESHOLD = 0.65
        DRIFT_VELOCITY_MIN  = 0.003  # normalized units/frame (~0.4 px/frame)
        if abs_pos >= NEAR_EDGE_THRESHOLD:
            if lateral_pos > 0 and lateral_velocity > DRIFT_VELOCITY_MIN:
                return "departing_right"
            elif lateral_pos < 0 and lateral_velocity < -DRIFT_VELOCITY_MIN:
                return "departing_left"
        elif abs_pos > self.departure_threshold:
            if lateral_pos > 0 and lateral_velocity > DRIFT_VELOCITY_MIN:
                return "departing_right"
            elif lateral_pos < 0 and lateral_velocity < -DRIFT_VELOCITY_MIN:
                return "departing_left"
        
        # Check for lane change (intentional movement)
        if abs_vel > 0.020:  # Reduced from 0.03 for earlier detection
            # Check if movement is sustained
            if len(self.velocity_history) >= 5:
                recent_velocities = list(self.velocity_history)[-5:]
                
                # Count how many recent velocities have the same sign
                positive_count = sum(1 for v in recent_velocities if v > 0.010)
                negative_count = sum(1 for v in recent_velocities if v < -0.010)
                
                # Sustained movement in one direction = lane change
                if positive_count >= 3:  # 3 out of 5 frames moving right
                    return "changing_right"
                elif negative_count >= 3:  # 3 out of 5 frames moving left
                    return "changing_left"
        
        # Return to center or normal driving
        if abs_pos < 0.12 and abs_vel < 0.015:
            return "centered"

        # Exit departure state when no longer actively drifting toward the edge.
        # Without this, the state latches at departing_* even after drift stops.
        if self.current_state in ('departing_left', 'departing_right'):
            still_drifting = (
                (lateral_pos > 0 and lateral_velocity > DRIFT_VELOCITY_MIN) or
                (lateral_pos < 0 and lateral_velocity < -DRIFT_VELOCITY_MIN)
            )
            if not still_drifting:
                return "centered"

        # Maintain current state if no clear transition
        return self.current_state
    
    def update_state(self, new_state):
        """
        Update state and trigger alerts based on state transitions
        """
        current_time = time.time()
        alert_triggered = False
        alert_message = ""
        
        # State changed
        if new_state != self.current_state:
            state_duration = current_time - self.state_start_time
            
            # Lane change completed
            if self.current_state.startswith("changing") and new_state == "centered":
                if state_duration > self.lane_change_duration:
                    direction = "left" if "left" in self.current_state else "right"
                    if current_time - self.last_lane_change_alert > self.lane_change_cooldown:
                        alert_message = f"Lane change {direction} completed"
                        self._trigger_alert("lane_change", alert_message)
                        self.last_lane_change_alert = current_time
                        alert_triggered = True
            
            # Departure detected
            elif new_state.startswith("departing"):
                direction = "left" if "left" in new_state else "right"
                if current_time - self.last_departure_alert > self.departure_cooldown:
                    alert_message = f"⚠️ Lane departure warning: drifting {direction}!"
                    self._trigger_alert("lane_departure", alert_message)
                    self.last_departure_alert = current_time
                    alert_triggered = True
            
            # Update state
            self.current_state = new_state
            self.state_start_time = current_time
        
        return alert_triggered, alert_message
    
    def analyze(self, lane_mask, frame, frame_time=None, frame_id=None, vehicle_boxes=None):
        """
        Main analysis function - call this every frame
        Returns: lateral_position, is_departing, current_state
        """
        self.frame_count += 1
        if frame_id is None:
            frame_id = self.frame_count

        # Mask vehicle bounding boxes out of the lane mask before detection.
        # Truck/car body pixels create false histogram peaks that shift the
        # detected lane bounds inward, causing spurious departure alerts.
        if vehicle_boxes is not None and len(vehicle_boxes) > 0:
            lane_mask = lane_mask.copy()
            for box in vehicle_boxes:
                x1, y1, x2, y2 = map(int, box)
                lane_mask[max(0, y1):y2, max(0, x1):x2] = 0

        # Detect lanes
        left_lane, right_lane, lane_center, lane_width = self.detect_lanes(lane_mask)

        if lane_center is None:
            # Graceful degradation: if detect_lanes rejected this frame (e.g. width
            # out of bounds) but we have a recent accepted result, reuse it so that
            # downstream collision detection and LDW keep working.
            if self.ego_lane_bounds is not None:
                left_lane, right_lane = self.ego_lane_bounds
                lane_center = (left_lane + right_lane) // 2
                lane_width  = self.lane_width_px
                print(f"[Lane Detector] Using stale bounds: ({left_lane}, {right_lane})")
            else:
                # No lanes detected and no history — genuine no-lane situation
                if self.current_state != "no_lanes":
                    self._trigger_alert("lane_departure", "⚠️ No lane markings detected!")
                    self.current_state = "no_lanes"

                self._log_to_csv(
                    frame_id, "no_lanes", 0.0, 0.0,
                    None, None, None, None,
                    alert_triggered=True,
                    alert_message="No lane markings detected"
                )

                return 0.0, True, "no_lanes"
        
        # Calculate lateral position
        lateral_pos = self.calculate_lateral_position(lane_center, lane_width)
        self.lateral_position_history.append(lateral_pos)
        
        # Calculate lateral velocity AFTER adding position
        lateral_velocity = self.calculate_lateral_velocity()
        self.velocity_history.append(lateral_velocity)
        
        # Store lane width for stability
        if lane_width:
            self.lane_width_history.append(lane_width)
        
        # Debug output
        print(f"[Analyze] Frame data - Pos: {lateral_pos:+.3f}, Vel: {lateral_velocity:+.4f}, "
              f"History size: {len(self.lateral_position_history)}")
        
        # Classify behavior
        new_state = self.classify_behavior(lateral_pos, lateral_velocity)
        alert_triggered, alert_message = self.update_state(new_state)
        
        # Log to CSV
        self._log_to_csv(
            frame_id, self.current_state, lateral_pos, lateral_velocity,
            lane_center, lane_width, left_lane, right_lane,
            alert_triggered, alert_message
        )
        
        # Visualization — only if a frame was provided
        if frame is not None:
            self.visualize(frame, left_lane, right_lane, lateral_pos, lateral_velocity)
        
        is_departing = self.current_state.startswith("departing") or self.current_state == "no_lanes"
        
        return lateral_pos, is_departing, self.current_state
    
    def visualize(self, frame, left_lane, right_lane, lateral_pos, lateral_velocity):
        """
        Draw visualization overlay on frame
        """
        h, w = frame.shape[:2]
        # Draw vehicle center line at frame center — consistent with the car-following
        # distance line which also originates from w//2.  The lateral-position
        # calculation uses camera cx (≈315 px) which differs by ~37 px; the
        # position bar in the panel already shows the correct numeric deviation.
        vehicle_center = w // 2

        cv2.line(frame, (vehicle_center, h - 100), (vehicle_center, h - 20), (255, 255, 255), 2)
        
        # Draw detected lanes with confidence indicator
        if left_lane:
            cv2.line(frame, (left_lane, h - 100), (left_lane, h - 20), (0, 255, 0), 2)
            cv2.putText(frame, "L", (left_lane - 10, h - 105), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
        if right_lane:
            cv2.line(frame, (right_lane, h - 100), (right_lane, h - 20), (0, 255, 0), 2)
            cv2.putText(frame, "R", (right_lane + 5, h - 105), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
        
        # Draw lane width indicator
        if left_lane and right_lane:
            mid_y = h - 60
            cv2.line(frame, (left_lane, mid_y), (right_lane, mid_y), (100, 255, 100), 1)
            lane_width_px = right_lane - left_lane
            lane_width_text = f"{lane_width_px}px"
            text_x = (left_lane + right_lane) // 2 - 20
            cv2.putText(frame, lane_width_text, (text_x, mid_y - 5),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
        
        # Status color based on state
        if self.current_state == "centered":
            color = (0, 255, 0)  # Green
            status_text = "✓ Centered"
        elif self.current_state.startswith("changing"):
            color = (255, 165, 0)  # Orange
            direction = "Left" if "left" in self.current_state else "Right"
            status_text = f"→ Lane Change {direction}"
        elif self.current_state.startswith("departing"):
            color = (0, 0, 255)  # Red
            direction = "Left" if "left" in self.current_state else "Right"
            status_text = f"⚠ Departing {direction}"
        else:
            color = (0, 0, 255)
            status_text = "⚠ No Lanes"
        
        # Draw info panel - BOTTOM RIGHT
        panel_width = 280
        panel_height = 150  # Increased for additional info
        panel_x = w - panel_width - 10  # Right side with margin
        panel_y = h - panel_height - 10  # Bottom with margin
        
        # Semi-transparent background
        overlay = frame.copy()
        cv2.rectangle(overlay, (panel_x, panel_y), (panel_x + panel_width, panel_y + panel_height), (0, 0, 0), -1)
        cv2.addWeighted(overlay, 0.6, frame, 0.4, 0, frame)
        
        # Border with status color
        cv2.rectangle(frame, (panel_x, panel_y), (panel_x + panel_width, panel_y + panel_height), color, 2)
        
        # Text info
        cv2.putText(frame, status_text, (panel_x + 10, panel_y + 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
        cv2.putText(frame, f"Position: {lateral_pos:+.3f}", (panel_x + 10, panel_y + 50),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        
        # Color-code velocity based on magnitude
        vel_color = (255, 255, 255)  # White default
        if abs(lateral_velocity) > 0.020:
            vel_color = (0, 255, 255)  # Yellow for movement
        if abs(lateral_velocity) > 0.040:
            vel_color = (0, 165, 255)  # Orange for fast movement
        
        cv2.putText(frame, f"Velocity: {lateral_velocity:+.4f}", (panel_x + 10, panel_y + 75),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, vel_color, 1)
        
        # Lane width history indicator
        if len(self.lane_width_history) > 0:
            avg_width = int(np.mean(self.lane_width_history))
            cv2.putText(frame, f"Lane width: {avg_width}px", (panel_x + 10, panel_y + 95),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.4, (200, 200, 200), 1)
        
        # Velocity trend mini-graph
        if len(self.velocity_history) > 1:
            graph_x = panel_x + 180
            graph_y = panel_y + 95
            graph_w = 85
            graph_h = 15
            
            # Background
            cv2.rectangle(frame, (graph_x, graph_y - graph_h), 
                         (graph_x + graph_w, graph_y), (30, 30, 30), -1)
            
            # Zero line
            zero_y = graph_y - graph_h // 2
            cv2.line(frame, (graph_x, zero_y), (graph_x + graph_w, zero_y), 
                    (100, 100, 100), 1)
            
            # Plot velocity history
            velocities = list(self.velocity_history)[-15:]  # Last 15 frames
            if len(velocities) > 1:
                max_vel = max(0.05, max(abs(v) for v in velocities))
                for i in range(1, len(velocities)):
                    x1 = graph_x + int((i - 1) * graph_w / len(velocities))
                    x2 = graph_x + int(i * graph_w / len(velocities))
                    y1 = int(zero_y - (velocities[i-1] / max_vel) * (graph_h // 2))
                    y2 = int(zero_y - (velocities[i] / max_vel) * (graph_h // 2))
                    
                    # Color based on direction
                    line_color = (0, 255, 255) if velocities[i] > 0 else (255, 100, 100)
                    cv2.line(frame, (x1, y1), (x2, y2), line_color, 1)
        
        # Draw lateral position bar
        bar_x = panel_x + 10
        bar_y = panel_y + 115
        bar_width = 260
        bar_height = 15
        
        # Background
        cv2.rectangle(frame, (bar_x, bar_y), (bar_x + bar_width, bar_y + bar_height), (50, 50, 50), -1)
        
        # Center marker
        center_x = bar_x + bar_width // 2
        cv2.line(frame, (center_x, bar_y), (center_x, bar_y + bar_height), (255, 255, 255), 1)
        
        # Position indicator
        pos_x = int(bar_x + bar_width // 2 + (lateral_pos * bar_width // 2))
        pos_x = np.clip(pos_x, bar_x, bar_x + bar_width)
        cv2.circle(frame, (pos_x, bar_y + bar_height // 2), 6, color, -1)
        cv2.circle(frame, (pos_x, bar_y + bar_height // 2), 6, (255, 255, 255), 1)
    
    def _trigger_alert(self, alert_type, message, frame_time=None):
        """
        Trigger alert through alert manager
        """
        if self.alert_manager:
            self.alert_manager.trigger(alert_type, message, frame_time=frame_time)
        else:
            print(f"[{alert_type.upper()}] {message}")

import os  # ✅ Add this import

class EgoSpeedEstimator:
    """
    Estimate ego vehicle speed using optical flow and depth information
    
    Methods:
    1. Optical flow of road surface
    2. Stationary object depth change
    3. Lane marking movement
    """
    
    def __init__(self, camera_height=1.2, K=None, debug_mode=False):
        """
        Args:
            camera_height: Camera height above ground in meters (typical: 1.0-1.5m)
            K: Camera intrinsics matrix (3x3)
            debug_mode: If True, save debug visualizations
        """
        self.camera_height = camera_height
        self.K = K
        self.debug_mode = debug_mode
        
        # Optical flow parameters
        self.prev_gray = None
        self.flow_roi = None  # Region of interest for flow calculation
        
        # Speed history for smoothing
        self.speed_history = deque(maxlen=15)
        
        # Feature tracking for stationary objects
        self.prev_features = None
        self.prev_depth_map = None
        
        # Calibration
        self.pixels_per_meter = None  # Will be calibrated automatically
        self.is_calibrated = False
        self.depth_scale_factor = 1.5  # ✅ Adjustable calibration factor
        
        # Debug
        self.frame_count = 0
        
    def estimate_speed(self, frame, depth_map, drivable_mask=None, fps=30):
        """
        Main speed estimation function combining multiple methods
        
        Args:
            frame: Current video frame (BGR)
            depth_map: Depth estimation map (meters)
            drivable_mask: Optional drivable area segmentation
            fps: Video frame rate
            
        Returns:
            speed_kmh: Estimated speed in km/h
        """
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    
        # Check if vehicle is moving
        if not self._is_vehicle_moving(gray):
            print("[Ego Speed] Vehicle appears stationary")
            self.speed_history.append(0.0)
            return 0.0

        print(f"[INPUT DIAG] Frame: {frame.shape}, Depth: {depth_map.shape}")
        print(f"[INPUT DIAG] Depth range: {depth_map.min():.1f}-{depth_map.max():.1f}m")
        print(f"[INPUT DIAG] Depth mean: {depth_map.mean():.1f}m, std: {depth_map.std():.1f}")
        
        if drivable_mask is not None:
            road_pixels = np.sum(drivable_mask > 0)
            total_pixels = drivable_mask.size
            print(f"[INPUT DIAG] Drivable area: {road_pixels}/{total_pixels} pixels ({100*road_pixels/total_pixels:.1f}%)")
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        h, w = frame.shape[:2]
        
        # ✅ FIX: Clean depth map - remove negative/invalid values
        depth_map = np.clip(depth_map, 0.1, 100.0)  # Clamp to valid range
        
        # Initialize on first frame
        if self.prev_gray is None:
            self.prev_gray = gray.copy()
            self.prev_depth_map = depth_map.copy()
            print("[Ego Speed] Initialized - waiting for next frame")
            return 0.0
        
        # Method 1: Optical flow of road surface (most reliable)
        speed_flow = self._estimate_from_optical_flow(gray, depth_map, drivable_mask, fps)
        print(f"[DEBUG] Optical flow speed: {speed_flow}")
        
        # Method 2: Stationary object depth change
        speed_depth = self._estimate_from_depth_change(depth_map, fps)
        print(f"[DEBUG] Depth change speed: {speed_depth}")
        
        # Method 3: Lane marking movement (if available)
        speed_lanes = None
        if drivable_mask is not None:
            speed_lanes = self._estimate_from_lane_flow(gray, drivable_mask, fps)
        print(f"[DEBUG] Lane flow speed: {speed_lanes}")
        
        # Step 1: Convert to string with safe check
        speed_flow_str = f"{speed_flow:.1f}" if speed_flow is not None else "N/A"
        speed_depth_str = f"{speed_depth:.1f}" if speed_depth is not None else "N/A"
        speed_lanes_str = f"{speed_lanes:.1f}" if speed_lanes is not None else "N/A"

        # Step 2: Use the strings (not the raw values)
        print(f"[Ego Speed] Raw estimates - Flow: {speed_flow_str}, "
            f"Depth: {speed_depth_str}, "
            f"Lanes: {speed_lanes_str}")
        
        # Combine estimates with weighted average
        speeds = []
        weights = []
        
        if speed_flow is not None and 0 < speed_flow < 150:
            speeds.append(speed_flow)
            weights.append(0.5)  # Highest weight for optical flow
        
        if speed_depth is not None and 0 < speed_depth < 150:
            speeds.append(speed_depth)
            weights.append(0.3)
        
        if speed_lanes is not None and 0 < speed_lanes < 150:
            speeds.append(speed_lanes)
            weights.append(0.2)
        
        if not speeds:
            # No valid estimates this frame
            if len(self.speed_history) > 3:
                # Use recent history
                smoothed = np.median(list(self.speed_history)[-5:])
                print(f"[Ego Speed] No new estimates, using history: {smoothed:.1f} km/h")
                return smoothed
            print("[Ego Speed] No valid estimates yet")
            return 0.0
        
        # Weighted average
        estimated_speed = np.average(speeds, weights=weights[:len(speeds)])
        
        # Smooth with history
        self.speed_history.append(estimated_speed)
        
        if len(self.speed_history) >= 3:
            smoothed_speed = np.median(list(self.speed_history))
        else:
            smoothed_speed = estimated_speed
        
        print(f"[Ego Speed] Final estimate: {smoothed_speed:.1f} km/h (from {len(speeds)} methods)")
        
        # CRITICAL: Update previous frame data for next iteration
        self.prev_gray = gray.copy()
        self.prev_depth_map = depth_map.copy()
        self.frame_count += 1

        # If all methods fail, provide a fallback based on simple heuristics
        if not speeds:
            print("[SPEED ESTIMATION] All methods failed, using fallback")
            
            # Simple fallback: estimate based on typical urban driving
            # You can make this smarter based on your specific use case
            fallback_speed = 20.0  # km/h - typical urban speed
            
            # Optional: Use frame differencing as last resort
            if self.prev_gray is not None:
                current_gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                diff = cv2.absdiff(current_gray, self.prev_gray)
                motion = np.mean(diff)
                print(f"[FALLBACK] Frame difference: {motion:.1f}")
                
                # Very crude motion-to-speed mapping (calibrate this)
                if motion > 10:
                    fallback_speed = 30.0
                elif motion > 5:
                    fallback_speed = 20.0
                else:
                    fallback_speed = 10.0
            
            print(f"[FALLBACK] Using estimated speed: {fallback_speed} km/h")
            speeds = [fallback_speed]
            weights = [1.0]
        
        return smoothed_speed
    
    def _estimate_from_optical_flow(self, gray, depth_map, drivable_mask, fps):
        """
        Estimate speed from optical flow of road surface
        """
        if self.prev_gray is None:
            return None
        
        h, w = gray.shape
        
        # Define ROI: bottom 40% of image (road surface near vehicle)
        roi_top = int(h * 0.6)
        roi_bottom = h
        roi_height = roi_bottom - roi_top
        
        if roi_height < 20:
            return None
        
        # Extract ROI from current and previous frames
        prev_roi = self.prev_gray[roi_top:roi_bottom, :]
        curr_roi = gray[roi_top:roi_bottom, :]
        
        # Apply drivable mask if available to focus on road
        if drivable_mask is not None:
            mask_roi = drivable_mask[roi_top:roi_bottom, :]
            # Ensure binary mask
            if mask_roi.max() > 1:
                mask_roi = (mask_roi > 128).astype(np.uint8) * 255
        else:
            mask_roi = np.ones((roi_height, w), dtype=np.uint8) * 255
        
        try:
            # Calculate dense optical flow using Farneback method
            flow = cv2.calcOpticalFlowFarneback(
                prev_roi,
                curr_roi,
                None,
                pyr_scale=0.5,
                levels=3,
                winsize=15,
                iterations=3,
                poly_n=5,
                poly_sigma=1.2,
                flags=0
            )
        except Exception as e:
            print(f"[Optical Flow] Error: {e}")
            return None
        
        # Extract vertical flow component (Y-direction)
        # Positive Y = moving down in image = ego vehicle moving forward
        flow_y = flow[..., 1]
        
        # Get corresponding depth
        depth_roi = depth_map[roi_top:roi_bottom, :]
        
        # Create valid mask: drivable area + valid depth + reasonable flow
        valid_depth = (depth_roi > 0.5) & (depth_roi < 50)
        valid_mask = (mask_roi > 0) & valid_depth
        
        # Also filter by flow magnitude to remove noise
        flow_magnitude = np.sqrt(flow[..., 0]**2 + flow[..., 1]**2)
        valid_flow = (flow_magnitude > 0.05) & (flow_magnitude < 50)  # pixels
        valid_mask = valid_mask & valid_flow
        
        num_valid = np.sum(valid_mask)
        print(f"[Optical Flow] Valid pixels: {num_valid}/{valid_mask.size}")
        
        if num_valid < 50:
            print("[Optical Flow] Insufficient valid pixels")
            return None
        
        # Get flow values in valid region
        valid_flow_y = flow_y[valid_mask]
        valid_depths = depth_roi[valid_mask]
        
        # Use median for robustness
        median_flow_y = np.median(valid_flow_y)
        median_depth = np.median(valid_depths)
        
        print(f"[Optical Flow] Median flow: {median_flow_y:.2f} px/frame, Depth: {median_depth:.1f}m")
        
        # Need positive flow (moving down in image) for forward motion
        if median_flow_y < 0.1:
            print("[Optical Flow] Insufficient forward motion")
            return None
        
        # Convert pixel flow to real-world speed
        # Use camera model: speed = (flow_pixels * depth) / focal_length * fps
        fy = self.K[1, 1] if self.K is not None else 500.0
        
        # Speed in m/s
        meters_per_frame = (median_flow_y * median_depth) / fy
        speed_m_per_sec = meters_per_frame * fps
        speed_kmh = speed_m_per_sec * 3.6
        
        print(f"[Optical Flow] Calculated speed: {speed_kmh:.1f} km/h")
        
        # Debug visualization
        if self.debug_mode and self.frame_count % 10 == 0:
            self._visualize_flow_debug(flow, valid_mask, roi_top, speed_kmh)
        
        # Sanity check
        if 0 < speed_kmh < 150:
            return speed_kmh
        
        print(f"[Optical Flow] Speed {speed_kmh:.1f} km/h out of range")

        # REDUCE THRESHOLDS:
        valid_flow = (flow_magnitude > 0.05) & (flow_magnitude < 100)  # More lenient
        num_valid = np.sum(valid_mask)
        
        print(f"[OPTICAL FLOW] Valid pixels after relaxation: {num_valid}")
        
        if num_valid < 50:  # Reduced from 100
            print(f"[OPTICAL FLOW] Using reduced threshold: {num_valid} pixels")
            # Don't return None yet, try with what we have
        
        if median_flow_y < 0.1:  # Reduced from 0.5
            print(f"[OPTICAL FLOW] Low flow ({median_flow_y:.2f}) but proceeding")
            # Continue anyway

        return None
    
    def _visualize_flow_debug(self, flow, valid_mask, roi_top, speed_kmh):
        """Save debug visualization of optical flow"""
        try:
            h, w = flow.shape[:2]
            
            # Create visualization
            debug_img = np.zeros((h, w, 3), dtype=np.uint8)
            
            # Draw flow vectors
            step = 20
            for y in range(0, h, step):
                for x in range(0, w, step):
                    if valid_mask[y, x]:
                        fx, fy = flow[y, x]
                        # Draw arrow
                        end_x = int(x + fx)
                        end_y = int(y + fy)
                        cv2.arrowedLine(debug_img, (x, y), (end_x, end_y), 
                                       (0, 255, 0), 1, tipLength=0.3)
            
            # Add speed text
            cv2.putText(debug_img, f"Speed: {speed_kmh:.1f} km/h", 
                       (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
            
            # Save
            cv2.imwrite(f"debug_flow_frame_{self.frame_count}.jpg", debug_img)
        except Exception as e:
            print(f"[Debug] Visualization error: {e}")
    
    def _estimate_from_depth_change(self, depth_map, fps):
        """
        Estimate speed from depth change of stationary objects
        Uses regions at mid-range distances (10-40m) for better coverage
        """
        if self.prev_depth_map is None:
            print("[DEPTH CHANGE] No previous depth map")
            return None
        
        h, w = depth_map.shape
        
        # ✅ ADJUSTED: Use wider range 10-40m (was 15-50m)
        # Focus on upper-middle region (stationary background)
        y_start = int(h * 0.2)
        y_end = int(h * 0.6)

        print(f"[DEPTH CHANGE] ROI: {y_start}-{y_end}")
        
        # Focus on middle distance where depth estimation is reliable
        curr_roi = depth_map[y_start:y_end, :]
        prev_roi = self.prev_depth_map[y_start:y_end, :]

        #print(f"[DEPTH CHANGE] Current depth range: {curr_roi.min():.1f}-{curr_roi.max():.1f}m")
        #print(f"[DEPTH CHANGE] Previous depth range: {prev_roi.min():.1f}-{prev_roi.max():.1f}m")
        
        # Valid depth range: 10-40m (mid-distance objects)
        valid_curr = (curr_roi > 5) & (curr_roi < 60)  # Was 10-40
        valid_prev = (prev_roi > 5) & (prev_roi < 60)
        combined_mask = valid_curr & valid_prev
        
        num_valid = np.sum(combined_mask)
        #print(f"[DEPTH CHANGE] Valid pixels in 10-40m range: {num_valid}")
        
        if num_valid < 50:  # ✅ Lowered from 100 to 50
            print("[Depth Change] Insufficient valid pixels")
            return None
        
        # Calculate depth change (should be negative as objects get closer)
        depth_change = curr_roi[combined_mask] - prev_roi[combined_mask]
        print(f"[DEPTH CHANGE] Depth change stats: min={depth_change.min():.3f}, max={depth_change.max():.3f}, median={np.median(depth_change):.3f}")
        
        # Use median to filter outliers
        median_change = np.median(depth_change)
        
        print(f"[Depth Change] Median change: {median_change:.3f} m/frame")
        
        # ✅ ADJUSTED: Lower threshold from -0.02 to -0.01 (1cm)
        if median_change > -0.005:
            print("[Depth Change] No forward motion detected")
            return None
        
        # Convert depth change to speed
        speed_m_per_frame = abs(median_change) * self.depth_scale_factor
        speed_m_per_sec = speed_m_per_frame * fps
        speed_kmh = speed_m_per_sec * 3.6
        
        print(f"[Depth Change] Calculated speed: {speed_kmh:.1f} km/h (scale: {self.depth_scale_factor})")
        
        # Sanity check
        if 0 < speed_kmh < 150:
            return speed_kmh
        
        print(f"[Depth Change] Speed {speed_kmh:.1f} km/h out of range")

        valid_curr = (curr_roi > 5) & (curr_roi < 60)  # Wider range
        valid_prev = (prev_roi > 5) & (prev_roi < 60)
        
        num_valid = np.sum(combined_mask)
        if num_valid < 20:  # Much lower threshold
            print(f"[DEPTH CHANGE] Using reduced threshold: {num_valid} pixels")
            # Continue with available data
        
        if median_change > -0.001:  # Much more sensitive
            print(f"[DEPTH CHANGE] Very small change ({median_change:.4f}) but proceeding")
            # Don't return None

        return None

    def _is_vehicle_moving(self, frame):
        """Detect if ego vehicle is moving at all"""
        if self.prev_gray is None:
            return True  # Assume moving initially
        
        # Simple frame difference
        diff = cv2.absdiff(frame, self.prev_gray)
        motion_score = np.mean(diff)
        
        print(f"[Motion Detection] Score: {motion_score:.2f}")
        
        # If very little change, vehicle might be stationary
        if motion_score < 2.0:
            return False
        return True
        
    def _estimate_from_lane_flow(self, gray, lane_mask, fps):
        """
        Estimate speed from lane marking movement
        Lane markings provide strong features and known geometry
        """
        if self.prev_gray is None:
            return None
        
        h, w = gray.shape
        
        # Focus on lane markings in bottom 60% of image
        roi_top = int(h * 0.4)
        lane_roi = lane_mask[roi_top:, :] > 0
        
        if np.sum(lane_roi) < 50:
            return None
        
        # Find lane marking features
        # Get coordinates of lane pixels
        y_coords, x_coords = np.where(lane_roi)
        
        if len(y_coords) < 20:
            return None
        
        # Sample points along lane markings
        points = np.column_stack((x_coords, y_coords + roi_top)).astype(np.float32)
        
        # Subsample for performance
        if len(points) > 100:
            indices = np.random.choice(len(points), 100, replace=False)
            points = points[indices]
        
        # Track features using Lucas-Kanade
        points_next, status, err = cv2.calcOpticalFlowPyrLK(
            self.prev_gray,
            gray,
            points,
            None,
            winSize=(21, 21),
            maxLevel=3
        )
        
        # Filter good points
        good_old = points[status.flatten() == 1]
        good_new = points_next[status.flatten() == 1]
        
        if len(good_old) < 10:
            return None
        
        # Calculate vertical displacement (Y-direction)
        displacements = good_new - good_old
        median_dy = np.median(displacements[:, 1])
        
        # Lane markings move down the image as we move forward
        if median_dy < 0.5:  # Not enough movement
            return None
        
        # Convert pixel displacement to speed
        # Use perspective: points farther up (smaller y) are farther away
        avg_y = np.mean(good_old[:, 1])
        
        # Rough estimation: at y=0.7*h, approximately 10m ahead
        # This is a simplification - ideally use camera calibration
        estimated_distance = 5 + (1.0 - avg_y / h) * 30  # 5-35m range
        
        fy = self.K[1, 1] if self.K is not None else 500
        meters_per_pixel = estimated_distance / fy
        speed_m_per_frame = abs(median_dy) * meters_per_pixel
        speed_m_per_sec = speed_m_per_frame * fps
        speed_kmh = speed_m_per_sec * 3.6
        
        # Sanity check
        if 0 < speed_kmh < 200:
            return speed_kmh
        
        return None
    
    def set_depth_scale(self, scale_factor):
        """
        Manually set depth scale factor for calibration
        
        Args:
            scale_factor: Multiplier for depth-based speeds
                         - Use > 1.0 if speeds are too low
                         - Use < 1.0 if speeds are too high
                         - Typical range: 0.5 to 3.0
        """
        self.depth_scale_factor = scale_factor
        print(f"✅ [Ego Speed] Depth scale factor set to: {scale_factor}")
    
    def calibrate_from_known_speed(self, measured_speed_kmh, current_flow_pixels):
        """
        Calibrate the estimator using a known speed measurement
        Useful for one-time calibration with GPS or vehicle data
        """
        if measured_speed_kmh > 0 and current_flow_pixels > 0:
            self.pixels_per_meter = current_flow_pixels / (measured_speed_kmh / 3.6)
            self.is_calibrated = True
            print(f"✅ Speed estimator calibrated: {self.pixels_per_meter:.2f} px/m")
    
    def reset(self):
        """Reset estimator state (e.g., when video changes)"""
        self.prev_gray = None
        self.prev_depth_map = None
        self.prev_features = None
        self.speed_history.clear()

class CarFollowingSystem(EgoSpeedEstimator):
    """
    Advanced Car Following and Safe Distance Monitoring System
    Tracks lead vehicle and ensures safe following distance based on speed
    """
    def __init__(self, alert_manager=None, log_file="car_following_log.csv", 
                 camera_height=1.2, K=None, debug_mode=False):
        super().__init__(camera_height, K, debug_mode)
        self.alert_manager = alert_manager
        
        # Safety parameters
        self.min_safe_distance = 5.0  # meters - absolute minimum
        self.reaction_time = 2.0  # seconds - typical driver reaction time
        self.time_headway = 2.0  # seconds - recommended following time
        
        # Ego speed estimation
        #self.ego_speed_estimator = ego_speed_estimator
        self.ego_speed_history = deque(maxlen=30)
        self.lead_vehicle_history = {}  # track_id: deque of (distance, timestamp)
        
        # Alert thresholds
        self.critical_distance_threshold = 0.7  # 70% of safe distance = critical
        self.warning_distance_threshold = 1.0  # 100% of safe distance = warning
        self.alert_cooldown = 2.0  # seconds between alerts
        self.last_alert_time = 0
        
        # Lead vehicle tracking with temporal consistency
        self.current_lead_vehicle = None
        self.lead_vehicle_confidence = 0.0
        self.lead_vehicle_stable_frames = 0  # Track how long we've been following this vehicle
        self.min_stable_frames = 5  # Require 5 frames before switching lead vehicle
        
        # Lane detection parameters
        self.lane_width_px = 180  # Narrower lane width for stricter filtering
        self.max_lateral_offset = 0.3  # Maximum 30% offset from center as ratio
        
        # Distance validation
        self.max_distance_jump = 5.0  # meters - maximum frame-to-frame distance change
        self.previous_lead_distance = None

        # Per-track depth smoothing (EMA) and stationary detection
        self._depth_ema = {}          # track_id -> EMA-smoothed distance
        self._bbox_centroid_hist = {} # track_id -> deque of (cx, cy) pixel centroids

        # Time-to-Collision (TTC) parameters
        self.ttc_critical = 2.0  # seconds
        self.ttc_warning = 3.5  # seconds
        
        # CSV Logging
        self.log_file = log_file
        self.frame_count = 0
        self._initialize_csv()
        
    def _initialize_csv(self):
        """Initialize CSV log file"""
        if not Path(self.log_file).exists():
            with open(self.log_file, 'w', newline='') as f:
                writer = csv.writer(f)
                writer.writerow([
                    "frame_id",
                    "timestamp",
                    "lead_vehicle_id",
                    "distance_m",
                    "relative_speed_kmh",
                    "safe_distance_m",
                    "distance_ratio",
                    "ttc_seconds",
                    "risk_level",
                    "alert_triggered",
                    "alert_message"
                ])
            print(f"✅ Created car following log: {self.log_file}")
    
    def calculate_safe_distance(self, ego_speed_kmh):
        """
        Calculate safe following distance based on speed
        
        Uses the industry-standard 2-second rule with reaction time buffer
        
        Standards by speed:
        - 30 km/h (18 mph): ~17m (city)
        - 50 km/h (31 mph): ~28m (urban)
        - 80 km/h (50 mph): ~44m (highway)
        - 100 km/h (62 mph): ~56m (highway)
        
        Formula: Safe Distance = (Speed in m/s) × Time Headway
        
        Args:
            ego_speed_kmh: Current vehicle speed in km/h
            
        Returns:
            Safe following distance in meters
        """
        # Minimum safe distance for stopped/very slow traffic
        if ego_speed_kmh < 5:
            return self.min_safe_distance
        
        # Convert speed to m/s
        speed_ms = ego_speed_kmh / 3.6
        
        # Apply 2-second rule: maintain 2 seconds of travel distance
        # This accounts for reaction time + braking distance
        safe_distance = speed_ms * self.time_headway
        
        # Ensure we never go below minimum
        safe_distance = max(self.min_safe_distance, safe_distance)
        
        # Add small buffer for speeds above 80 km/h
        if ego_speed_kmh > 80:
            safe_distance *= 1.1  # 10% extra buffer for highway speeds
        
        return safe_distance
    
    def set_ego_speed(self, speed_kmh):
        """
        Manually set ego vehicle speed (useful when speed is known from external source)
        
        Args:
            speed_kmh: Vehicle speed in km/h
        """
        self.ego_speed_history.append(speed_kmh)
        print(f"[Ego Speed] Set to {speed_kmh:.1f} km/h")
    
    def estimate_ego_speed(self, frame, depth_map, drivable_mask, fps):
        """Get ego vehicle speed from estimator or history"""
        speed = self.estimate_speed(frame, depth_map, drivable_mask, fps)
        
        # Accept ANY valid positive speed
        if speed is not None and speed > 0:
            self.ego_speed_history.append(speed)
            return speed
        
        # Use median of recent history
        if len(self.ego_speed_history) > 2:
            return float(np.median(list(self.ego_speed_history)[-5:]))
        
        # Default for first few frames
        return 20.0

    def identify_lead_vehicle(self, tracked_boxes, categories, identities, depth_map, K, lane_mask=None):
        """
        Identify the lead vehicle (closest vehicle in ego lane) using depth estimation
        with improved filtering and temporal consistency
        
        Args:
            tracked_boxes: Bounding boxes of tracked objects
            categories: Object categories
            identities: Tracking IDs
            depth_map: Depth estimation map
            K: Camera intrinsics matrix
            lane_mask: Optional lane segmentation mask for better lane detection
            
        Returns: lead vehicle dict or None
        """
        if len(tracked_boxes) == 0:
            self.lead_vehicle_stable_frames = 0
            return None
        
        h, w = depth_map.shape[:2]
        ego_lane_center = w // 2
        
        # Dynamically adjust lane width based on lane detection if available
        lane_width = self.lane_width_px
        if lane_mask is not None:
            detected_width = self._estimate_lane_width(lane_mask)
            if detected_width:
                lane_width = min(detected_width * 0.7, 250)  # Use 70% of detected width
        
        candidates = []
        
        for i, box in enumerate(tracked_boxes):
            x1, y1, x2, y2 = map(int, box)
            cat = int(categories[i])
            track_id = int(identities[i])
            
            # Only consider vehicles (car, truck, bus, motorbike)
            if cat not in [2, 3, 5, 7]:
                continue
            
            # Calculate vehicle position
            center_x = (x1 + x2) // 2
            bottom_y = y2  # Bottom of box (ground contact point)
            bbox_width = x2 - x1
            bbox_height = y2 - y1
            
            # Filter 1: Lane position check
            lateral_offset = abs(center_x - ego_lane_center)
            lateral_ratio = lateral_offset / (w / 2)  # Normalize to [-1, 1]
            
            if lateral_offset > lane_width:
                continue  # Clearly outside ego lane
            
            # Filter 2: Vehicle must be substantially in front (not at edge of frame)
            if bottom_y < h * 0.3:  # Too high in frame = too far or different lane
                continue
            
            # Filter 3: Size-based filtering (perspective check)
            # Vehicles very far away should appear smaller
            min_bbox_height = 30  # pixels - minimum for consideration
            if bbox_height < min_bbox_height:
                continue
            
            # ✅ Enhanced depth sampling with validation
            distance, depth_confidence = self._sample_vehicle_depth(
                depth_map, x1, y1, x2, y2, center_x, bottom_y
            )
            
            if distance is None:
                continue
            
            # Filter 4: Distance validation
            if not (2.0 < distance < 80.0):
                continue
            
            # Filter 5: Temporal consistency - check for unrealistic distance jumps
            if self.previous_lead_distance is not None:
                distance_change = abs(distance - self.previous_lead_distance)
                if distance_change > self.max_distance_jump:
                    # Large jump detected - might be wrong vehicle
                    print(f"[Lead Filter] ID {track_id}: Distance jump {distance_change:.1f}m - suspicious")
                    depth_confidence *= 0.3  # Reduce confidence drastically
            
            # Apply depth correction
            corrected_distance = depth_correction(
                (x1, y1, x2, y2), 
                cat, 
                distance, 
                K,
                label=None,
                fx_override=True
            )
            
            # Filter 6: Perspective consistency check
            # Closer vehicles should have larger bounding boxes
            expected_height = self._estimate_expected_bbox_height(corrected_distance, cat, K)
            height_ratio = bbox_height / max(expected_height, 1)
            
            # If vehicle appears too small for its reported distance, it might be in another lane
            if height_ratio < 0.5:  # Much smaller than expected
                print(f"[Lead Filter] ID {track_id}: Bbox too small for distance {corrected_distance:.1f}m")
                depth_confidence *= 0.4
            
            # Calculate composite confidence score
            # Factors: lane position, depth quality, size consistency, temporal stability
            position_confidence = 1.0 - (lateral_ratio * 0.8)  # Closer to center = higher
            size_confidence = min(1.0, height_ratio)
            temporal_confidence = 1.0
            
            # Bonus for current lead vehicle (temporal consistency)
            if self.current_lead_vehicle == track_id and self.lead_vehicle_stable_frames > 3:
                temporal_confidence = 1.3  # Prefer keeping same vehicle
            
            total_confidence = (
                position_confidence * 0.35 +
                depth_confidence * 0.30 +
                size_confidence * 0.20 +
                temporal_confidence * 0.15
            )
            
            candidates.append({
                'track_id': track_id,
                'distance': corrected_distance,
                'raw_distance': distance,
                'center_x': center_x,
                'center_y': bottom_y,
                'confidence': min(1.0, total_confidence),
                'category': cat,
                'bbox': (x1, y1, x2, y2),
                'lateral_offset': lateral_offset,
                'lateral_ratio': lateral_ratio,
                'depth_confidence': depth_confidence,
                'bbox_height': bbox_height
            })
        
        if not candidates:
            self.lead_vehicle_stable_frames = 0
            self.previous_lead_distance = None
            return None
        
        # Selection strategy: Weighted score combining distance and confidence
        # Prioritize closest vehicle with high confidence
        for candidate in candidates:
            # Score: closer + confident = higher score
            # Use inverse distance so closer = higher score
            distance_score = 1.0 / (candidate['distance'] + 1.0)
            candidate['final_score'] = (
                distance_score * 0.6 + 
                candidate['confidence'] * 0.4
            )
        
        # Sort by final score
        candidates.sort(key=lambda x: x['final_score'], reverse=True)
        lead = candidates[0]
        
        # Require minimum confidence threshold
        if lead['confidence'] < 0.4:
            print(f"[Lead Filter] Best candidate ID {lead['track_id']} has low confidence {lead['confidence']:.2f}")
            self.lead_vehicle_stable_frames = 0
            return None
        
        # Update tracking
        if self.current_lead_vehicle != lead['track_id']:
            # Switching to new lead vehicle - require stability
            if self.lead_vehicle_stable_frames < self.min_stable_frames:
                # Not stable enough yet, increment counter
                self.lead_vehicle_stable_frames += 1
                print(f"[Lead Tracking] Candidate ID {lead['track_id']} needs {self.min_stable_frames - self.lead_vehicle_stable_frames} more stable frames")
                # Keep current lead if we have one
                if self.current_lead_vehicle is not None:
                    # Try to find current lead in candidates
                    for c in candidates:
                        if c['track_id'] == self.current_lead_vehicle:
                            lead = c
                            break
            else:
                # Stable enough to switch
                print(f"[Lead Tracking] Switching to new lead vehicle: ID {lead['track_id']}, "
                      f"Distance: {lead['distance']:.1f}m, Confidence: {lead['confidence']:.2f}")
                self.current_lead_vehicle = lead['track_id']
                self.lead_vehicle_confidence = lead['confidence']
                self.lead_vehicle_stable_frames = 0
        else:
            # Same vehicle, increment stability
            self.lead_vehicle_stable_frames = min(30, self.lead_vehicle_stable_frames + 1)
        
        # Update previous distance for next frame comparison
        self.previous_lead_distance = lead['distance']
        
        return lead
    
    def _sample_vehicle_depth(self, depth_map, x1, y1, x2, y2, center_x, bottom_y):
        """
        Sample depth at vehicle location with quality estimation
        Returns: (distance, confidence)
        """
        h, w = depth_map.shape[:2]
        
        # Sample bottom-center region (most reliable for ground vehicles)
        sample_width = min(40, (x2 - x1) // 2)
        sample_height = min(20, (y2 - y1) // 4)
        
        y_start = max(0, bottom_y - sample_height)
        y_end = min(h, bottom_y + 3)
        x_start = max(0, center_x - sample_width)
        x_end = min(w, center_x + sample_width)
        
        depth_patch = depth_map[y_start:y_end, x_start:x_end]
        
        if depth_patch.size == 0:
            return None, 0.0
        
        # Filter out zeros and outliers
        valid_depths = depth_patch[(depth_patch > 0.5) & (depth_patch < 100)]
        
        if len(valid_depths) < 5:
            return None, 0.0
        
        # Use median for robustness
        median_depth = float(np.median(valid_depths))
        std_depth = float(np.std(valid_depths))
        
        # Confidence based on depth consistency
        # Low std = high confidence
        confidence = 1.0 / (1.0 + std_depth * 2.0)
        confidence = np.clip(confidence, 0.0, 1.0)
        
        return median_depth, confidence
    
    def _estimate_expected_bbox_height(self, distance, category, K):
        """
        Estimate expected bounding box height based on distance and vehicle type
        """
        # Typical vehicle heights (meters)
        vehicle_heights = {
            2: 1.5,   # car
            3: 1.3,   # motorbike
            5: 3.2,   # bus
            7: 3.0,   # truck
        }
        
        real_height = vehicle_heights.get(category, 1.5)
        fy = K[1, 1]  # Focal length Y
        
        # Project height: pixels = (real_height * fy) / distance
        expected_height = (real_height * fy) / max(distance, 0.1)
        
        return expected_height
    
    def _estimate_lane_width(self, lane_mask):
        """
        Estimate lane width from lane segmentation mask
        """
        if lane_mask is None:
            return None
        
        h, w = lane_mask.shape[:2]
        
        # Sample bottom third of image
        roi = lane_mask[int(h * 0.7):, :]
        
        # Find lane markings
        lane_pixels = np.where(roi > 0)
        
        if len(lane_pixels[1]) < 10:
            return None
        
        # Estimate width as span of lane pixels
        left_edge = np.min(lane_pixels[1])
        right_edge = np.max(lane_pixels[1])
        
        lane_width = right_edge - left_edge
        
        return lane_width if 100 < lane_width < 400 else None
    
    def calculate_relative_speed(self, track_id, current_distance, current_time, bbox=None):
        """
        Calculate relative speed between ego and lead vehicle using depth measurements.
        Positive = lead vehicle moving away, Negative = closing in.
        Returns: relative speed in km/h

        Improvements over naive depth-diff:
          1. EMA depth smoothing   — damps frame-to-frame sensor noise
          2. Depth variance clamp  — depth jitter on stationary vehicles collapses to 0
          3. Pixel-motion clamp    — zero speed if bbox centroid barely moves in image
        """
        EMA_ALPHA         = 0.35   # smoothing factor (lower = smoother, more lag)
        STATIONARY_VAR    = 0.08   # m²  — depth variance below this → call it stationary
        PIXEL_MOTION_CLAMP = 4.0   # px  — centroid RMS movement below this → zero speed
        CENTROID_WINDOW   = 8      # frames of centroid history to use

        # ── 1. EMA-smooth the incoming depth ────────────────────────────────
        if track_id not in self._depth_ema:
            self._depth_ema[track_id] = current_distance
        else:
            self._depth_ema[track_id] = (EMA_ALPHA * current_distance +
                                         (1 - EMA_ALPHA) * self._depth_ema[track_id])
        smoothed_distance = self._depth_ema[track_id]

        # ── 2. Update depth history with smoothed value ──────────────────────
        if track_id not in self.lead_vehicle_history:
            self.lead_vehicle_history[track_id] = deque(maxlen=30)
        history = self.lead_vehicle_history[track_id]
        history.append((smoothed_distance, current_time))

        # ── 3. Update bbox centroid history ──────────────────────────────────
        if bbox is not None:
            x1, y1, x2, y2 = bbox
            cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
            if track_id not in self._bbox_centroid_hist:
                self._bbox_centroid_hist[track_id] = deque(maxlen=CENTROID_WINDOW)
            self._bbox_centroid_hist[track_id].append((cx, cy))

        if len(history) < 3:
            return 0.0

        time_span = history[-1][1] - history[0][1]
        if time_span < 0.2:
            return 0.0

        # ── 4. Depth-variance stationary check ───────────────────────────────
        depths = np.array([d for d, _ in history])
        if np.var(depths) < STATIONARY_VAR:
            print(f"[Speed Calc] ID {track_id}: stationary (depth var={np.var(depths):.4f})")
            return 0.0

        # ── 5. Pixel-motion stationary check ─────────────────────────────────
        if track_id in self._bbox_centroid_hist:
            pts = list(self._bbox_centroid_hist[track_id])
            if len(pts) >= 3:
                xs = np.array([p[0] for p in pts])
                ys = np.array([p[1] for p in pts])
                rms_motion = np.sqrt(np.var(xs) + np.var(ys))
                if rms_motion < PIXEL_MOTION_CLAMP:
                    print(f"[Speed Calc] ID {track_id}: stationary (px motion={rms_motion:.1f}px)")
                    return 0.0

        # ── 6. Linear regression on smoothed depth history ───────────────────
        times = np.array([t for _, t in history]) - history[0][1]
        if times[-1] - times[0] < 0.1:
            return 0.0

        slope, _ = np.polyfit(times, depths, 1)
        relative_speed_kmh = slope * 3.6

        if abs(relative_speed_kmh) > 200:
            return 0.0

        print(f"[Speed Calc] ID {track_id}: {relative_speed_kmh:+.1f} km/h "
              f"(distance: {smoothed_distance:.1f}m)")
        return relative_speed_kmh
    
    def calculate_ttc(self, distance, relative_speed_kmh):
        """
        Calculate Time-to-Collision (TTC)
        Returns TTC in seconds, or None if vehicles are separating
        """
        if relative_speed_kmh >= 0:
            # Vehicles separating or maintaining distance
            return None
        
        # Convert relative speed to m/s
        relative_speed_ms = abs(relative_speed_kmh) / 3.6
        
        if relative_speed_ms < 0.1:
            return None
        
        # TTC = distance / relative_speed
        ttc = distance / relative_speed_ms
        
        return ttc
    
    def assess_risk(self, distance, safe_distance, ttc):
        """
        Assess risk level based on distance and TTC
        Returns: risk_level, color, should_alert
        """
        if distance is None or safe_distance is None:
            return "unknown", (128, 128, 128), False
        
        distance_ratio = distance / safe_distance
        
        # Critical: Very close or imminent collision
        if distance_ratio < self.critical_distance_threshold or (ttc and ttc < self.ttc_critical):
            return "critical", (0, 0, 255), True  # Red
        
        # Warning: Below safe distance
        elif distance_ratio < self.warning_distance_threshold or (ttc and ttc < self.ttc_warning):
            return "warning", (0, 165, 255), True  # Orange
        
        # Caution: Close to safe distance threshold
        elif distance_ratio < 1.2:
            return "caution", (0, 255, 255), False  # Yellow
        
        # Safe: Adequate distance
        else:
            return "safe", (0, 255, 0), False  # Green
    
    def visualize(self, frame, lead_vehicle, ego_speed, safe_distance, 
                  distance, relative_speed, ttc, risk_level, color):
        """
        Draw car following visualization on frame
        """
        h, w = frame.shape[:2]
        
        if lead_vehicle is None:
            # No lead vehicle - draw compact status in top-left
            panel_width = 280
            panel_height = 60
            panel_x = 10
            panel_y = 10
            
            overlay = frame.copy()
            cv2.rectangle(overlay, (panel_x, panel_y), 
                         (panel_x + panel_width, panel_y + panel_height), (0, 0, 0), -1)
            cv2.addWeighted(overlay, 0.7, frame, 0.3, 0, frame)
            
            cv2.rectangle(frame, (panel_x, panel_y), 
                         (panel_x + panel_width, panel_y + panel_height), (128, 128, 128), 2)
            
            cv2.putText(frame, "Car Following: No Lead Vehicle", (panel_x + 10, panel_y + 35),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)
            return
        
        # Draw bounding box around lead vehicle
        x1, y1, x2, y2 = lead_vehicle['bbox']
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 3)
        
        # Draw "LEAD VEHICLE" label above box
        label_y = max(y1 - 10, 20)
        cv2.putText(frame, "LEAD VEHICLE", (x1, label_y),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
        
        # Draw distance line from bottom center to lead vehicle
        ego_pos = (w // 2, h - 20)
        lead_pos = (lead_vehicle['center_x'], lead_vehicle['center_y'])
        cv2.line(frame, ego_pos, lead_pos, color, 2)
        
        # Draw distance text on line
        mid_x = (ego_pos[0] + lead_pos[0]) // 2
        mid_y = (ego_pos[1] + lead_pos[1]) // 2
        cv2.putText(frame, f"{distance:.1f}m", (mid_x - 30, mid_y),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
        
        # Draw compact info panel - TOP LEFT
        panel_width = 320
        panel_height = 145
        panel_x = 10  # Top left corner
        panel_y = 10
        
        # Semi-transparent background
        overlay = frame.copy()
        cv2.rectangle(overlay, (panel_x, panel_y), 
                     (panel_x + panel_width, panel_y + panel_height), (0, 0, 0), -1)
        cv2.addWeighted(overlay, 0.7, frame, 0.3, 0, frame)
        
        # Border with risk color
        cv2.rectangle(frame, (panel_x, panel_y), 
                     (panel_x + panel_width, panel_y + panel_height), color, 2)
        
        # Title with risk level
        risk_text = risk_level.upper()
        if risk_level == "critical":
            risk_text = "⚠️ " + risk_text + " ⚠️"
        
        cv2.putText(frame, f"Following: {risk_text}", (panel_x + 10, panel_y + 25),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.65, color, 2)
        
        # Ego speed with indicator
        speed_source = "est"
        cv2.putText(frame, f"Speed: {ego_speed:.0f} km/h ({speed_source})", 
                   (panel_x + 10, panel_y + 140),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 200, 200), 1)
        
        # Distance info with depth source indicator
        cv2.putText(frame, f"Distance: {distance:.1f}m", (panel_x + 10, panel_y + 50),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)
        cv2.putText(frame, f"Safe Dist: {safe_distance:.1f}m", (panel_x + 10, panel_y + 72),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)
        
        # Show confidence if available
        if 'confidence' in lead_vehicle:
            confidence_pct = int(lead_vehicle['confidence'] * 100)
            cv2.putText(frame, f"Conf: {confidence_pct}%", 
                       (panel_x + 220, panel_y + 50),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 200, 200), 1)
        
        # Relative speed with color coding (only show when meaningfully non-zero)
        if abs(relative_speed) >= 0.5:
            rel_speed_color = (0, 255, 0) if relative_speed >= 0 else (0, 0, 255)
            direction = "↑" if relative_speed >= 0 else "↓"
            cv2.putText(frame, f"Rel Speed: {direction}{abs(relative_speed):.1f} km/h",
                       (panel_x + 10, panel_y + 94), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                       rel_speed_color, 1)

        # TTC if applicable (suppress when None / separating)
        if ttc is not None:
            ttc_color = (0, 0, 255) if ttc < self.ttc_critical else (0, 165, 255)
            cv2.putText(frame, f"TTC: {ttc:.1f}s", (panel_x + 10, panel_y + 116),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.55, ttc_color, 2)
        
        # Compact distance bar on the right side of panel
        bar_x = panel_x + 235
        bar_y = panel_y + 70
        bar_width = 70
        bar_height = 60
        
        # Background
        cv2.rectangle(frame, (bar_x, bar_y), 
                     (bar_x + bar_width, bar_y + bar_height), (50, 50, 50), -1)
        
        # Calculate fill based on distance ratio
        distance_ratio = min(1.5, distance / safe_distance)
        fill_height = int(bar_height * (distance_ratio / 1.5))
        fill_y = bar_y + bar_height - fill_height
        
        cv2.rectangle(frame, (bar_x, fill_y), 
                     (bar_x + bar_width, bar_y + bar_height), color, -1)
        
        # Safe distance line marker
        safe_marker_y = bar_y + bar_height - int(bar_height * (1.0 / 1.5))
        cv2.line(frame, (bar_x, safe_marker_y), (bar_x + bar_width, safe_marker_y), 
                (0, 255, 0), 2)
        cv2.putText(frame, "Safe", (bar_x + 5, safe_marker_y - 3),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.35, (255, 255, 255), 1)
    
    def update(self, frame, tracked_boxes, categories, identities, 
               depth_map, K, fps=30, frame_id=None, lane_mask=None, drivable_mask=None):
        """
        Main update function - call every frame
        
        Args:
            frame: Video frame
            tracked_boxes: Detected bounding boxes
            categories: Object categories
            identities: Tracking IDs
            depth_map: Depth estimation map
            K: Camera intrinsics
            fps: Frame rate
            frame_id: Frame number
            lane_mask: Optional lane segmentation mask for improved lane detection
            drivable_mask: Optional drivable area mask for speed estimation
            
        Returns: lead_vehicle_info, risk_level
        """
        self.frame_count += 1
        if frame_id is None:
            frame_id = self.frame_count
        
        current_time = time.time()
        
        # Estimate ego speed using optical flow + depth
        ego_speed = self.estimate_ego_speed(frame, depth_map, drivable_mask, fps)
        
        # Calculate safe distance
        safe_distance = self.calculate_safe_distance(ego_speed)
        
        # Identify lead vehicle with improved filtering
        lead_vehicle = self.identify_lead_vehicle(
            tracked_boxes, categories, identities, depth_map, K, lane_mask
        )
        
        if lead_vehicle is None:
            # No lead vehicle detected
            self._log_to_csv(frame_id, None, None, None, safe_distance, 
                           None, None, "no_lead", False, "")
            return None, "no_lead"
        
        # Get lead vehicle data
        track_id = lead_vehicle['track_id']
        distance = lead_vehicle['distance']
        
        # Calculate relative speed
        relative_speed = self.calculate_relative_speed(
            track_id, distance, current_time, bbox=lead_vehicle.get('bbox'))
        
        # Calculate TTC
        ttc = self.calculate_ttc(distance, relative_speed)
        
        # Assess risk
        risk_level, color, should_alert = self.assess_risk(distance, safe_distance, ttc)
        
        # Trigger alerts if needed
        alert_triggered = False
        alert_message = ""
        
        if should_alert and (current_time - self.last_alert_time) > self.alert_cooldown:
            if risk_level == "critical":
                alert_message = f"⚠️ CRITICAL: Too close to lead vehicle! ({distance:.1f}m)"
                if ttc and ttc < self.ttc_critical:
                    alert_message += f" TTC: {ttc:.1f}s"
            elif risk_level == "warning":
                alert_message = f"⚠️ WARNING: Reduce speed! Distance: {distance:.1f}m"
            
            if self.alert_manager and alert_message:
                self.alert_manager.trigger("car_following", alert_message)
            else:
                print(f"[CAR FOLLOWING] {alert_message}")
            
            self.last_alert_time = current_time
            alert_triggered = True
        
        # Log to CSV
        distance_ratio = distance / safe_distance if safe_distance > 0 else 0
        self._log_to_csv(
            frame_id, track_id, distance, relative_speed, safe_distance,
            distance_ratio, ttc, risk_level, alert_triggered, alert_message
        )
        
        # Visualize
        self.visualize(frame, lead_vehicle, ego_speed, safe_distance, 
                      distance, relative_speed, ttc, risk_level, color)
        
        return lead_vehicle, risk_level
    
    def _log_to_csv(self, frame_id, track_id, distance, relative_speed, 
                    safe_distance, distance_ratio, ttc, risk_level, 
                    alert_triggered, alert_message):
        """Log car following data to CSV"""
        with open(self.log_file, 'a', newline='') as f:
            writer = csv.writer(f)
            writer.writerow([
                frame_id,
                time.strftime("%Y-%m-%d %H:%M:%S"),
                track_id if track_id else "N/A",
                f"{distance:.2f}" if distance else "N/A",
                f"{relative_speed:.2f}" if relative_speed is not None else "N/A",
                f"{safe_distance:.2f}" if safe_distance else "N/A",
                f"{distance_ratio:.2f}" if distance_ratio else "N/A",
                f"{ttc:.2f}" if ttc else "N/A",
                risk_level,
                alert_triggered,
                alert_message
            ])

import cv2
import numpy as np
from collections import defaultdict, deque
import time
import csv
from pathlib import Path

class CollisionDetectionSystem:
    """
    Comprehensive collision detection system for:
    1. Frontal collisions (lead vehicle braking)
    2. Lateral collisions (lane merging/cutting)
    3. Rear collisions (vehicles approaching from behind)
    4. Side collisions (adjacent lane vehicles)
    """
    
    def __init__(self, alert_manager=None, log_file="collision_log.csv"):
        self.alert_manager = alert_manager
        
        # Vehicle tracking history
        self.vehicle_trajectories = defaultdict(lambda: {
            'positions': deque(maxlen=30),  # (x, y, depth) history
            'lateral_velocity': 0.0,  # pixels/frame in X direction
            'depth_velocity': 0.0,  # meters/frame in Z direction
            'last_update': 0,
            'lane_position': 'unknown',  # 'left', 'center', 'right'
            'threat_level': 'none'  # 'none', 'low', 'medium', 'high', 'critical'
        })
        
        # Collision zones
        self.frame_width = None
        self.ego_lane_bounds = None  # (left_x, right_x)
        self.collision_zones = {}
        
        # Alert parameters
        self.ttc_critical = 2.0  # seconds
        self.ttc_warning = 3.5  # seconds
        self.lateral_velocity_threshold = 3.0  # pixels/frame
        self.alert_cooldown = 1.5  # seconds
        self.last_alert_time = {}
        
        # Collision prediction
        self.collision_predictions = []
        
        # CSV logging
        self.log_file = log_file
        self._initialize_csv()
        
    def _initialize_csv(self):
        """Initialize CSV log file"""
        if not Path(self.log_file).exists():
            with open(self.log_file, 'w', newline='') as f:
                writer = csv.writer(f)
                writer.writerow([
                    "frame_id", "timestamp", "vehicle_id", "collision_type",
                    "threat_level", "ttc_seconds", "lateral_velocity",
                    "distance_m", "alert_message"
                ])
            print(f"✅ Created collision log: {self.log_file}")
    
    def update(self, frame, tracked_boxes, categories, identities, depth_map, 
               K, ego_lane_bounds=None, fps=30, frame_id=None):
        """
        Main collision detection update
        
        Args:
            frame: Current video frame
            tracked_boxes: Bounding boxes
            categories: Object categories
            identities: Tracking IDs
            depth_map: Depth estimation
            K: Camera intrinsics
            ego_lane_bounds: (left_x, right_x) in pixels
            fps: Frame rate
            frame_id: Current frame number
        
        Returns:
            collision_threats: List of detected threats
        """
        h, w = frame.shape[:2]
        self.frame_width = w
        
        # Define ego lane if not provided
        if ego_lane_bounds is None:
            lane_center = w // 2
            lane_width = 180  # pixels
            self.ego_lane_bounds = (lane_center - lane_width // 2, 
                                   lane_center + lane_width // 2)
        else:
            self.ego_lane_bounds = ego_lane_bounds
        
        current_time = time.time()
        collision_threats = []
        
        # Update vehicle trajectories
        active_ids = set()
        
        for i, box in enumerate(tracked_boxes):
            x1, y1, x2, y2 = map(int, box)
            cat = int(categories[i])
            track_id = int(identities[i])
            
            # Only track vehicles
            if cat not in [2, 3, 5, 7]:
                continue
            
            active_ids.add(track_id)
            
            # Calculate vehicle position
            center_x = (x1 + x2) // 2
            bottom_y = y2
            
            # Get depth with better sampling
            patch_size = 5
            y_start = max(0, bottom_y - patch_size//2)
            y_end = min(depth_map.shape[0], bottom_y + patch_size//2 + 1)
            x_start = max(0, center_x - patch_size//2)
            x_end = min(depth_map.shape[1], center_x + patch_size//2 + 1)
            
            depth_patch = depth_map[y_start:y_end, x_start:x_end]
            valid_depths = depth_patch[(depth_patch > 0.5) & (depth_patch < 100)]
            
            if len(valid_depths) == 0:
                continue
                
            depth = float(np.median(valid_depths))
            
            # ✅ Skip if too far away
            if depth > 50.0:  # Ignore vehicles beyond 50m
                continue
            
            # Update trajectory
            self._update_trajectory(track_id, center_x, bottom_y, depth, current_time)
            
            # Determine lane position
            lane_pos = self._classify_lane_position(center_x)
            self.vehicle_trajectories[track_id]['lane_position'] = lane_pos
            
            # Calculate velocities
            self._calculate_velocities(track_id, fps)
            
            # Check for collision threats
            threat = self._assess_collision_threat(
                track_id, center_x, bottom_y, depth, 
                (x1, y1, x2, y2), lane_pos, fps
            )
            
            if threat:
                collision_threats.append(threat)
                
                # Log threat
                self._log_collision_threat(frame_id, track_id, threat)
                
                # Trigger alert if needed
                self._trigger_collision_alert(track_id, threat, current_time)
        
        # Clean up old tracks
        self._cleanup_old_tracks(active_ids, current_time)
        
        # Visualize threats
        self._visualize_threats(frame, collision_threats, tracked_boxes, identities)
        
        return collision_threats
    
    def _update_trajectory(self, track_id, x, y, depth, timestamp):
        """Update vehicle trajectory history"""
        traj = self.vehicle_trajectories[track_id]
        traj['positions'].append((x, y, depth, timestamp))
        traj['last_update'] = timestamp
    
    def _classify_lane_position(self, center_x):
        """Classify which lane the vehicle is in with better boundaries"""
        if self.ego_lane_bounds is None:
            return 'unknown'
        
        left_bound, right_bound = self.ego_lane_bounds
        lane_width = right_bound - left_bound
        
        # Use more realistic lane boundaries with margins
        ego_left = left_bound
        ego_right = right_bound
        left_lane_right = ego_left - lane_width * 0.2  # Left adjacent lane
        right_lane_left = ego_right + lane_width * 0.2  # Right adjacent lane
        
        if ego_left <= center_x <= ego_right:
            return 'ego'
        elif left_lane_right <= center_x < ego_left:
            return 'left_edge'  # Very close to ego lane from left
        elif ego_right < center_x <= right_lane_left:
            return 'right_edge'  # Very close to ego lane from right
        elif center_x < left_lane_right:
            return 'left'  # Proper left lane
        elif center_x > right_lane_left:
            return 'right'  # Proper right lane
        else:
            return 'unknown'
    
    def _calculate_velocities(self, track_id, fps):
        """Calculate lateral and depth velocities"""
        traj = self.vehicle_trajectories[track_id]
        positions = list(traj['positions'])
        
        if len(positions) < 5:
            return
        
        # Get positions from 5 frames ago and current
        old_x, old_y, old_depth, old_time = positions[0]
        new_x, new_y, new_depth, new_time = positions[-1]
        
        time_delta = new_time - old_time
        if time_delta < 0.1:
            return
        
        # Lateral velocity (pixels/frame)
        lateral_velocity = (new_x - old_x) / (len(positions) - 1)
        traj['lateral_velocity'] = lateral_velocity
        
        # Depth velocity (meters/frame)
        depth_velocity = (new_depth - old_depth) / (len(positions) - 1)
        traj['depth_velocity'] = depth_velocity

    def _filter_distant_threats(self, threats):
        """
        Filter out distant threats and keep only the most immediate ones
        """
        if not threats:
            return []
        
        # Sort threats by distance (closest first)
        threats_sorted = sorted(threats, key=lambda x: x['depth'])
        
        # Keep only closest 2-3 threats maximum
        max_simultaneous_threats = 3
        filtered_threats = threats_sorted[:max_simultaneous_threats]
        
        # Further filter: remove threats beyond reasonable distance
        final_threats = [t for t in filtered_threats if t['depth'] < 40.0]
        
        # Debug output
        if len(threats) != len(final_threats):
            print(f"[Threat Filter] Reduced {len(threats)} threats to {len(final_threats)} closest ones")
        
        return final_threats
    
    def _assess_collision_threat(self, track_id, x, y, depth, bbox, lane_pos, fps):
        """
        Assess collision threat with distance-based filtering
        Only consider vehicles within reasonable threat range
        """
        # ✅ CRITICAL: Filter by distance first
        max_threat_distance = 40.0  # meters - ignore vehicles beyond this
        if depth > max_threat_distance:
            return None  # Too far away to be a threat
        
        traj = self.vehicle_trajectories[track_id]
        lateral_vel = traj['lateral_velocity']
        depth_vel = traj['depth_velocity']
        
        threat = {
            'track_id': track_id,
            'type': None,
            'level': 'none',
            'ttc': None,
            'lateral_velocity': lateral_vel,
            'depth': depth,
            'bbox': bbox,
            'lane_position': lane_pos,
            'message': ''
        }
        
        # ✅ Distance-based threat levels
        close_range = 15.0  # meters - high priority
        medium_range = 25.0  # meters - medium priority
        far_range = 40.0  # meters - low priority
        
        # 1. LATERAL COLLISION - Only for close/medium range vehicles
        if lane_pos in ['left_edge', 'right_edge'] and depth < medium_range:
            left_bound, right_bound = self.ego_lane_bounds
            
            # Vehicle on left edge moving RIGHT toward ego lane
            if lane_pos == 'left_edge' and lateral_vel > 1.0:
                distance_to_ego = left_bound - x
                if distance_to_ego > 0:
                    ttc = distance_to_ego / (lateral_vel * fps) if lateral_vel > 0.5 else None
                    
                    # ✅ Distance-based TTC thresholds
                    if ttc and depth < close_range and ttc < 3.0:  # Closer = more sensitive
                        threat['type'] = 'lateral_left'
                        threat['ttc'] = ttc
                        threat['level'] = 'critical'
                        threat['message'] = f"⚠️ Vehicle cutting from LEFT! {depth:.1f}m, TTC: {ttc:.1f}s"
                    elif ttc and depth < medium_range and ttc < 5.0:
                        threat['type'] = 'lateral_left' 
                        threat['ttc'] = ttc
                        threat['level'] = 'warning'
                        threat['message'] = f"⚠️ Vehicle merging from LEFT! {depth:.1f}m, TTC: {ttc:.1f}s"
            
            # Vehicle on right edge moving LEFT toward ego lane  
            elif lane_pos == 'right_edge' and lateral_vel < -1.0:
                distance_to_ego = x - right_bound
                if distance_to_ego > 0:
                    ttc = distance_to_ego / (abs(lateral_vel) * fps) if abs(lateral_vel) > 0.5 else None
                    
                    if ttc and depth < close_range and ttc < 3.0:
                        threat['type'] = 'lateral_right'
                        threat['ttc'] = ttc
                        threat['level'] = 'critical'
                        threat['message'] = f"⚠️ Vehicle cutting from RIGHT! {depth:.1f}m, TTC: {ttc:.1f}s"
                    elif ttc and depth < medium_range and ttc < 5.0:
                        threat['type'] = 'lateral_right'
                        threat['ttc'] = ttc
                        threat['level'] = 'warning'
                        threat['message'] = f"⚠️ Vehicle merging from RIGHT! {depth:.1f}m, TTC: {ttc:.1f}s"
        
        # 2. FRONTAL COLLISION - Only for close range vehicles in ego lane
        elif lane_pos == 'ego' and depth < close_range:
            if depth_vel < -0.2:  # Only if actively closing fast
                ttc = depth / (abs(depth_vel) * fps)
                if ttc < 4.0:  # Relaxed TTC for frontal
                    threat['type'] = 'frontal'
                    threat['ttc'] = ttc
                    threat['level'] = 'critical' if ttc < 2.0 else 'warning'
                    threat['message'] = f"⚠️ Closing fast! {depth:.1f}m, TTC: {ttc:.1f}s"
        
        # 3. BLIND SPOT - Only for very close vehicles
        elif lane_pos in ['left', 'right'] and depth < 8.0:  # Reduced threshold
            if abs(lateral_vel) < 2.0:  # Not actively moving laterally
                side = 'LEFT' if lane_pos == 'left' else 'RIGHT'
                threat['type'] = 'blind_spot'
                threat['level'] = 'caution'
                threat['message'] = f"Vehicle in {side} blind spot ({depth:.1f}m)"
        
        # Return threat if any detected
        if threat['level'] != 'none':
            return threat
        
        return None
    
    def _trigger_collision_alert(self, track_id, threat, current_time):
        """Trigger collision alert with cooldown"""
        alert_key = f"{track_id}_{threat['type']}"
        
        if alert_key not in self.last_alert_time or \
           current_time - self.last_alert_time[alert_key] > self.alert_cooldown:
            
            if self.alert_manager:
                self.alert_manager.trigger("collision", threat['message'], 
                                          object_id=track_id)
            else:
                print(f"[COLLISION ALERT] {threat['message']}")
            
            self.last_alert_time[alert_key] = current_time
    
    def _visualize_threats(self, frame, threats, tracked_boxes, identities):
        """Draw collision threat visualization"""
        h, w = frame.shape[:2]

        # Draw threats
        for threat in threats:
            track_id = threat['track_id']
            x1, y1, x2, y2 = threat['bbox']
            
            # Color based on threat level
            if threat['level'] == 'critical':
                color = (0, 0, 255)  # Red
                thickness = 4
            elif threat['level'] == 'high':
                color = (0, 165, 255)  # Orange
                thickness = 3
            elif threat['level'] == 'medium':
                color = (0, 255, 255)  # Yellow
                thickness = 2
            else:
                color = (0, 255, 0)  # Green
                thickness = 2
            
            # Draw bounding box
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, thickness)
            
            # Draw threat indicator
            if threat['level'] in ['critical', 'high']:
                # Pulsing warning box
                margin = 15
                cv2.rectangle(frame, 
                            (x1 - margin, y1 - margin), 
                            (x2 + margin, y2 + margin), 
                            color, 2)
            
            # Draw arrow showing direction of movement
            lateral_vel = threat['lateral_velocity']
            if abs(lateral_vel) > 1.0:
                center_x = (x1 + x2) // 2
                center_y = (y1 + y2) // 2
                arrow_len = int(abs(lateral_vel) * 10)
                end_x = center_x + (arrow_len if lateral_vel > 0 else -arrow_len)
                cv2.arrowedLine(frame, (center_x, center_y), (end_x, center_y),
                              color, 3, tipLength=0.3)
            
            # Draw threat label
            label_y = max(y1 - 35, 20)
            cv2.putText(frame, f"ID {track_id}: {threat['type']}", 
                       (x1, label_y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
            
            if threat['ttc']:
                cv2.putText(frame, f"TTC: {threat['ttc']:.1f}s", 
                           (x1, label_y + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
        
        # Draw collision warning panel if critical threats exist
        critical_threats = [t for t in threats if t['level'] == 'critical']
        if critical_threats:
            self._draw_collision_warning_panel(frame, critical_threats)
    
    def _draw_collision_warning_panel(self, frame, threats):
        """Draw prominent collision warning"""
        h, w = frame.shape[:2]
        
        panel_width = 400
        panel_height = 100 + len(threats) * 25
        panel_x = (w - panel_width) // 2
        panel_y = 50
        
        # Semi-transparent red background
        overlay = frame.copy()
        cv2.rectangle(overlay, (panel_x, panel_y),
                     (panel_x + panel_width, panel_y + panel_height),
                     (0, 0, 200), -1)
        cv2.addWeighted(overlay, 0.7, frame, 0.3, 0, frame)
        
        # Border
        cv2.rectangle(frame, (panel_x, panel_y),
                     (panel_x + panel_width, panel_y + panel_height),
                     (0, 0, 255), 3)
        
        # Title
        cv2.putText(frame, "⚠️ COLLISION WARNING ⚠️", 
                   (panel_x + 50, panel_y + 40),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)
        
        # List threats
        y_offset = panel_y + 70
        for threat in threats:
            text = f"• {threat['message']}"
            cv2.putText(frame, text, (panel_x + 20, y_offset),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            y_offset += 25
    
    def _log_collision_threat(self, frame_id, track_id, threat):
        """Log collision threat to CSV"""
        with open(self.log_file, 'a', newline='') as f:
            writer = csv.writer(f)
            writer.writerow([
                frame_id,
                time.strftime("%Y-%m-%d %H:%M:%S"),
                track_id,
                threat['type'],
                threat['level'],
                f"{threat['ttc']:.2f}" if threat['ttc'] else "N/A",
                f"{threat['lateral_velocity']:.2f}",
                f"{threat['depth']:.2f}",
                threat['message']
            ])
    
    def _cleanup_old_tracks(self, active_ids, current_time):
        """Remove tracking data for vehicles no longer visible"""
        inactive_ids = set(self.vehicle_trajectories.keys()) - active_ids
        for track_id in inactive_ids:
            # Only remove if not updated recently (5 seconds)
            if current_time - self.vehicle_trajectories[track_id]['last_update'] > 5.0:
                del self.vehicle_trajectories[track_id]

class Working3DCollisionDetection(EgoSpeedEstimator):
    """
    Lane-aware 3D Collision Detection with ego vehicle dynamics.
    Inherits from EgoSpeedEstimator for consistent speed estimation.
    """
    
    def __init__(self, alert_manager=None, log_file="3d_collision_log.csv",
                 ego_speed_estimator=None, bbox_3d_system=None,
                 camera_height=1.2, K=None, debug_mode=False,
                 lane_model='yolop'):
        # Initialize parent EgoSpeedEstimator
        super().__init__(camera_height=camera_height, K=K, debug_mode=debug_mode)
        # CLRerNet detects lane lines at mid-perspective, so its raw lane_width
        # understates the near-field drivable width.  Use a wider edge margin so
        # cut-in detection fires before the vehicle fully crosses the ego boundary.
        self._edge_factor = 1.0 if lane_model == 'clrernet' else 0.2
        
        self.alert_manager = alert_manager
        # Keep reference to external estimator if provided (for shared state)
        self.external_ego_estimator = ego_speed_estimator
        self.bbox_3d_system = bbox_3d_system
        
        # Initialize last_detected_objects as an empty list
        self.last_detected_objects = []
        
        # Try to load actual 3D detection models
        self.model_3d = self._initialize_3d_detector()
        
        # Dynamic collision parameters based on ego speed
        self.base_critical_distance = 10.0  # meters at low speed
        self.base_warning_distance = 20.0
        self.critical_ttc = 2.0
        self.warning_ttc = 4.0
        
        # Lane-aware parameters
        self.ego_lane_width = 3.5  # meters (standard lane)
        self.lane_change_detection_threshold = 0.15  # m/s lateral velocity (slow truck cut-ins)
        self.lane_merge_warning_distance = 15.0  # meters
        
        # 3D object tracking with lane information
        self.tracks_3d = {}
        self.track_id_counter = 0
        self.max_track_age = 30
        
        # Ego vehicle state - now managed by parent class
        # self.ego_speed_history is inherited from EgoSpeedEstimator
        self.ego_lane_bounds = None  # Will be set from lane detection
        
        # Alert management
        self.alert_cooldown = 1.5
        self.last_alert_time = {}
        
        # Initialize CSV log file immediately
        self.log_file = log_file
        self._initialize_csv()
        
        # Distance calibration
        self.depth_scale_factor = 1.0
        
    def _initialize_csv(self):
        """Initialize CSV log file with headers"""
        from pathlib import Path
        import csv
        
        log_path = Path(self.log_file)
        log_path.parent.mkdir(parents=True, exist_ok=True)
        
        if not log_path.exists():
            with open(log_path, 'w', newline='') as f:
                writer = csv.writer(f)
                writer.writerow([
                    "frame_id", "timestamp", "track_id", "threat_type",
                    "distance_m", "ttc_seconds", "threat_level",
                    "ego_speed_kmh", "relative_speed_kmh",
                    "position_x", "position_y", "position_z",
                    "velocity_x", "velocity_y", "velocity_z",
                    "lateral_velocity", "in_ego_lane", "lane_change_detected",
                    "message"
                ])
            print(f"✅ Created 3D collision log: {self.log_file}")
    
    def _initialize_3d_detector(self):
        """Initialize real 3D detection models"""
        print("✅ Using lane-aware geometric 3D estimation")
        return "geometric_lane_aware"
    
    def set_ego_lane_bounds(self, left_bound, right_bound):
        """
        Set ego lane boundaries from lane detection
        Args:
            left_bound: Left lane boundary in pixels
            right_bound: Right lane boundary in pixels
        """
        self.ego_lane_bounds = (left_bound, right_bound)

    def _is_inside_ego_volume(self, X, Z):
        """
        Physical ego vehicle exclusion zone (meters)
        """
        EGO_X_MIN, EGO_X_MAX = -1.2, 1.2   # vehicle width
        EGO_Z_MIN, EGO_Z_MAX = 0.0, 4.5    # hood + bumper

        return (
            EGO_X_MIN <= X <= EGO_X_MAX and
            EGO_Z_MIN <= Z <= EGO_Z_MAX
        )
    
    def _get_ego_speed(self, frame, depth_map, drivable_mask, fps):
        """
        Get ego vehicle speed using inherited EgoSpeedEstimator.
        If external estimator provided, delegate to it for shared history.
        
        Args:
            frame: Current video frame
            depth_map: Depth estimation map
            drivable_mask: Drivable area mask from YOLOP
            fps: Frame rate
            
        Returns:
            speed_kmh: Ego vehicle speed in km/h
        """
        # Prefer external estimator if provided (maintains shared state with CarFollowingSystem)
        if self.external_ego_estimator is not None:
            speed = self.external_ego_estimator.estimate_speed(
                frame, depth_map, drivable_mask, fps
            )
            if speed > 0:
                # Sync history with external estimator
                self.ego_speed_history = self.external_ego_estimator.speed_history
                return speed
        
        # Otherwise use inherited method
        speed = self.estimate_speed(frame, depth_map, drivable_mask, fps)
        
        # Sync with external if exists (bidirectional update)
        if self.external_ego_estimator is not None and speed > 0:
            self.external_ego_estimator.speed_history = self.speed_history
        
        return speed if speed > 0 else self._get_fallback_speed()

    def _get_fallback_speed(self):
        """Get fallback speed from history or default."""
        if len(self.speed_history) > 5:  # Use correct attribute name
            return np.mean(list(self.speed_history)[-10:])
        return 30.0  # Conservative default
    
    def _calculate_dynamic_thresholds(self, ego_speed_kmh):
        """
        Calculate dynamic collision thresholds based on ego speed
        Higher speeds require larger safety distances
        """
        # Convert to m/s
        ego_speed_ms = ego_speed_kmh / 3.6
        
        # Reaction time distance (assuming 2 seconds reaction time)
        reaction_distance = ego_speed_ms * 2.0
        
        # Braking distance (simplified: v²/2a, assuming a=6 m/s²)
        braking_distance = (ego_speed_ms ** 2) / 12.0
        
        # Total stopping distance
        stopping_distance = reaction_distance + braking_distance
        
        # Critical distance: 50% of stopping distance
        critical_distance = max(self.base_critical_distance, stopping_distance * 0.5)
        
        # Warning distance: 100% of stopping distance
        warning_distance = max(self.base_warning_distance, stopping_distance)
        
        return critical_distance, warning_distance
    
    def _pixel_to_world_x(self, pixel_x, depth, intrinsics):
        """Convert pixel X coordinate to world X coordinate"""
        cx = intrinsics[0, 2]
        fx = intrinsics[0, 0]
        return (pixel_x - cx) * depth / fx
    
    def _classify_lane_position(self, world_x, pixel_x, frame_width):
        """
        Classify which lane the vehicle is in.
        Returns: 'ego', 'left', 'right', 'left_edge', 'right_edge', 'unknown'

        Uses world (metric) coordinates exclusively.  Pixel-based bounds from
        CLRerNet represent the projected lane at a mid-range reference distance;
        applying them to vehicles at other depths misclassifies them — e.g. a
        truck at 14 m with pixel_x inside the nominal 185–439 band can have
        |world_x| > 3 m (firmly in an adjacent lane).  World coordinates are
        depth-corrected and physically meaningful regardless of range.

        Edge zones (right_edge / left_edge) extend one full lane width outward
        from the ego boundary for early cut-in detection.
        """
        half = self.ego_lane_width / 2       # half ego lane width  (default 1.75 m)
        edge = self.ego_lane_width           # one full lane as the edge zone  (3.5 m)

        if abs(world_x) <= half:
            return 'ego'
        elif half < world_x <= half + edge:
            return 'right_edge'
        elif -(half + edge) <= world_x < -half:
            return 'left_edge'
        elif world_x > half + edge:
            return 'right'
        else:                                # world_x < -(half + edge)
            return 'left'
    
    def _detect_lane_change(self, track):
        """
        Detect if a vehicle is performing a lane change
        Returns: (is_changing, direction, lateral_velocity)
        """
        if len(track['positions']) < 10:
            return False, None, 0.0
        
        # Calculate lateral velocity (X direction)
        recent_positions = track['positions'][-10:]
        x_positions = [pos[0] for pos in recent_positions]
        
        # Linear regression to get lateral velocity trend
        t = np.arange(len(x_positions))
        if len(t) > 1 and np.std(x_positions) > 0.1:
            slope, _ = np.polyfit(t, x_positions, 1)
            lateral_velocity = slope * 15  # Scale to m/s (video is 15 FPS)
            
            # Detect lane change
            if abs(lateral_velocity) > self.lane_change_detection_threshold:
                direction = 'right' if lateral_velocity > 0 else 'left'
                return True, direction, lateral_velocity
        
        return False, None, 0.0
    
    def _get_robust_depth(self, depth_map, x1, y1, x2, y2, category=None):
        """
        ✅ IMPROVED: Use same method as car following for consistency
        """
        h, w = depth_map.shape
        
        bottom_center_x = (x1 + x2) // 2
        bottom_center_y = y2
        bbox_width = x2 - x1
        bbox_height = y2 - y1
        
        # ✅ Adaptive sample size based on bbox (like car following)
        sample_width = min(40, bbox_width // 2)
        sample_height = min(20, bbox_height // 4)
        
        # Sample bottom-center region (ground contact)
        y_start = max(0, bottom_center_y - sample_height)
        y_end = min(h, bottom_center_y + 3)  # ✅ Small region near ground
        x_start = max(0, bottom_center_x - sample_width)
        x_end = min(w, bottom_center_x + sample_width)
        
        depth_patch = depth_map[y_start:y_end, x_start:x_end]
        
        # Additional sample points for robustness
        sample_points = []
        for dy in [-5, 0]:
            for dx in [-10, 0, 10]:
                sy = max(0, min(h - 1, bottom_center_y + dy))
                sx = max(0, min(w - 1, bottom_center_x + dx))
                if 0 <= sy < h and 0 <= sx < w:
                    sample_points.append(depth_map[sy, sx])
        
        # Combine samples
        if depth_patch.size > 0:
            all_samples = np.concatenate([depth_patch.flatten(), sample_points])
        else:
            all_samples = np.array(sample_points)
        
        # Filter valid depths
        valid_depths = all_samples[(all_samples > 0.5) & (all_samples < 100)]
        
        if len(valid_depths) < 5:  # ✅ Require at least 5 samples (like car following)
            return None, 0.0
        
        # ✅ Use MEDIAN like car following (not percentile)
        depth_estimate = float(np.median(valid_depths))
        
        # Calculate confidence
        std_depth = float(np.std(valid_depths))
        confidence = 1.0 / (1.0 + std_depth * 2.0)  # ✅ Same formula as car following
        confidence = np.clip(confidence, 0.0, 1.0)
        
        return depth_estimate, confidence
    
    def detect_3d_objects_actual(self, image, bboxes_2d, categories, depth_map, intrinsics):
        """
        ✅ IMPROVED: Use depth_correction for calibration consistency
        """
        objects_3d = []
        
        # Enhanced vehicle dimensions (width, height, length)
        vehicle_dims = {
            0: [0.6, 1.7, 0.6],
            2: [1.8, 1.5, 4.5],
            3: [0.8, 1.3, 2.2],
            5: [2.5, 3.2, 12.0],
            7: [2.4, 3.0, 8.0],
        }
        
        fx, fy = intrinsics[0, 0], intrinsics[1, 1]
        cx, cy = intrinsics[0, 2], intrinsics[1, 2]
        h, w = depth_map.shape
        
        for i, (bbox, category) in enumerate(zip(bboxes_2d, categories)):
            if category not in vehicle_dims:
                continue
                
            x1, y1, x2, y2 = map(int, bbox)
            bbox_width = x2 - x1
            bbox_height = y2 - y1
            
            if bbox_width <= 0 or bbox_height <= 0:
                continue
            
            # Get pixel position
            pixel_x = (x1 + x2) // 2
            pixel_y = y2
            
            # ✅ Method 1: Use improved depth sampling (matching car following)
            raw_depth, depth_confidence = self._get_robust_depth(
                depth_map, x1, y1, x2, y2, category
            )
            
            if raw_depth is None:
                continue
            
            # ✅ Method 2: Apply SAME depth_correction as car following
            if self.bbox_3d_system:
                # Use the exact same correction function
                corrected_depth = depth_correction(
                    (x1, y1, x2, y2),
                    category,
                    raw_depth,
                    intrinsics,
                    label=None,
                    fx_override=True  # ✅ Same as car following
                )
            else:
                # Fallback: basic sanity bounds
                corrected_depth = np.clip(raw_depth, 2.0, 80.0)
            
            # ✅ Method 3: Size-based validation (for confidence only)
            expected_dims = vehicle_dims[category]
            size_based_depth = self._estimate_depth_from_size(
                bbox_width, bbox_height,
                expected_dims[0], expected_dims[1],
                fx, fy
            )
            
            # ✅ Validate consistency between methods
            if size_based_depth:
                depth_diff = abs(corrected_depth - size_based_depth)
                if depth_diff < 10:
                    # Good agreement - high confidence
                    confidence = min(0.9, depth_confidence * 1.2)
                elif depth_diff < 20:
                    # Moderate agreement
                    confidence = depth_confidence * 0.8
                else:
                    # Poor agreement - low confidence
                    confidence = depth_confidence * 0.5
            else:
                confidence = depth_confidence
            
            # Use corrected depth (not raw)
            final_depth = corrected_depth
            
            # Convert to 3D coordinates
            Z = final_depth
            X = self._pixel_to_world_x(pixel_x, Z, intrinsics)
            Y = (pixel_y - cy) * Z / fy

            # 🚨 EGO VEHICLE REJECTION
            if self._is_inside_ego_volume(X, Z):
                continue
            
            # Classify lane position
            lane_position = self._classify_lane_position(X, pixel_x, w)

            # Estimate orientation
            orientation = self._estimate_orientation(bbox, X, Z)
            
            objects_3d.append({
                'position': np.array([X, Y, Z]),
                'dimensions': np.array(expected_dims),
                'orientation': orientation,
                'confidence': confidence,
                'class_id': category,
                'bbox_2d': bbox,
                'distance': Z,  # ✅ Using corrected depth
                'lane_position': lane_position,
                'pixel_x': pixel_x,
                'pixel_y': pixel_y,
                'raw_depth': raw_depth,  # Store for debugging
                'corrected_depth': corrected_depth
            })
        
        return objects_3d
    
    def _estimate_depth_from_size(self, bbox_width, bbox_height, expected_width, expected_height, fx, fy):
        """
        ✅ Same as before but with better validation
        """
        if bbox_width <= 0 or bbox_height <= 0:
            return None
        
        # Estimate from both dimensions
        depth_from_width = (fx * expected_width) / bbox_width
        depth_from_height = (fy * expected_height) / bbox_height
        
        # Check if estimates are reasonable and consistent
        if abs(depth_from_width - depth_from_height) > 20:
            # Large disagreement - use more reliable width estimate
            return depth_from_width
        
        # Weighted average (width typically more reliable)
        depth_estimate = 0.65 * depth_from_width + 0.35 * depth_from_height
        
        # Sanity check
        if not (1.0 < depth_estimate < 100.0):
            return None
        
        return depth_estimate
    
    def _estimate_orientation(self, bbox, world_x, world_z):
        """Estimate vehicle orientation"""
        x1, y1, x2, y2 = bbox
        
        if abs(world_x) < 2.0:
            return 0.0
        elif world_x < 0:
            return np.clip(world_x / 10.0, -0.5, 0)
        else:
            return np.clip(world_x / 10.0, 0, 0.5)
    
    def update_3d_tracking(self, objects_3d, frame_id):
        """
        3D tracking keyed on DeepSORT track_id.
        Using DeepSORT IDs directly avoids the proximity mis-association that
        reset position history and prevented lane-change detection on vehicles
        like a truck cutting in whose internal track kept restarting.
        """
        # Age all existing tracks; prune stale ones
        for track in self.tracks_3d.values():
            track['age'] += 1
        tracks_to_remove = [tid for tid, t in self.tracks_3d.items()
                            if t['age'] > self.max_track_age]
        for tid in tracks_to_remove:
            del self.tracks_3d[tid]

        for obj in objects_3d:
            tid = obj.get('track_id')
            if tid is None:
                continue

            if tid in self.tracks_3d:
                track = self.tracks_3d[tid]
                track['positions'].append(obj['position'])
                if len(track['positions']) > 30:
                    track['positions'].pop(0)
                track['lane_position'] = obj['lane_position']
                track['lane_history'].append(obj['lane_position'])
                track['pixel_x']       = obj['pixel_x']
                track['age']           = 0
                track['last_seen']     = frame_id
                track['confidence']    = obj['confidence']
                if len(track['positions']) >= 2:
                    track['velocity'] = (
                        (track['positions'][-1] - track['positions'][-2]) * 15  # 15 fps
                    )
            else:
                self.tracks_3d[tid] = {
                    'positions':   [obj['position']],
                    'dimensions':  obj['dimensions'],
                    'class_id':    obj['class_id'],
                    'lane_position': obj['lane_position'],
                    'lane_history': deque([obj['lane_position']], maxlen=3),
                    'pixel_x':     obj['pixel_x'],
                    'age':         0,
                    'last_seen':   frame_id,
                    'created_at':  frame_id,
                    'confidence':  obj['confidence'],
                    'velocity':    np.zeros(3),
                }

        return self.tracks_3d
    
    def predict_3d_collisions(self, tracks_3d, ego_speed_kmh, ego_velocity=0.0):
        """
        Lane-aware collision prediction with ego speed consideration
        """
        threats = []
        
        # Calculate dynamic thresholds based on ego speed
        critical_distance, warning_distance = self._calculate_dynamic_thresholds(ego_speed_kmh)
        
        for track_id, track in tracks_3d.items():
            if len(track['positions']) < 3:
                continue
            # Skip tracks not seen in the last 2 frames — avoids firing threats
            # from stale Kalman-predicted positions when DeepSORT loses a vehicle.
            if track.get('age', 0) > 2:
                continue

            current_pos = track['positions'][-1]
            # XZ ground-plane distance: index 0=X (lateral), index 2=Z (forward).
            # current_pos[:2] was a bug — that gives [X, Y] (lateral+height), not XZ.
            distance = float(np.sqrt(current_pos[0]**2 + current_pos[2]**2))
            lane_position = track.get('lane_position', 'unknown')
            
            # Filter by distance
            MIN_VALID_DISTANCE = 4.5  # DA3-safe (ego hood ends ~4m)
            if distance > 35.0 or distance < MIN_VALID_DISTANCE:
                continue
            
            # Calculate velocity
            velocity = track.get('velocity', np.zeros(3))
            if len(track['positions']) >= 5:
                current_pos_full = track['positions'][-1]
                prev_pos = track['positions'][-5]
                velocity = (current_pos_full - prev_pos) * 6
            
            # Detect lane change
            is_changing_lane, lane_change_dir, lateral_velocity = self._detect_lane_change(track)

            # **SCENARIO 1: Vehicle in ego lane**
            if lane_position == 'ego':
                # Require at least 2 consecutive ego-lane readings to suppress
                # single-frame bbox jitter from adjacent lanes (e.g. a vehicle
                # whose bounding box briefly clips the ±1.75 m ego boundary).
                lane_hist = track.get('lane_history', deque([lane_position], maxlen=3))
                hist_list = list(lane_hist)
                if len(hist_list) < 2 or hist_list[-1] != 'ego' or hist_list[-2] != 'ego':
                    continue

                # Calculate closing speed
                relative_speed_z = -velocity[2]  # Negative means approaching
                
                if relative_speed_z > 0.5:  # Approaching
                    ttc = distance / relative_speed_z
                    
                    if distance < critical_distance or ttc < self.critical_ttc:
                        threat = self._create_threat(
                            track_id, track, current_pos, distance, ttc,
                            velocity, lateral_velocity, 'frontal',
                            'critical', ego_speed_kmh, lane_position,
                            is_changing_lane
                        )
                        threats.append(threat)
                    
                    elif distance < warning_distance or ttc < self.warning_ttc:
                        threat = self._create_threat(
                            track_id, track, current_pos, distance, ttc,
                            velocity, lateral_velocity, 'frontal',
                            'warning', ego_speed_kmh, lane_position,
                            is_changing_lane
                        )
                        threats.append(threat)
            
            # **SCENARIO 2: Vehicle changing lanes INTO ego lane**
            elif lane_position in ['left_edge', 'right_edge'] and is_changing_lane:
                # Check if lane change is toward ego lane
                world_x = current_pos[0]

                moving_toward_ego = False
                if lane_position == 'left_edge' and lane_change_dir == 'right':
                    moving_toward_ego = True
                elif lane_position == 'right_edge' and lane_change_dir == 'left':
                    moving_toward_ego = True

                if moving_toward_ego and distance < self.lane_merge_warning_distance:
                    # FIX 1: lateral distance to the ego lane BOUNDARY, not to
                    # camera centre.  The old abs(world_x) over-stated the
                    # remaining gap by ~half a lane width and inflated TTC 4×.
                    half_ego = self.ego_lane_width / 2
                    lateral_distance = max(abs(world_x) - half_ego, 0.1)

                    if abs(lateral_velocity) > 0.05:
                        time_to_merge = lateral_distance / abs(lateral_velocity)

                        # FIX 2: Forward-gap projection at merge completion.
                        # If the vehicle will be safely ahead of ego by the time
                        # it finishes the lane change, suppress — it is merging
                        # in front, not cutting across the ego path.
                        #   velocity[2] > 0 → vehicle pulling away (gap grows)
                        #   velocity[2] < 0 → vehicle closing (gap shrinks)
                        forward_depth = current_pos[2]
                        forward_gap_at_merge = forward_depth + velocity[2] * time_to_merge
                        ego_speed_ms = max(ego_speed_kmh / 3.6, 0.5)
                        safe_gap = max(ego_speed_ms * 2.0, 5.0)  # 2-second rule, min 5 m
                        if forward_gap_at_merge > safe_gap:
                            continue  # merging safely ahead — no conflict

                        # Forward closing speed for reported TTC
                        relative_speed_z = -velocity[2]
                        if relative_speed_z > 0:
                            ttc = min(distance / relative_speed_z, time_to_merge)
                        else:
                            ttc = time_to_merge

                        if distance < critical_distance or time_to_merge < 2.0:
                            threat = self._create_threat(
                                track_id, track, current_pos, distance, ttc,
                                velocity, lateral_velocity,
                                f'lateral_{lane_change_dir}',
                                'critical', ego_speed_kmh, lane_position,
                                is_changing_lane
                            )
                            threats.append(threat)

                        elif distance < warning_distance or time_to_merge < 4.0:
                            threat = self._create_threat(
                                track_id, track, current_pos, distance, ttc,
                                velocity, lateral_velocity,
                                f'lateral_{lane_change_dir}',
                                'warning', ego_speed_kmh, lane_position,
                                is_changing_lane
                            )
                            threats.append(threat)
            
            # **SCENARIO 3: Stationary/slow vehicle in ego lane**
            elif lane_position == 'ego' and abs(velocity[2]) < 2.0:  # Nearly stationary
                if distance < warning_distance:
                    # Ego vehicle approaching stationary object
                    ego_speed_ms = ego_speed_kmh / 3.6
                    if ego_speed_ms > 2.0:  # Only if ego is moving
                        ttc = distance / ego_speed_ms
                        
                        level = 'critical' if ttc < self.critical_ttc else 'warning'
                        threat = self._create_threat(
                            track_id, track, current_pos, distance, ttc,
                            velocity, 0.0, 'stationary_obstacle',
                            level, ego_speed_kmh, lane_position,
                            False
                        )
                        threats.append(threat)
            
            # **SCENARIO 4: Blind spot (very close in adjacent / edge zone)**
            elif lane_position in ['left', 'right', 'left_edge', 'right_edge'] and distance < 8.0:
                # Edge zone: warn up to 6.5m (truck may cut in); full adjacent: warn at <5m
                proximity_threshold = 6.5 if lane_position in ['left_edge', 'right_edge'] else 5.0
                if distance < proximity_threshold:
                    threat = self._create_threat(
                        track_id, track, current_pos, distance, None,
                        velocity, lateral_velocity, 'blind_spot',
                        'caution', ego_speed_kmh, lane_position,
                        is_changing_lane
                    )
                    threats.append(threat)
        
        return threats
    
    def _create_threat(self, track_id, track, position, distance, ttc,
                      velocity, lateral_velocity, threat_type, level,
                      ego_speed_kmh, lane_position, is_changing_lane):
        """Create standardized threat dictionary"""
        
        # Calculate relative speed
        relative_speed_kmh = -velocity[2] * 3.6  # Z-axis velocity to km/h
        
        # Generate message
        messages = {
            'frontal': f"⚠️ FRONTAL COLLISION: Vehicle ahead - {distance:.1f}m",
            'lateral_left': f"⚠️ VEHICLE CUTTING IN FROM LEFT - {distance:.1f}m",
            'lateral_right': f"⚠️ VEHICLE CUTTING IN FROM RIGHT - {distance:.1f}m",
            'stationary_obstacle': f"⚠️ STATIONARY OBSTACLE AHEAD - {distance:.1f}m",
            'blind_spot': f"⚠️ VEHICLE IN BLIND SPOT - {distance:.1f}m",
            'merge_zone': f"⚠️ VEHICLE IN MERGE ZONE RIGHT - {distance:.1f}m"
        }
        
        message = messages.get(threat_type, f"⚠️ COLLISION RISK - {distance:.1f}m")
        
        if ttc:
            message += f", TTC: {ttc:.1f}s"
        
        threat = {
            'track_id': track_id,
            'position': position,
            'distance': distance,
            'ttc': ttc,
            'velocity': velocity,
            'lateral_velocity': lateral_velocity,
            'level': level,
            'type': threat_type,
            'confidence': track.get('confidence', 0.5),
            'ego_speed': ego_speed_kmh,
            'relative_speed': relative_speed_kmh,
            'lane_position': lane_position,
            'lane_change_detected': is_changing_lane,
            'message': message
        }
        
        return threat
    
    def _log_threat_to_csv(self, threat, frame_id):
        """Log collision threat to CSV file"""
        import csv
        import time
        
        with open(self.log_file, 'a', newline='') as f:
            writer = csv.writer(f)
            pos = threat['position']
            vel = threat['velocity']
            writer.writerow([
                frame_id,
                time.strftime("%Y-%m-%d %H:%M:%S"),
                threat['track_id'],
                threat['type'],
                f"{threat['distance']:.2f}",
                f"{threat['ttc']:.2f}" if threat['ttc'] else "N/A",
                threat['level'],
                f"{threat['ego_speed']:.1f}",
                f"{threat['relative_speed']:.1f}",
                f"{pos[0]:.2f}",
                f"{pos[1]:.2f}",
                f"{pos[2]:.2f}",
                f"{vel[0]:.2f}",
                f"{vel[1]:.2f}",
                f"{vel[2]:.2f}",
                f"{threat['lateral_velocity']:.2f}",
                threat['lane_position'],
                threat['lane_change_detected'],
                threat['message']
            ])
    
    def _can_trigger_alert(self, threat_type, track_id):
        """Check if alert can be triggered (cooldown management)"""
        import time
        
        alert_key = f"{threat_type}_{track_id}"
        current_time = time.time()
        
        if alert_key not in self.last_alert_time or \
           current_time - self.last_alert_time[alert_key] > self.alert_cooldown:
            self.last_alert_time[alert_key] = current_time
            return True
        
        return False
    
    def visualize_3d_detections(self, frame, objects_3d, threats):
        """
        Lane-aware visualization - ONLY show collision threats
        """
        # Only draw threats
        for threat in threats:
            threat_track_id = threat.get('track_id', -1)
            matching_obj = None
            
            for obj in objects_3d:
                if obj.get('track_id') == threat_track_id or \
                   abs(obj['distance'] - threat['distance']) < 1.0:
                    matching_obj = obj
                    break
            
            if matching_obj is None:
                continue
            
            x1, y1, x2, y2 = matching_obj['bbox_2d']
            distance = threat['distance']
            ttc = threat['ttc']
            threat_type = threat['type']
            lane_position = threat['lane_position']
            
            # Color based on threat level
            color_map = {
                'critical': (0, 0, 255),    # Red
                'warning': (0, 165, 255),   # Orange
                'caution': (0, 255, 255)    # Yellow
            }
            color = color_map.get(threat['level'], (0, 0, 255))
            thickness = 4 if threat['level'] == 'critical' else 3
            
            # Draw bounding box
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, thickness)
            
            # Draw warning indicator for critical threats
            if threat['level'] == 'critical':
                margin = 20
                cv2.rectangle(frame, 
                            (x1 - margin, y1 - margin), 
                            (x2 + margin, y2 + margin), 
                            color, 2)

            # Draw threat label with type-specific icons
            label_y = max(y1 - 50, 20)
            
            # Threat type icons and labels
            type_labels = {
                'frontal': '⚠️ FRONTAL',
                'lateral_left': '⬅️ CUTTING LEFT',
                'lateral_right': '➡️ CUTTING RIGHT',
                'stationary_obstacle': '🛑 OBSTACLE',
                'blind_spot': '👁️ BLIND SPOT'
            }
            
            threat_label = type_labels.get(threat_type, '⚠️ COLLISION')
            
            # Draw label background
            (label_width, label_height), _ = cv2.getTextSize(
                threat_label, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2
            )
            cv2.rectangle(frame, (x1, label_y - label_height - 5), 
                         (x1 + label_width + 10, label_y + 5), color, -1)
            
            cv2.putText(frame, threat_label, 
                       (x1 + 5, label_y), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            
            # Draw distance and TTC info
            info_y = label_y + 25
            if ttc:
                info_text = f"Dist: {distance:.1f}m | TTC: {ttc:.1f}s"
            else:
                info_text = f"Distance: {distance:.1f}m"
            
            cv2.putText(frame, info_text, 
                       (x1, info_y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
            
            # Draw lane position indicator
            lane_y = info_y + 20
            lane_text = f"Lane: {lane_position.upper()}"
            if threat['lane_change_detected']:
                lane_text += " (CHANGING)"
            
            cv2.putText(frame, lane_text, 
                       (x1, lane_y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            
            # Draw velocity arrow for lateral threats
            if threat_type.startswith('lateral'):
                center_x = (x1 + x2) // 2
                center_y = (y1 + y2) // 2
                arrow_len = 50
                
                if threat_type == 'lateral_left':
                    end_x = center_x + arrow_len
                else:
                    end_x = center_x - arrow_len
                
                cv2.arrowedLine(frame, (center_x, center_y), (end_x, center_y),
                              color, 3, tipLength=0.4)

    def update(self, frame, bboxes_2d, categories, identities, depth_map,
               intrinsics, ego_lane_bounds=None, drivable_mask=None,
               fps=30, frame_id=None, ego_speed_override=None):
        """
        Main lane-aware 3D collision detection update
        
        Args:
            frame: Current video frame
            bboxes_2d: Detected bounding boxes
            categories: Object categories
            identities: Tracking IDs
            depth_map: Depth estimation map
            intrinsics: Camera intrinsics matrix
            ego_lane_bounds: (left_pixel, right_pixel) from lane detection
            drivable_mask: Drivable area mask from YOLOP
            fps: Frame rate
            frame_id: Current frame number
        
        Returns:
            threats: List of collision threats
        """
        if frame_id is None:
            frame_id = int(time.time() * 1000)
        
        # Update ego lane bounds if provided
        if ego_lane_bounds:
            self.set_ego_lane_bounds(ego_lane_bounds[0], ego_lane_bounds[1])
        
        # Get ego vehicle speed (use override from CarFollowingSystem when available)
        if ego_speed_override is not None and ego_speed_override > 0:
            ego_speed_kmh = ego_speed_override
        else:
            ego_speed_kmh = self._get_ego_speed(frame, depth_map, drivable_mask, fps)
        
        # Detect 3D objects with lane awareness
        objects_3d = self.detect_3d_objects_actual(frame, bboxes_2d, categories, depth_map, intrinsics)
        
        # Add track IDs to objects
        for obj, track_id in zip(objects_3d, identities if identities is not None else range(len(objects_3d))):
            obj['track_id'] = track_id
        
        # Update 3D tracking with lane information
        tracks_3d = self.update_3d_tracking(objects_3d, frame_id)
        
        # Predict collisions with lane awareness and ego speed
        threats = self.predict_3d_collisions(tracks_3d, ego_speed_kmh)
        
        # Filter and log threats
        for threat in threats:
            # Log to CSV
            self._log_threat_to_csv(threat, frame_id)
            
            # Trigger alert if cooldown passed
            if self._can_trigger_alert(threat['type'], threat['track_id']):
                if self.alert_manager:
                    self.alert_manager.trigger("3d_collision", threat['message'], 
                                              object_id=threat['track_id'])
                else:
                    print(f"[3D COLLISION] {threat['message']}")
        
        # Visualize only actual threats
        self.visualize_3d_detections(frame, objects_3d, threats)
        
        # Draw summary panel if threats exist
        if threats:
            self._draw_threat_summary_panel(frame, threats, ego_speed_kmh)
        
        # ✅ Return both threats and objects for debugging
        return threats, objects_3d
    
    def _draw_threat_summary_panel(self, frame, threats, ego_speed_kmh):
        """
        Draw a summary panel showing current threats
        """
        h, w = frame.shape[:2]
        
        # Count threats by level
        critical_count = sum(1 for t in threats if t['level'] == 'critical')
        warning_count = sum(1 for t in threats if t['level'] == 'warning')
        
        if critical_count == 0 and warning_count == 0:
            return
        
        # Panel dimensions
        panel_width = 350
        panel_height = 120 + min(len(threats), 3) * 25
        panel_x = w - panel_width - 10
        panel_y = 10
        
        # Semi-transparent background
        overlay = frame.copy()
        bg_color = (0, 0, 100) if critical_count > 0 else (0, 50, 100)
        cv2.rectangle(overlay, (panel_x, panel_y), 
                     (panel_x + panel_width, panel_y + panel_height), 
                     bg_color, -1)
        cv2.addWeighted(overlay, 0.7, frame, 0.3, 0, frame)
        
        # Border
        border_color = (0, 0, 255) if critical_count > 0 else (0, 165, 255)
        cv2.rectangle(frame, (panel_x, panel_y), 
                     (panel_x + panel_width, panel_y + panel_height), 
                     border_color, 3)
        
        # Title
        title = "⚠️ COLLISION THREATS ⚠️" if critical_count > 0 else "⚠️ COLLISION WARNINGS"
        cv2.putText(frame, title, (panel_x + 10, panel_y + 30),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        
        # Threat counts
        y_offset = panel_y + 60
        if critical_count > 0:
            cv2.putText(frame, f"Critical: {critical_count}", 
                       (panel_x + 10, y_offset),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
            y_offset += 25
        
        if warning_count > 0:
            cv2.putText(frame, f"Warnings: {warning_count}", 
                       (panel_x + 10, y_offset),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 165, 255), 2)
            y_offset += 25
        
        # Ego speed
        cv2.putText(frame, f"Ego Speed: {ego_speed_kmh:.0f} km/h", 
                   (panel_x + 10, y_offset),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        y_offset += 25
        
        # List closest threats (max 3)
        cv2.putText(frame, "Closest Threats:", 
                   (panel_x + 10, y_offset),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
        y_offset += 20
        
        # Sort by distance
        sorted_threats = sorted(threats, key=lambda t: t['distance'])[:3]
        
        for i, threat in enumerate(sorted_threats):
            threat_color = (0, 0, 255) if threat['level'] == 'critical' else (0, 165, 255)
            
            # Compact threat info
            type_short = {
                'frontal': 'FRONT',
                'lateral_left': 'L-MERGE',
                'lateral_right': 'R-MERGE',
                'stationary_obstacle': 'OBSTACLE',
                'blind_spot': 'BLIND'
            }
            
            threat_text = f"{i+1}. {type_short.get(threat['type'], 'OTHER')}: {threat['distance']:.1f}m"
            if threat['ttc']:
                threat_text += f" ({threat['ttc']:.1f}s)"
            
            cv2.putText(frame, threat_text, 
                       (panel_x + 15, y_offset),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.45, threat_color, 1)
            y_offset += 22

def initialize_deepsort():
    # Create the Deep SORT configuration object and load settings from the YAML file
    cfg_deep = get_config()
    cfg_deep.merge_from_file("deep_sort_pytorch/configs/deep_sort.yaml")

    # Initialize the DeepSort tracker
    deepsort = DeepSort(cfg_deep.DEEPSORT.REID_CKPT,
                        max_dist=cfg_deep.DEEPSORT.MAX_DIST,
                        min_confidence=cfg_deep.DEEPSORT.MIN_CONFIDENCE,
                        nms_max_overlap=cfg_deep.DEEPSORT.NMS_MAX_OVERLAP,
                        max_iou_distance=cfg_deep.DEEPSORT.MAX_IOU_DISTANCE,
                        max_age=cfg_deep.DEEPSORT.MAX_AGE, n_init=cfg_deep.DEEPSORT.N_INIT,
                        nn_budget=cfg_deep.DEEPSORT.NN_BUDGET,
                        use_cuda=True
        )

    return deepsort

deepsort = initialize_deepsort()
data_deque = {}
speed_data = {}
distance_data = {}
frame_times = {}

def classNames():
    cocoClassNames = ["person", "bicycle", "car", "motorbike", "aeroplane", "bus", "train", "truck", "boat",
                  "traffic light", "fire hydrant", "stop sign", "parking meter", "bench", "bird", "cat",
                  "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe", "backpack", "umbrella",
                  "handbag", "tie", "suitcase", "frisbee", "skis", "snowboard", "sports ball", "kite", "baseball bat",
                  "baseball glove", "skateboard", "surfboard", "tennis racket", "bottle", "wine glass", "cup",
                  "fork", "knife", "spoon", "bowl", "banana", "apple", "sandwich", "orange", "broccoli",
                  "carrot", "hot dog", "pizza", "donut", "cake", "chair", "sofa", "pottedplant", "bed",
                  "diningtable", "toilet", "tvmonitor", "laptop", "mouse", "remote", "keyboard", "cell phone",
                  "microwave", "oven", "toaster", "sink", "refrigerator", "book", "clock", "vase", "scissors",
                  "teddy bear", "hair drier", "toothbrush"
                  ]
    return cocoClassNames

className = classNames()

def colorLabels(classid):
    if classid == 0: #person
        color = (85, 45, 255)
    elif classid == 2: #car
        color = (222, 82, 175)
    elif classid == 3: #Motorbike
        color = (0, 204, 255)
    elif classid == 5: #Bus
        color = (0,149,255)
    else:
        color = (200, 100,0)
    return tuple(color)

previous_depths = {}
_spd_depth_ema   = {}   # track_id -> EMA-smoothed depth
_spd_depth_hist  = {}   # track_id -> deque of smoothed depths
_spd_bbox_hist   = {}   # track_id -> deque of (cx, cy) pixel centroids

def calculate_speed_from_depth(track_id, current_depth, fps, bbox=None):
    """
    Estimate vehicle speed from depth change over time.
    Uses EMA smoothing + depth-variance and pixel-motion stationary clamps
    to suppress false high-speed readings on slow/stationary vehicles.
    """
    EMA_ALPHA          = 0.35   # smoothing weight for new depth sample
    HISTORY_LEN        = 10     # frames of history for regression
    MIN_HISTORY        = 4      # frames needed before emitting a reading
    STATIONARY_VAR     = 0.08   # m² — depth variance below this → stationary
    PIXEL_MOTION_CLAMP = 4.0    # px RMS — centroid motion below this → stationary
    MAX_SPEED          = 150.0  # km/h — hard cap

    # ── EMA smooth incoming depth ────────────────────────────────────────────
    if track_id not in _spd_depth_ema:
        _spd_depth_ema[track_id] = current_depth
    else:
        _spd_depth_ema[track_id] = (EMA_ALPHA * current_depth +
                                    (1 - EMA_ALPHA) * _spd_depth_ema[track_id])
    smoothed = _spd_depth_ema[track_id]

    if track_id not in _spd_depth_hist:
        _spd_depth_hist[track_id] = deque(maxlen=HISTORY_LEN)
    _spd_depth_hist[track_id].append(smoothed)

    # ── Update bbox centroid history ─────────────────────────────────────────
    if bbox is not None:
        x1, y1, x2, y2 = bbox
        cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
        if track_id not in _spd_bbox_hist:
            _spd_bbox_hist[track_id] = deque(maxlen=HISTORY_LEN)
        _spd_bbox_hist[track_id].append((cx, cy))

    hist = _spd_depth_hist[track_id]
    if len(hist) < MIN_HISTORY:
        return 0.0

    depths = np.array(hist)

    # ── Depth-variance stationary clamp ─────────────────────────────────────
    if np.var(depths) < STATIONARY_VAR:
        return 0.0

    # ── Pixel-motion stationary clamp ────────────────────────────────────────
    if track_id in _spd_bbox_hist and len(_spd_bbox_hist[track_id]) >= 3:
        pts = list(_spd_bbox_hist[track_id])
        xs = np.array([p[0] for p in pts])
        ys = np.array([p[1] for p in pts])
        if np.sqrt(np.var(xs) + np.var(ys)) < PIXEL_MOTION_CLAMP:
            return 0.0

    # ── Linear regression over smoothed depth history ────────────────────────
    times = np.arange(len(depths)) / fps
    slope, _ = np.polyfit(times, depths, 1)
    speed_kmh = abs(slope) * 3.6

    return min(speed_kmh, MAX_SPEED)

def get_depth_correction_function(bbox_3d_system):
    """
    Wrapper to use depth correction from bbox_3d system
    """
    def depth_correction_wrapper(bbox, class_id, raw_depth, K, fx_override=True, label=None):
        return depth_correction(bbox, class_id, raw_depth, K, label, fx_override)
    
    return depth_correction_wrapper

def calculate_safe_distance(speed_kmh):
    """
    Calculate safe following distance based on speed
    Formula: Safe distance = (speed in km/h / 10) * 3 + 3 meters
    """
    if speed_kmh < 10:
        return 10  # Minimum safe distance
    return (speed_kmh / 10) * 3 + 3

def get_distance_color(actual_distance, safe_distance):
    """
    Get color based on safe distance comparison
    Green: Safe, Yellow: Caution, Red: Dangerous
    """
    ratio = actual_distance / safe_distance if safe_distance > 0 else 1
    
    if ratio >= 1.2:  # 20% more than safe distance
        return (0, 255, 0)  # Green - Safe
    elif ratio >= 0.8:  # 80% of safe distance
        return (0, 255, 255)  # Yellow - Caution
    else:
        return (0, 0, 255)  # Red - Dangerous

def calculate_distance_between_vehicles(center1, center2, pixels_per_meter=20):
    """Calculate distance between two vehicles in meters"""
    distance_pixels = math.sqrt((center1[0] - center2[0])**2 + (center1[1] - center2[1])**2)
    return distance_pixels / pixels_per_meter

def is_vehicle(class_id):
    """Check if the detected object is a vehicle"""
    vehicle_classes = [2, 3, 5, 7]  # car, motorbike, bus, truck
    return class_id in vehicle_classes

def dynamic_calibrate_pixels_per_meter(detections, class_ids):
    """
    Calibrate pixels per meter using a car's bounding box width.
    """
    for det, cls in zip(detections, class_ids):
        if int(cls) == 2:  # class 2 = car
            x1, y1, x2, y2 = map(int, det)
            pixel_width = abs(x2 - x1)
            if pixel_width > 0:
                return pixel_width / 1.8  # assuming average car width is 1.8 meters
    return None  # fallback if no car is detected

def draw_statistics_panel(frame, stats):
    x, y, w, h = 10, 10, 280, 230  # Increased height for car following
    overlay = frame.copy()
    cv2.rectangle(overlay, (x, y), (x + w, y + h), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.4, frame, 0.6, 0, frame)

    # Text lines
    lines = [
        f"Cars: {stats.get('car', 0)}",
        f"Motorbikes: {stats.get('motorbike', 0)}",
        f"Trucks: {stats.get('truck', 0)}",
        f"Buses: {stats.get('bus', 0)}",
        f"Persons: {stats.get('person', 0)}",
        f"Alerts: {stats.get('alerts', 0)}"
    ]

    for i, line in enumerate(lines):
        cv2.putText(frame, line, (x + 10, y + 20 + i * 18),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

    # Lane state
    lane_state = stats.get('last_event', 'unknown')
    departed = stats.get('lane_departed', False)
    lateral_pos = stats.get('lane_dev', 0.0)
    
    if lane_state == "centered":
        color = (0, 255, 0)
        status = "✓ OK"
    elif lane_state.startswith("changing"):
        color = (255, 165, 0)
        status = "→ CHANGING"
    elif lane_state.startswith("departing"):
        color = (0, 0, 255)
        status = "⚠ DEPARTING"
    else:
        color = (0, 0, 255)
        status = "⚠ NO LANES"
    
    cv2.putText(frame, f"Lane: {status}", (x + 10, y + 120),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
    cv2.putText(frame, f"Position: {lateral_pos:+.2f}", (x + 10, y + 140),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    
    # ✅ ADD: Car following status
    car_following_risk = stats.get('car_following_risk', 'no_lead')
    if car_following_risk == "safe":
        cf_color = (0, 255, 0)
        cf_status = "✓ SAFE"
    elif car_following_risk == "caution":
        cf_color = (0, 255, 255)
        cf_status = "⚠ CAUTION"
    elif car_following_risk == "warning":
        cf_color = (0, 165, 255)
        cf_status = "⚠ WARNING"
    elif car_following_risk == "critical":
        cf_color = (0, 0, 255)
        cf_status = "⚠️ CRITICAL"
    else:
        cf_color = (128, 128, 128)
        cf_status = "NO LEAD"
    
    cv2.putText(frame, f"Following: {cf_status}", (x + 10, y + 170),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, cf_color, 2)
    
    # Lead vehicle distance if available
    lead_distance = stats.get('lead_distance', None)
    if lead_distance:
        cv2.putText(frame, f"Distance: {lead_distance:.1f}m", (x + 10, y + 195),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

import math

def draw_fake_3d_box_with_orientation(frame, x1, y1, x2, y2, direction=None, color=(255, 0, 0), scale=0.25):
    """
    Draws a fake 3D cuboid with tilt based on estimated vehicle direction.
    - direction: angle in radians (from atan2)
    - scale: depth shift scaling
    """
    box_width = x2 - x1
    box_height = y2 - y1

    # FRONT face (camera-facing)
    front_tl = (x1, y1)
    front_tr = (x2, y1)
    front_bl = (x1, y2)
    front_br = (x2, y2)

    # If direction is None, draw regular 3D box
    if direction is None:
        dx_left = int(box_width * scale)
        dx_right = int(box_width * scale * 0.6)
        dy = int(box_height * scale)

        direction = math.atan2(-dy, -(dx_left + dx_right) / 2)  # simulate back tilt

    # Project rear face based on heading direction
    depth = int(box_width * scale)
    dx = int(math.cos(direction) * depth)
    dy = int(math.sin(direction) * depth)

    # BACK face (shifted from front face)
    back_tl = (front_tl[0] - dx, front_tl[1] - dy)
    back_tr = (front_tr[0] - dx, front_tr[1] - dy)
    back_bl = (front_bl[0] - dx, front_bl[1] - dy)
    back_br = (front_br[0] - dx, front_br[1] - dy)

    # Draw edges
    cv2.line(frame, front_tl, front_tr, color, 1)
    cv2.line(frame, front_tr, front_br, color, 1)
    cv2.line(frame, front_br, front_bl, color, 1)
    cv2.line(frame, front_bl, front_tl, color, 1)

    cv2.line(frame, back_tl, back_tr, color, 1)
    cv2.line(frame, back_tr, back_br, color, 1)
    cv2.line(frame, back_br, back_bl, color, 1)
    cv2.line(frame, back_bl, back_tl, color, 1)

    cv2.line(frame, front_tl, back_tl, color, 1)
    cv2.line(frame, front_tr, back_tr, color, 1)
    cv2.line(frame, front_bl, back_bl, color, 1)
    cv2.line(frame, front_br, back_br, color, 1)

def draw_legend(frame):
    """Draw legend for distance color coding"""
    height, width = frame.shape[:2]
    
    # Legend position (top-right corner)
    legend_x = width - 200
    legend_y = 30
    
    # Draw legend background
    cv2.rectangle(frame, (legend_x - 10, legend_y - 25), (legend_x + 190, legend_y + 70), (0, 0, 0), -1)
    cv2.rectangle(frame, (legend_x - 10, legend_y - 25), (legend_x + 190, legend_y + 70), (255, 255, 255), 2)
    
    # Legend title
    cv2.putText(frame, "Distance Safety", (legend_x, legend_y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    
    # Legend items
    legend_items = [
        ("Safe", (0, 255, 0)),
        ("Caution", (0, 255, 255)),
        ("Dangerous", (0, 0, 255))
    ]
    
    for i, (text, color) in enumerate(legend_items):
        y_pos = legend_y + 20 + i * 15
        cv2.circle(frame, (legend_x + 10, y_pos), 5, color, -1)
        cv2.putText(frame, text, (legend_x + 25, y_pos + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)

def depth_correction(bbox, class_id, raw_depth, intrinsics, label=None, fx_override=True):
    """
    Stabilizes and bounds raw depth for 3D box projection.

    Args:
        bbox: (x1, y1, x2, y2)
        class_id: int
        raw_depth: float (meters)
        intrinsics: numpy array (3x3)
        label: optional class name (e.g., "car")
        fx_override: bool, whether to override unrealistic fx-derived depth

    Returns:
        corrected_depth: float
    """
    x1, _, x2, _ = bbox
    bbox_px_width = x2 - x1
    fx = intrinsics[0, 0]

    # Real object widths
    class_widths = {
        2: 1.8,  # car
        3: 0.8,  # motorbike
        5: 2.5,  # bus
        7: 2.4,  # truck
    }
    real_width = class_widths.get(class_id, 1.8)

    # Estimate fx from observed size and depth
    if raw_depth > 0.1:
        estimated_fx = (bbox_px_width * raw_depth) / real_width
    else:
        estimated_fx = fx  # fallback

    # Clamp raw depth by class
    class_bounds = {
        2: (3.0, 55.0),  # car
        3: (2.0, 40.0),  # motorbike
        5: (5.0, 70.0),  # bus
        7: (4.0, 65.0),  # truck
    }
    min_d, max_d = class_bounds.get(class_id, (2.0, 60.0))
    corrected_depth = np.clip(raw_depth, min_d, max_d)

    # Check for inconsistent fx
    if fx_override and estimated_fx > fx * 2:
        #print(f"⚠️ Depth too large for {label or class_id}: fx est = {estimated_fx:.1f}, shrinking depth {raw_depth:.1f}m → ", end="")
        corrected_depth *= 0.6  # Reduce depth to re-expand projected box
        #print(f"{corrected_depth:.1f}m")

    return corrected_depth

def get_bbox_lines(center, size, yaw, color=(255, 0, 0)):
    """
    Return 3D bounding box vertices and lines as point+edge format for .ply
    center: (x, y, z)
    size: (l, w, h)
    yaw: rotation around Z
    color: (r, g, b)
    """
    l, w, h = size
    x, y, z = center
    corners = np.array([
        [ l/2,  w/2, -h/2],
        [ l/2, -w/2, -h/2],
        [-l/2, -w/2, -h/2],
        [-l/2,  w/2, -h/2],
        [ l/2,  w/2,  h/2],
        [ l/2, -w/2,  h/2],
        [-l/2, -w/2,  h/2],
        [-l/2,  w/2,  h/2],
    ])
    # Rotation matrix
    R = np.array([
        [np.cos(yaw), -np.sin(yaw), 0],
        [np.sin(yaw),  np.cos(yaw), 0],
        [0, 0, 1]
    ])
    rotated = (R @ corners.T).T + np.array(center)

    lines = [
        (0, 1), (1, 2), (2, 3), (3, 0),  # bottom square
        (4, 5), (5, 6), (6, 7), (7, 4),  # top square
        (0, 4), (1, 5), (2, 6), (3, 7)   # vertical lines
    ]
    return rotated, lines, color

def export_pointcloud_with_3d_boxes(
        points_xyz, colors_rgb,
        box_list,
        filepath="output/pointcloud_with_boxes.ply"
    ):
        """
        points_xyz: N x 3 array of point cloud
        colors_rgb: N x 3 array of RGB values
        box_list: list of (center, size, yaw, color)
        """
        os.makedirs(os.path.dirname(filepath), exist_ok=True)

        verts = list(points_xyz)
        colors = list(colors_rgb)
        lines = []

        for box_id, (center, size, yaw, color) in enumerate(box_list):
            box_pts, box_lines, box_color = get_bbox_lines(center, size, yaw, color)
            idx_offset = len(verts)
            verts.extend(box_pts)
            colors.extend([box_color] * len(box_pts))
            lines.extend([(i0 + idx_offset, i1 + idx_offset) for i0, i1 in box_lines])

        with open(filepath, 'w') as f:
            f.write("ply\n")
            f.write("format ascii 1.0\n")
            f.write(f"element vertex {len(verts)}\n")
            f.write("property float x\nproperty float y\nproperty float z\n")
            f.write("property uchar red\nproperty uchar green\nproperty uchar blue\n")
            f.write(f"element edge {len(lines)}\n")
            f.write("property int vertex1\nproperty int vertex2\n")
            f.write("end_header\n")
            for (x, y, z), (r, g, b) in zip(verts, colors):
                f.write(f"{x:.3f} {y:.3f} {z:.3f} {r} {g} {b}\n")
            for v1, v2 in lines:
                f.write(f"{v1} {v2}\n")

        print(f"✅ Exported 3D point cloud + boxes to {filepath}")

# Modified draw_boxes_with_depth function to use the improved 3D bounding box
def draw_boxes_with_depth_improved(frame, bbox_xyxy, depth_estimator, bbox_3d, identities=None,
                                 categories=None, draw_trails=True, data_deque=None, fps=30):
    """Improved version with stable 3D bounding boxes"""
    stats = {'car': 0, 'motorbike': 0, 'truck': 0, 'person': 0, 'alerts': 0}
    depth_map, depth_vis = depth_estimator.estimate_depth(frame)
    # Resize depth map to small overlay size
    depth_overlay = cv2.resize(depth_vis, (160, 120))
    if len(depth_overlay.shape) == 2:  # if grayscale
        depth_overlay = cv2.cvtColor(depth_overlay, cv2.COLOR_GRAY2BGR)

    # Overlay position: top-right
    h_overlay, w_overlay = depth_overlay.shape[:2]
    h_frame, w_frame = frame.shape[:2]
    x_offset = w_frame - w_overlay - 10
    y_offset = 10

    # Paste depth map into top-right corner
    frame[y_offset:y_offset + h_overlay, x_offset:x_offset + w_overlay] = depth_overlay
    height, width, _ = frame.shape
    camera_position = (width // 2, height)

    cv2.putText(frame, "Depth Map", (x_offset, y_offset - 5),
    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

    active_track_ids = []

    for i, box in enumerate(bbox_xyxy):
        x1, y1, x2, y2 = map(int, box)
        center_x = (x1 + x2) // 2
        bottom_y = y2
        center = (center_x, bottom_y)

        id = int(identities[i]) if identities is not None else 0
        cat = int(categories[i]) if categories is not None else 0
        active_track_ids.append(id)
        
        label = className[cat] if 'className' in globals() else f"class_{cat}"
        color = colorLabels(cat) if 'colorLabels' in globals() else (0, 255, 0)

        # ✅ Always track trail position, regardless of depth validity
        if draw_trails and data_deque is not None:
            if id not in data_deque:
                data_deque[id] = deque(maxlen=64)
            data_deque[id].appendleft(center)

        # Clamp coordinates to image boundaries
        bottom_y = max(0, min(depth_map.shape[0] - 1, bottom_y))
        center_x = max(0, min(depth_map.shape[1] - 1, center_x))

        # Extract depth with better sampling
        patch_size = 3
        y_start = max(0, bottom_y - patch_size//2)
        y_end = min(depth_map.shape[0], bottom_y + patch_size//2 + 1)
        x_start = max(0, center_x - patch_size//2)
        x_end = min(depth_map.shape[1], center_x + patch_size//2 + 1)
        
        depth_patch = depth_map[y_start:y_end, x_start:x_end]
        raw_depth = float(np.median(depth_patch))

        # Skip obviously bad depths
        if not (0.1 < raw_depth < 80):
            continue

        # ✅ Apply depth correction (this is the key step!)
        depth_distance = depth_correction(
            (x1, y1, x2, y2),
            cat,
            raw_depth,
            bbox_3d.K,
            label=label,
            fx_override=True
        )

        # ✅ Now safely draw the trail (only if center was added before)
        if draw_trails and data_deque:
            for j in range(1, len(data_deque[id])):
                if data_deque[id][j] and data_deque[id][j - 1]:
                    thickness = max(1, int(np.sqrt(64 / float(j + 1)) * 2))
                    cv2.line(frame, data_deque[id][j - 1], data_deque[id][j], color, thickness)

        # Log to CSV
        fx_nominal = bbox_3d.K[0, 0]
        bbox_px_width = x2 - x1
        if raw_depth > 0.1:
            prior = bbox_3d.CLASS_DIMS.get(cat, bbox_3d.DEFAULT_DIMS)
            fx_estimated = (bbox_px_width * raw_depth) / prior[1]  # prior[1] = width
        else:
            fx_estimated = fx_nominal

        with open(depth_log_path, mode='a', newline='') as file:
            writer = csv.writer(file)
            writer.writerow([
                getattr(draw_boxes_with_depth_improved, 'frame_id', -1),
                id,
                cat,
                label,
                bbox_px_width,
                round(raw_depth, 2),
                round(depth_distance, 2),
                round(fx_estimated, 2),
                fx_nominal
            ])

        # === Debug Focal Length Estimation ===
        if cat in bbox_3d.CLASS_DIMS and depth_distance > 1.0:
            bbox_px_width = x2 - x1
            real_width_m = bbox_3d.CLASS_DIMS[cat][1]  # index 1 = width in (h,w,l)
            estimated_fx = (bbox_px_width * raw_depth) / real_width_m
            #print(f"[fx est] ID {id} | {label} | px: {bbox_px_width}px | depth: {raw_depth:.1f}m | fx ≈ {estimated_fx:.1f}")


        # Update statistics
        if cat == 2: stats['car'] += 1
        elif cat == 3: stats['motorbike'] += 1
        elif cat in [5, 7]: stats['truck'] += 1
        elif cat == 0: stats['person'] += 1

        speed = calculate_speed_from_depth(id, depth_distance, fps, bbox=(x1, y1, x2, y2))

        # Draw KITTI-style 3D bounding box
        if cat in [0, 2, 3, 5, 7]:  # Vehicles and pedestrians
            # Pass the full depth_map so estimate_box() can sample it directly
            bbox_3d.draw_3d_box_enhanced(frame, (x1, y1, x2, y2), depth_map, cat, id, color)
        else:
            # Draw 2D box for non-vehicles
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

        # Add labels and distance information
        #text = f"ID:{id} {label}"
        # Build main label
        main_text = f"{id}:{label}"
        if label in ['car', 'motorbike', 'bus', 'truck'] and speed > 0:
            main_text += f" {speed:.1f}km/h"

        # Draw background for main label
        (text_width, text_height), _ = cv2.getTextSize(main_text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        #cv2.rectangle(frame, (x1, y1 - text_height - 5), (x1 + text_width, y1), color, -1)
        #cv2.putText(frame, main_text, (x1, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        # Use projected 3D top face to place label precisely
        corners_2d = bbox_3d.get_last_projected_corners(id)
        if corners_2d is not None and len(corners_2d) >= 8:
            top_face_y = np.min([pt[1] for pt in corners_2d[4:8]])  # top face
            label_y = max(0, int(top_face_y) - 5)
        else:
            label_y = max(0, y1 - 8)  # fallback

        cv2.putText(frame, main_text, (x1, label_y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

        # Safety status below it (if applicable)
        #safety = analyze_safety_with_depth(depth_distance, frame, center)
        #if safety['risk_level'] == 'high':
        #    stats['alerts'] += 1
        #    danger_text = "DANGER"
        #    text_color = (0, 0, 255)
        #elif safety['risk_level'] == 'medium':
        #    danger_text = "CAUTION"
        #    text_color = (0, 255, 255)
        #else:
        #    danger_text = ""
        #    text_color = (255, 255, 255)

        # Draw second line if needed
        #if danger_text:
        #    (tw, th), _ = cv2.getTextSize(danger_text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        #    cv2.rectangle(frame, (x1, y1 - text_height - th - 8), (x1 + tw, y1 - text_height - 5), color, -1)
        #    cv2.putText(frame, danger_text, (x1, y1 - text_height - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.5, text_color, 1)

        # Draw distance line and measurement
        #cv2.line(frame, camera_position, center, safety['color'], 1)
        #mid_x = (camera_position[0] + center[0]) // 2
        #mid_y = (camera_position[1] + center[1]) // 2
        #cv2.putText(frame, f"{depth_distance:.1f}m", (mid_x, mid_y),
        #    cv2.FONT_HERSHEY_SIMPLEX, 0.4, safety['color'], 1)

    # Cleanup old tracking data
    bbox_3d.cleanup_old_tracks(active_track_ids)
    
    # Draw statistics panel (implement draw_statistics_panel if not available)
    #if 'draw_statistics_panel' in globals():
    #    draw_statistics_panel(frame, stats)

    return frame, stats

def process_yolop_lane_mask(ll_seg_mask, target_shape):
    """
    Properly process YOLOP lane segmentation output for lane detection
    
    Args:
        ll_seg_mask: Raw YOLOP lane segmentation (numpy array with class indices)
        target_shape: Target (height, width) to resize to
        
    Returns:
        Binary lane mask (0 or 255) ready for lane detection
    """
    # Ensure it's numpy array
    if not isinstance(ll_seg_mask, np.ndarray):
        ll_seg_mask = ll_seg_mask.cpu().numpy()
    
    # Convert to uint8 if needed
    if ll_seg_mask.dtype != np.uint8:
        ll_seg_mask = ll_seg_mask.astype(np.uint8)
    
    # Create binary mask (lane pixels = 255, background = 0)
    binary_mask = np.zeros_like(ll_seg_mask, dtype=np.uint8)
    binary_mask[ll_seg_mask == 1] = 255  # Class 1 = lane lines
    
    # Check if we have any lane pixels
    lane_pixel_count = np.sum(binary_mask > 0)
    print(f"[DEBUG] Lane pixels detected: {lane_pixel_count}")
    
    # Resize to target shape if needed
    if binary_mask.shape != target_shape:
        # Use INTER_NEAREST to preserve binary values
        binary_mask = cv2.resize(
            binary_mask, 
            (target_shape[1], target_shape[0]),  # width, height
            interpolation=cv2.INTER_NEAREST
        )
        
        # Verify pixels after resize
        lane_pixel_count_after = np.sum(binary_mask > 0)
        print(f"[DEBUG] Lane pixels after resize: {lane_pixel_count_after}")
    
    # Apply morphological operations to clean up the mask
    # This helps connect broken lane lines
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    binary_mask = cv2.morphologyEx(binary_mask, cv2.MORPH_CLOSE, kernel)
    
    # Optional: Enhance lane lines
    kernel_dilate = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 5))
    binary_mask = cv2.dilate(binary_mask, kernel_dilate, iterations=1)
    
    return binary_mask

def visualize_lane_mask_debug(ll_seg_mask, da_seg_mask, frame):
    """
    Create a debug visualization of YOLOP outputs
    Call this to see what YOLOP is actually detecting
    
    Args:
        ll_seg_mask: Lane line segmentation (raw, before processing)
        da_seg_mask: Drivable area segmentation  
        frame: Original frame
        
    Returns:
        Debug visualization frame
    """
    h, w = frame.shape[:2]
    debug_frame = frame.copy()
    
    # Ensure masks match frame dimensions
    if ll_seg_mask.shape != (h, w):
        print(f"[DEBUG] Resizing ll_seg_mask from {ll_seg_mask.shape} to ({h}, {w})")
        ll_seg_mask = cv2.resize(ll_seg_mask, (w, h), interpolation=cv2.INTER_NEAREST)
    
    if da_seg_mask.shape != (h, w):
        print(f"[DEBUG] Resizing da_seg_mask from {da_seg_mask.shape} to ({h}, {w})")
        da_seg_mask = cv2.resize(da_seg_mask, (w, h), interpolation=cv2.INTER_NEAREST)
    
    # Create colored overlay
    overlay = np.zeros_like(frame)
    
    # Drivable area in green
    overlay[da_seg_mask == 1] = [0, 150, 0]
    
    # Lane lines in bright cyan for visibility
    overlay[ll_seg_mask == 1] = [255, 255, 0]
    
    # Blend with original frame
    debug_frame = cv2.addWeighted(debug_frame, 0.6, overlay, 0.4, 0)
    
    # Add text info
    lane_pixels = np.sum(ll_seg_mask == 1)
    da_pixels = np.sum(da_seg_mask == 1)
    
    cv2.putText(debug_frame, f"Lane pixels: {lane_pixels}", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
    cv2.putText(debug_frame, f"Drivable pixels: {da_pixels}", (10, 60),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
    cv2.putText(debug_frame, f"Mask shape: {ll_seg_mask.shape}", (10, 90),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    cv2.putText(debug_frame, f"Frame shape: {frame.shape[:2]}", (10, 115),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    
    if lane_pixels == 0:
        cv2.putText(debug_frame, "WARNING: No lanes detected!", (10, 145),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
    
    return debug_frame

pseudo_lidar_bev = EnhancedPseudoLidarBEV(canvas_size=200, scale=5.0, buffer_size=15)
textured_exporter = TexturedPointCloudExporter(output_dir='/teamspace/studios/this_studio/yolov9/output/pointclouds')
os.makedirs('/teamspace/studios/this_studio/yolov9/output/pointclouds', exist_ok=True)


# ── Lane detection backends ────────────────────────────────────────────────────

class YOLOPLaneBackend:
    """
    Wraps YOLOP for joint drivable-area + lane-line segmentation.
    Returns (da_seg_mask, ll_seg_mask, ll_seg_mask_raw) — all HxW uint8.
    """
    def __init__(self, device, half=False):
        self.device = device
        self.half   = half
        self.transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                 std=[0.229, 0.224, 0.225])
        ])
        _here = Path(__file__).resolve().parent
        weights_path = _here.parent / "YOLOP" / "weights" / "End-to-end.pth"
        self.model = get_net(cfg)
        yolop_weights = torch.load(str(weights_path), map_location=device)
        self.model.load_state_dict(yolop_weights["state_dict"])
        self.model.to(device).eval()
        print("✅ YOLOP lane backend loaded")

    def detect(self, frame):
        """Run YOLOP on a BGR frame. Returns (da_mask, ll_mask, ll_raw)."""
        h_orig, w_orig = frame.shape[:2]
        inp = self.transform(frame).unsqueeze(0).to(self.device)

        # Pad to multiple of 32
        h, w = inp.shape[2:]
        target_h = (h + 31) // 32 * 32
        target_w = (w + 31) // 32 * 32
        if h != target_h or w != target_w:
            inp = torch.nn.functional.interpolate(
                inp, size=(target_h, target_w), mode='bilinear', align_corners=False)

        if self.half:
            inp = inp.half()

        try:
            with torch.no_grad():
                _, da_out, ll_out = self.model(inp)

            def _resize_mask(t):
                return torch.nn.functional.interpolate(
                    torch.argmax(t, 1).squeeze().unsqueeze(0).unsqueeze(0).float(),
                    size=(h_orig, w_orig), mode='nearest'
                ).squeeze().cpu().numpy().astype(np.uint8)

            da_mask = _resize_mask(da_out)
            ll_raw  = _resize_mask(ll_out)
            ll_mask = process_yolop_lane_mask(ll_raw, (h_orig, w_orig))
            return da_mask, ll_mask, ll_raw

        except Exception as e:
            print(f"[YOLOP Error] {e}")
            blank = np.zeros((h_orig, w_orig), dtype=np.uint8)
            return blank, blank.copy(), blank.copy()


class SAM2TRTEncoder:
    """
    TRT FP16 drop-in replacement for SAM2Predictor.get_im_features().

    Loads the sam2_s_encoder_fp16.engine built by build_sam2_trt.py.
    Pre-allocates GPU buffers for zero-copy inference.

    Usage in pipeline:
        enc = SAM2TRTEncoder("sam2_s_encoder_fp16.engine")
        features = enc.encode_bgr(frame_bgr)          # dict
        sam_model.predictor.features = features        # inject
        sam_results = sam_model.predict(frame_bgr, bboxes=...)  # encoder skipped
        sam_model.predictor.features = None            # reset
    """
    H, W = 1024, 1024
    # Pixel-scale ImageNet mean/std matching Ultralytics SAM2Predictor (lines 463-464)
    _MEAN = torch.tensor([123.675, 116.28,  103.53]).view(3, 1, 1)
    _STD  = torch.tensor([ 58.395,  57.12,   57.375]).view(3, 1, 1)

    def __init__(self, engine_path: str):
        import tensorrt as _trt
        _logger  = _trt.Logger(_trt.Logger.WARNING)
        _runtime = _trt.Runtime(_logger)
        with open(engine_path, "rb") as _f:
            _engine = _runtime.deserialize_cuda_engine(_f.read())
        self._ctx = _engine.create_execution_context()

        self._d_img = torch.empty((1, 3, self.H, self.W),      dtype=torch.float32, device="cuda")
        self._d_f0  = torch.empty((1, 32, 256, 256),           dtype=torch.float32, device="cuda")
        self._d_f1  = torch.empty((1, 64, 128, 128),           dtype=torch.float32, device="cuda")
        self._d_f2  = torch.empty((1, 256,  64,  64),          dtype=torch.float32, device="cuda")

        self._ctx.set_input_shape("image", (1, 3, self.H, self.W))
        self._ctx.set_tensor_address("image", self._d_img.data_ptr())
        self._ctx.set_tensor_address("feat0", self._d_f0.data_ptr())
        self._ctx.set_tensor_address("feat1", self._d_f1.data_ptr())
        self._ctx.set_tensor_address("feat2", self._d_f2.data_ptr())

        self._mean = self._MEAN.cuda()
        self._std  = self._STD.cuda()
        print(f"SAM2 TRT encoder loaded: {engine_path}")

    def _preprocess_bgr(self, frame_bgr: np.ndarray) -> torch.Tensor:
        """BGR ndarray → (1,3,1024,1024) float32 CUDA tensor, SAM2-normalised."""
        from ultralytics.data.augment import LetterBox
        lb  = LetterBox((self.H, self.W), auto=False, center=False)
        img = lb(image=frame_bgr)                       # 1024×1024 BGR uint8
        rgb = img[:, :, ::-1].copy()                    # BGR→RGB, contiguous
        t   = torch.from_numpy(rgb).float().permute(2, 0, 1).unsqueeze(0)
        return (t.cuda() - self._mean) / self._std      # (1,3,H,W) normalised

    def encode_bgr(self, frame_bgr: np.ndarray) -> dict:
        """
        Encode a raw BGR frame with the TRT encoder.
        Returns a features dict matching SAM2Predictor.get_im_features():
            {"image_embed": (1,256,64,64), "high_res_feats": [(1,32,256,256), (1,64,128,128)]}
        """
        im = self._preprocess_bgr(frame_bgr)
        self._d_img.copy_(im)
        self._ctx.execute_async_v3(torch.cuda.current_stream().cuda_stream)
        torch.cuda.synchronize()
        return {
            "image_embed":   self._d_f2.clone(),
            "high_res_feats": [self._d_f0.clone(), self._d_f1.clone()],
        }


class OnlineSAM2Tracker:
    """
    Streaming SAM2 video tracker.

    Uses SAM2DynamicInteractivePredictor's memory-bank propagation so masks
    carry forward between frames without needing a new bounding-box prompt
    every frame.  YOLO (via DeepSORT) drives two things:
      1. Initialization – first time a track_id is seen → bbox prompt
      2. Fallback re-init – when SAM2's object_score_logit < 0 for a known
         track and YOLO still sees it → re-prompt with fresh bbox

    Architecture notes
    ------------------
    * Fixed slot pool (0 .. max_obj_num-1) maps DeepSORT track_ids to slots.
    * Backbone runs ONCE per frame (shared across all slots via
      predictor.vision_feats / high_res_features).
    * Per-frame memory update:  after propagation we call
      model._encode_new_memory() and append the result to memory_bank,
      keeping at most num_maskmem (=7) entries.
    * The `SAM2DynamicInteractivePredictor` is injected with the already-
      loaded SAM2 model (sam_model.model) so no second load is needed.
    """

    IOU_ASSOC_THR  = 0.20   # min IoU to associate YOLO box with existing slot
    SCORE_REINIT_THR = 0.0  # object_score_logit below this → re-init from YOLO
    MAX_LOST       = 8      # consecutive frames without YOLO match before slot freed

    def __init__(self, predictor, sam_pytorch_model, max_obj_num: int = 8):
        """
        predictor        : SAM2DynamicInteractivePredictor (already created)
        sam_pytorch_model: SAM2Model (from SAM("sam2_s.pt").model) — injected to
                           avoid loading the model a second time
        max_obj_num      : size of the fixed slot pool
        """
        self._pred    = predictor
        self._max     = max_obj_num

        # Inject the already-loaded model and set imgsz
        predictor.setup_model(model=sam_pytorch_model, verbose=False)
        predictor.imgsz = [1024, 1024]
        # Re-allocate obj_id↔idx maps to match our slot count
        from collections import OrderedDict
        predictor.obj_id_to_idx = predictor.obj_idx_to_id = OrderedDict(
            enumerate(range(max_obj_num))
        )
        predictor._max_obj_num = max_obj_num
        predictor.memory_bank  = []

        self._slot_to_track = {}   # slot → track_id
        self._track_to_slot = {}   # track_id → slot
        self._lost          = {}   # slot → consecutive frames without YOLO
        self._frame         = 0

    # ── slot management ──────────────────────────────────────────────────────
    def _alloc_slot(self, track_id):
        free = [s for s in range(self._max) if s not in self._slot_to_track]
        if not free:
            return None
        slot = free[0]
        self._slot_to_track[slot] = track_id
        self._track_to_slot[track_id] = slot
        self._lost[slot] = 0
        return slot

    def _free_slot(self, slot):
        tid = self._slot_to_track.pop(slot, None)
        if tid is not None:
            self._track_to_slot.pop(tid, None)
        self._lost.pop(slot, None)
        self._pred.obj_idx_set.discard(slot)

    # ── geometry helpers ─────────────────────────────────────────────────────
    def _bbox_to_sam_pts(self, bbox_xyxy, src_hw):
        """xyxy in original frame coords → SAM2 scaled point pair (1,2,2) + labels (1,2)."""
        x1, y1, x2, y2 = bbox_xyxy
        r = min(1024 / src_hw[0], 1024 / src_hw[1])
        pts = torch.tensor([[x1 * r, y1 * r], [x2 * r, y2 * r]],
                           dtype=torch.float32, device=self._pred.device)
        lbs = torch.tensor([[2, 3]], dtype=torch.int32, device=self._pred.device)
        return pts.unsqueeze(0), lbs   # (1,2,2), (1,2)

    @staticmethod
    def _bbox_from_mask(mask_hw):
        rows = torch.any(mask_hw, dim=1)
        cols = torch.any(mask_hw, dim=0)
        if not rows.any():
            return None
        y1, y2 = torch.where(rows)[0][[0, -1]].tolist()
        x1, x2 = torch.where(cols)[0][[0, -1]].tolist()
        return (x1, y1, x2, y2)

    @staticmethod
    def _box_iou(b1, b2):
        ix1, iy1 = max(b1[0], b2[0]), max(b1[1], b2[1])
        ix2, iy2 = min(b1[2], b2[2]), min(b1[3], b2[3])
        inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
        if inter == 0.0:
            return 0.0
        return inter / ((b1[2]-b1[0])*(b1[3]-b1[1]) + (b2[2]-b2[0])*(b2[3]-b2[1]) - inter)

    # ── association ──────────────────────────────────────────────────────────
    def _associate(self, bin_masks, yolo_dets, src_hw):
        """
        Greedy IoU match: (active slot masks) ↔ (YOLO detections).
        bin_masks : (max_obj, H_sam, W_sam) bool
        yolo_dets : list of (track_id, xyxy_frame_coords)
        Returns: matched {slot: (track_id, bbox)}, new_dets [(track_id, bbox)]
        """
        r = min(1024 / src_hw[0], 1024 / src_hw[1])
        # Scale YOLO boxes to SAM2 space for IoU comparison
        yolo_sam = [(tid, (b[0]*r, b[1]*r, b[2]*r, b[3]*r)) for tid, b in yolo_dets]

        matched   = {}
        used_yolo = set()

        for slot in sorted(self._slot_to_track):
            mask_bb = self._bbox_from_mask(bin_masks[slot])
            best_iou, best_i = 0.0, -1
            for i, (tid, ybb) in enumerate(yolo_sam):
                if i in used_yolo:
                    continue
                iou = self._box_iou(mask_bb, ybb) if mask_bb else 0.0
                # also allow matching by track_id if IoU is marginal
                if tid == self._slot_to_track[slot]:
                    iou = max(iou, self.IOU_ASSOC_THR)
                if iou > best_iou:
                    best_iou, best_i = iou, i
            if best_iou >= self.IOU_ASSOC_THR and best_i >= 0:
                matched[slot] = (yolo_sam[best_i][0], yolo_dets[best_i][1])
                used_yolo.add(best_i)

        new_dets = [(yolo_dets[i][0], yolo_dets[i][1])
                    for i in range(len(yolo_dets))
                    if i not in used_yolo and yolo_dets[i][0] not in self._track_to_slot]
        return matched, new_dets

    # ── main per-frame update ─────────────────────────────────────────────────
    @torch.no_grad()
    def update(self, frame_bgr, yolo_dets):
        """
        frame_bgr  : HxWx3 BGR numpy array
        yolo_dets  : list of (track_id, [x1,y1,x2,y2]) in original frame coords
        Returns    : dict {track_id: bool mask HxW in original frame coords}
        """
        pred  = self._pred
        model = pred.model
        src_hw = frame_bgr.shape[:2]

        # ── 1. Backbone forward (shared for all slots) ────────────────────
        im = pred.preprocess([frame_bgr])
        pred.get_im_features(im)   # sets vision_feats, high_res_features, feat_sizes

        # ── 2. Propagation: track_step(None) for all active slots ─────────
        has_active = len(pred.obj_idx_set) > 0
        if has_active:
            prop_out   = pred.track_step()           # obj_idx=None → all slots
            prop_masks = prop_out["pred_masks"]      # (max_obj, 1, h, w) logits
            prop_scores = prop_out["object_score_logits"]  # (max_obj, 1)
        else:
            h_low = 1024 // 4
            prop_masks  = torch.full((self._max, 1, h_low, h_low), -1024.0,
                                     device=pred.device)
            prop_scores = torch.full((self._max, 1), -32.0, device=pred.device)

        # Upscale to 1024×1024 for IoU and output
        hi = torch.nn.functional.interpolate(
            prop_masks.float(), size=(1024, 1024), mode="bilinear", align_corners=False
        )
        bin_masks = (hi[:, 0] > model.mask_threshold)   # (max_obj, 1024, 1024)
        scores    = prop_scores[:, 0]                    # (max_obj,)

        # ── 3. Associate YOLO detections to slots ─────────────────────────
        matched, new_dets = self._associate(bin_masks, yolo_dets, src_hw)

        # ── 4. Reinit slots where SAM2 score dropped while YOLO still sees it
        for slot, (tid, yolo_bbox) in matched.items():
            if scores[slot].item() < self.SCORE_REINIT_THR:
                pts, lbs = self._bbox_to_sam_pts(yolo_bbox, src_hw)
                # Run conditioned track_step for this slot alone
                out_init = pred.track_step(obj_idx=slot, point=pts[0].unsqueeze(0), label=lbs)
                # Override propagation result
                prop_masks[slot:slot+1] = out_init["pred_masks"]
                prop_scores[slot:slot+1] = out_init["object_score_logits"]
                pred.obj_idx_set.add(slot)
            self._lost[slot] = 0

        # ── 5. Initialize new slots from new YOLO detections ─────────────
        for tid, yolo_bbox in new_dets:
            slot = self._alloc_slot(tid)
            if slot is None:
                continue
            pts, lbs = self._bbox_to_sam_pts(yolo_bbox, src_hw)
            out_init = pred.track_step(obj_idx=slot, point=pts[0].unsqueeze(0), label=lbs)
            prop_masks[slot:slot+1]  = out_init["pred_masks"]
            prop_scores[slot:slot+1] = out_init["object_score_logits"]
            pred.obj_idx_set.add(slot)

        # ── 6. Handle lost tracks ─────────────────────────────────────────
        for slot in list(self._slot_to_track.keys()):
            if slot not in matched:
                self._lost[slot] = self._lost.get(slot, 0) + 1
                if self._lost[slot] > self.MAX_LOST:
                    self._free_slot(slot)

        # ── 7. Encode this frame into the memory bank ─────────────────────
        if pred.obj_idx_set:
            hi_for_mem = torch.nn.functional.interpolate(
                prop_masks.float(), size=(1024, 1024), mode="bilinear", align_corners=False
            )
            if model.non_overlap_masks_for_mem_enc:
                hi_for_mem = model._apply_non_overlapping_constraints(hi_for_mem)
            maskmem_features, maskmem_pos_enc = model._encode_new_memory(
                current_vision_feats=pred.vision_feats,
                feat_sizes=pred.feat_sizes,
                pred_masks_high_res=hi_for_mem,
                object_score_logits=prop_scores,
                is_mask_from_pts=False,
            )
            entry = {
                "maskmem_features": maskmem_features.to(dtype=next(model.parameters()).dtype),
                "maskmem_pos_enc":  maskmem_pos_enc,
                "pred_masks":       prop_masks,
                "obj_ptr":          prop_out["obj_ptr"] if has_active else None,
                "object_score_logits": prop_scores,
            }
            pred.memory_bank.append(entry)
            # Prune to last num_maskmem frames
            n_mem = model.num_maskmem
            if len(pred.memory_bank) > n_mem:
                pred.memory_bank = pred.memory_bank[-n_mem:]

        # ── 8. Build output masks in original frame coordinates ───────────
        # Recompute hi from final prop_masks (includes re-inits)
        hi_final = torch.nn.functional.interpolate(
            prop_masks.float(), size=(1024, 1024), mode="bilinear", align_corners=False
        )
        bin_final = (hi_final[:, 0] > model.mask_threshold)

        result = {}
        r = min(1024 / src_hw[0], 1024 / src_hw[1])
        pad_h = int(round(src_hw[0] * r))
        pad_w = int(round(src_hw[1] * r))
        for slot, track_id in self._slot_to_track.items():
            mask_sam = bin_final[slot, :pad_h, :pad_w]  # crop letterbox padding
            mask_np  = mask_sam.cpu().numpy().astype(np.uint8)
            mask_frame = cv2.resize(mask_np, (src_hw[1], src_hw[0]),
                                    interpolation=cv2.INTER_NEAREST)
            result[track_id] = mask_frame.astype(bool)

        self._frame += 1
        return result


class CLRerNetLaneBackend:
    """
    Wraps CLRerNet for lane-line detection.
    Converts predicted lane polylines to a binary mask so the rest of the
    pipeline (LDW, overlay, cache) works without modification.
    Drivable-area mask is returned as zeros (CLRerNet has no drivable-area head).

    CLRerNet returns lanes as a list of (M, 2) numpy arrays in image coordinates
    (already scaled to original frame size by its own post-processing).

    Setup:
        git clone https://github.com/hirotomusiker/CLRerNet && cd CLRerNet
        pip install -e .
        pip install openmim && mim install mmcv==2.1.0 mmengine==0.10.5 mmdet==3.3.0
    """

    def __init__(self, config_path, checkpoint_path, device, lane_thickness=5,
                 score_thr=0.20, trt_engine_path=None):
        # transformers (imported at the top of this file for depth models) registers
        # Adafactor into mmengine's OPTIMIZERS registry at import time.  When mmdet
        # is imported it triggers mmengine's register_transformers_optimizers() which
        # tries to register the same names again with force=False → KeyError.
        #
        # Fix: patch Registry._register_module to silently skip duplicates.
        # The guard prevents the patch from being applied more than once.
        try:
            from mmengine.registry import Registry as _MMReg
            if not getattr(_MMReg, '_dup_patch_applied', False):
                _orig_reg_mod = _MMReg._register_module

                def _safe_reg_mod(self, module, module_name=None, force=False):
                    try:
                        return _orig_reg_mod(
                            self, module, module_name=module_name, force=force)
                    except KeyError as _e:
                        if 'already registered' in str(_e):
                            pass  # duplicate — safe to ignore
                        else:
                            raise

                _MMReg._register_module = _safe_reg_mod
                _MMReg._dup_patch_applied = True
        except Exception:
            pass

        # Add CLRerNet repo root to sys.path so its `libs` package is importable.
        _clrernet_root = Path(__file__).resolve().parent.parent / "CLRerNet"
        if _clrernet_root.exists() and str(_clrernet_root) not in sys.path:
            sys.path.insert(0, str(_clrernet_root))

        # The lane-NMS extension is a CUDA-only C++ module that cannot be
        # compiled in CPU-only environments.  Insert the local pure-Python
        # replacement *before* the installed `nms` package so Python finds it
        # first when clrernet_head.py does `from nms import nms`.
        _nms_local = _clrernet_root / "libs" / "models" / "layers" / "nms" / "src"
        if _nms_local.exists() and str(_nms_local) not in sys.path:
            sys.path.insert(0, str(_nms_local))

        try:
            from mmengine.config import Config as MMConfig
            from mmdet.registry import MODELS as MMModels
            from mmdet.utils import register_all_modules as _mmdet_register
            _mmdet_register(init_default_scope=True)
        except ImportError:
            raise ImportError(
                "mmdet/mmengine not found.\n"
                "Install with:  pip install openmim && mim install mmdet==3.3.0"
            )

        try:
            from libs.api.inference import inference_one_image
            self._inference_fn = inference_one_image
        except ImportError:
            raise ImportError(
                f"CLRerNet 'libs' package not found.\n"
                f"Expected repo at: {_clrernet_root}\n"
                f"Clone with: git clone https://github.com/hirotomusiker/CLRerNet "
                f"{_clrernet_root}"
            )

        self.lane_thickness = lane_thickness
        self.score_thr = score_thr

        # Build model manually instead of using init_detector.
        # init_detector processes the full config including test_dataloader,
        # which instantiates CulaneDataset and tries to open the dataset list
        # file — which we don't have (nor need) for single-image inference.
        cfg_mm = MMConfig.fromfile(config_path)
        self.model = MMModels.build(cfg_mm.model)
        state = torch.load(checkpoint_path, map_location=device)
        missing, unexpected = self.model.load_state_dict(
            state.get('state_dict', state), strict=False)
        if missing:
            # loss_seg and seg_decoder are training-only — safe to skip for inference
            print(f"[CLRerNet] Missing keys (training-only, safe for inference): {missing}")
        if unexpected:
            print(f"[CLRerNet] Unexpected keys in checkpoint: {unexpected}")
        self.model.cfg = cfg_mm  # inference_one_image reads model.cfg for the pipeline
        self.model.to(device).eval()
        print(f"✅ CLRerNet lane backend loaded  ({checkpoint_path})")

        # Optional TRT engine for the neural-network forward pass.
        # Post-processing (threshold + NMS + lane construction) still runs
        # in Python via bbox_head.get_lanes() — it's data-dependent and < 1 ms.
        self._trt_ctx = None
        self._trt_d_img = self._trt_d_cls = self._trt_d_ap = None
        self._trt_d_len = self._trt_d_xs  = None
        if trt_engine_path and os.path.isfile(trt_engine_path):
            import tensorrt as _trt
            print(f"[CLRerNet] Loading TRT engine: {trt_engine_path} ...")
            _logger  = _trt.Logger(_trt.Logger.WARNING)
            _runtime = _trt.Runtime(_logger)
            with open(trt_engine_path, "rb") as f:
                _engine = _runtime.deserialize_cuda_engine(f.read())
            self._trt_ctx = _engine.create_execution_context()
            self._trt_ctx.set_input_shape("image", (1, 3, 320, 800))
            self._trt_d_img = torch.empty((1, 3, 320, 800), dtype=torch.float32, device=device)
            self._trt_d_cls = torch.empty((1, 192, 2),  dtype=torch.float32, device=device)
            self._trt_d_ap  = torch.empty((1, 192, 3),  dtype=torch.float32, device=device)
            self._trt_d_len = torch.empty((1, 192, 1),  dtype=torch.float32, device=device)
            self._trt_d_xs  = torch.empty((1, 192, 72), dtype=torch.float32, device=device)
            self._trt_ctx.set_tensor_address("image",         self._trt_d_img.data_ptr())
            self._trt_ctx.set_tensor_address("cls_logits",    self._trt_d_cls.data_ptr())
            self._trt_ctx.set_tensor_address("anchor_params", self._trt_d_ap.data_ptr())
            self._trt_ctx.set_tensor_address("lengths",       self._trt_d_len.data_ptr())
            self._trt_ctx.set_tensor_address("xs",            self._trt_d_xs.data_ptr())
            # normalisation constants (CLRerNet uses mean=0 std=255, i.e. just /255)
            print(f"[CLRerNet] TRT engine ready  (2.7 ms / 374 fps)")

    @staticmethod
    def _lanes_to_mask(lanes, img_shape, thickness):
        """
        Draw lane polylines onto a binary HxW uint8 mask.
        lanes: list of (M, 2) numpy arrays with (x, y) image-space coords.
        """
        h, w = img_shape[:2]
        mask = np.zeros((h, w), dtype=np.uint8)
        for lane in lanes:
            pts = [(int(round(float(pt[0]))), int(round(float(pt[1]))))
                   for pt in lane
                   if 0 <= pt[0] < w and 0 <= pt[1] < h]
            for i in range(len(pts) - 1):
                cv2.line(mask, pts[i], pts[i + 1], 1, thickness)
        return mask

    def detect(self, frame):
        """Run CLRerNet on a BGR frame. Returns (da_mask, ll_mask, ll_raw)."""
        import tempfile
        import traceback
        h_orig, w_orig = frame.shape[:2]
        blank_da = np.zeros((h_orig, w_orig), dtype=np.uint8)

        CULANE_W, CULANE_H = 1640, 590
        # CULane crop: remove top 270px sky band, keep rows 270..590
        CROP_Y1, CROP_Y2 = 270, 590
        NET_H,   NET_W   = 320, 800

        try:
            frame_culane = cv2.resize(frame, (CULANE_W, CULANE_H))

            if self._trt_ctx is not None:
                # ── TRT fast path ────────────────────────────────────────────
                # Preprocess: crop sky, resize to 800×320, normalise /255
                cropped = frame_culane[CROP_Y1:CROP_Y2, :]       # (320, 1640, 3)
                resized = cv2.resize(cropped, (NET_W, NET_H))     # (320, 800, 3)
                t = (torch.from_numpy(resized).float()
                     .permute(2, 0, 1).unsqueeze(0) / 255.0)      # (1,3,320,800)
                self._trt_d_img.copy_(t)
                self._trt_ctx.execute_async_v3(
                    torch.cuda.current_stream().cuda_stream)
                torch.cuda.synchronize()

                pred_dict = {
                    "cls_logits":    self._trt_d_cls,
                    "anchor_params": self._trt_d_ap,
                    "lengths":       self._trt_d_len,
                    "xs":            self._trt_d_xs,
                }
                # bbox_head.get_lanes handles threshold + NMS + coordinate mapping
                self.model.bbox_head.test_cfg.as_lanes = False
                all_lanes, _ = self.model.bbox_head.get_lanes(
                    pred_dict,
                    as_lanes=False,
                    extend_bottom=self.model.bbox_head.test_cfg.extend_bottom,
                )
                # get_prediction maps normalised coords → CULane pixel space
                from libs.datasets.metrics.culane_metric import interp as _interp
                lanes = []
                for lane_tensors in all_lanes:
                    for lane in lane_tensors:
                        lane = lane.cpu().numpy()
                        xs = lane[:, 0]
                        ys = lane[:, 1]
                        valid = (xs >= 0) & (xs < 1)
                        lx = xs[valid] * CULANE_W
                        ly = ys[valid] * CULANE_H
                        lx, ly = lx[::-1], ly[::-1]
                        pts = list(zip(lx.tolist(), ly.tolist()))
                        if pts:
                            lanes.append(_interp(pts, n=5))

            else:
                # ── PyTorch path (temp-file based) ───────────────────────────
                with tempfile.NamedTemporaryFile(suffix='.jpg', delete=False) as tmp:
                    tmp_path = tmp.name
                cv2.imwrite(tmp_path, frame_culane)
                _, lanes = self._inference_fn(self.model, tmp_path)
                os.unlink(tmp_path)

            # Lane coordinates are in CULane space (CULANE_W × CULANE_H).
            sx = w_orig / CULANE_W
            sy = h_orig / CULANE_H
            scaled_lanes = [
                [(x * sx, y * sy) for (x, y) in lane]
                for lane in lanes
            ]

            ll_raw  = self._lanes_to_mask(scaled_lanes, frame.shape, self.lane_thickness)
            ll_mask = process_yolop_lane_mask(ll_raw, (h_orig, w_orig))
            return blank_da, ll_mask, ll_raw

        except Exception as e:
            print(f"[CLRerNet Error] {e}")
            traceback.print_exc()
            blank = np.zeros((h_orig, w_orig), dtype=np.uint8)
            return blank_da, blank.copy(), blank.copy()


#@smart_inference_mode()
@smart_inference_mode()
def run(
        weights=ROOT / 'yolo.pt',  # model path or triton URL
        source=ROOT / 'data/images',  # file/dir/URL/glob/screen/0(webcam)
        data=ROOT / 'data/coco.yaml',  # dataset.yaml path
        imgsz=(640, 640),  # inference size (height, width)
        conf_thres=0.25,  # confidence threshold
        iou_thres=0.45,  # NMS IOU threshold
        max_det=1000,  # maximum detections per image
        device='',  # cuda device, i.e. 0 or 0,1,2,3 or cpu
        view_img=False,  # show results
        nosave=False,  # do not save images/videos
        classes=None,  # filter by class: --class 0, or --class 0 2 3
        agnostic_nms=False,  # class-agnostic NMS
        augment=False,  # augmented inference
        visualize=False,  # visualize features
        update=False,  # update all models
        project=ROOT / 'runs/detect',  # save results to project/name
        name='exp',  # save results to project/name
        exist_ok=False,  # existing project/name ok, do not increment
        half=False,  # use FP16 half-precision inference
        dnn=False,  # use OpenCV DNN for ONNX inference
        vid_stride=1,  # video frame-rate stride
        save_frames=False,  # save individual frames with detections
        pixels_per_meter=20,  # Calibration factor for speed calculation
        draw_trails=True,
        intrinsics=None,  # path to camera intrinsics file (.json or .npz)
        depth_model='depth-anything-v3',  # depth estimation model type
        yolop_stride=4,  # run lane backend every N frames (1 = every frame)
        depth_stride=1,  # run depth estimator every N frames (cached between runs)
        show_drivable=True,  # overlay drivable area segmentation
        export_pointcloud=True,  # export per-frame .ply point clouds and BEV overlay
        lane_model='yolop',  # lane detection backend: 'yolop' | 'clrernet'
        clrernet_config=None,  # path to CLRerNet config .py (required when lane_model=clrernet)
        clrernet_checkpoint=None,  # path to CLRerNet checkpoint .pth (required when lane_model=clrernet)
        clrernet_trt=None,  # path to CLRerNet TRT engine (optional acceleration)
        detector='yolov9',  # object detector backend: 'yolov9' | 'yolo26'
        yolo26_weights='yolo26n.pt',  # ultralytics YOLO26 model weights
        seg_model='sam2',  # segmentation backend: 'sam2' | 'yolo26-seg' | 'none'
        seg_weights='yolo26n-seg.pt',  # weights for yolo26-seg backend
        trt_engine=None,  # path to TRT engine (depth-anything-v3-trt only)
        sam2_trt=None,    # path to SAM2 encoder TRT engine (sam2_s_encoder_fp16.engine)
        sam2_video_track=False,  # use SAM2 memory-bank video tracking with YOLO fallback
):
    source = str(source)
    save_img = not nosave and not source.endswith('.txt')
    is_file = Path(source).suffix[1:] in (IMG_FORMATS + VID_FORMATS)
    is_url = source.lower().startswith(('rtsp://', 'rtmp://', 'http://', 'https://'))
    webcam = source.isnumeric() or source.endswith('.txt') or (is_url and not is_file)
    screenshot = source.lower().startswith('screen')
    if is_url and is_file:
        source = check_file(source)

    # Directories
    save_dir = increment_path(Path(project) / name, exist_ok=exist_ok)
    save_dir.mkdir(parents=True, exist_ok=True)
    
    # Create frames directory if needed
    frames_dir = None
    if save_frames:
        frames_dir = save_dir / 'frames'
        frames_dir.mkdir(parents=True, exist_ok=True)

    # Load object detector
    device = select_device(device)
    if detector == 'yolo26':
        from ultralytics import YOLO as _UltralyticsYOLO
        model = _UltralyticsYOLO(yolo26_weights)
        # ultralytics uses its own device handling — pass device string not torch.device
        _ul_device = str(device)
        # Provide dummy stride/names/pt so DataLoader and downstream code stay intact
        stride = 32
        names = model.names  # dict {0: 'person', 1: 'bicycle', ...}
        pt = True
        imgsz = check_img_size(imgsz, s=stride)
        print(f"✅ YOLO26 detector loaded  ({yolo26_weights})")
    else:
        model = DetectMultiBackend(weights, device=device, dnn=dnn, data=data, fp16=half)
        stride, names, pt = model.stride, model.names, model.pt
        imgsz = check_img_size(imgsz, s=stride)

    # Initialize lane detection backend
    if lane_model == 'clrernet':
        if not clrernet_config or not clrernet_checkpoint:
            raise ValueError(
                "--clrernet-config and --clrernet-checkpoint are required when --lane-model=clrernet"
            )
        lane_backend = CLRerNetLaneBackend(clrernet_config, clrernet_checkpoint, device,
                                           trt_engine_path=clrernet_trt)
    else:
        lane_backend = YOLOPLaneBackend(device, half)

    # Initialize segmentation backend
    _seg_model_inst = None
    if seg_model == 'sam2':
        _seg_model_inst = sam_model  # global SAM already loaded at module level
    elif seg_model == 'yolo26-seg':
        from ultralytics import YOLO as _UltralyticsYOLO
        _seg_model_inst = _UltralyticsYOLO(seg_weights)
        print(f"✅ YOLO26-seg loaded  ({seg_weights})")

    # SAM2 TRT encoder (replaces PyTorch image encoder, ~3.87× faster)
    _sam2_trt_enc = None
    if seg_model == 'sam2' and sam2_trt:
        _sam2_trt_enc = SAM2TRTEncoder(sam2_trt)

    # SAM2 video tracker (memory-bank propagation with YOLO fallback)
    _sam2_tracker = None
    if seg_model == 'sam2' and sam2_video_track:
        from ultralytics.models.sam.predict import SAM2DynamicInteractivePredictor as _DIP
        _dip = _DIP(overrides=dict(conf=0.01, task="segment", mode="predict",
                                   imgsz=1024, model="sam2_s.pt", save=False))
        _sam2_tracker = OnlineSAM2Tracker(
            predictor=_dip,
            sam_pytorch_model=sam_model.model,
            max_obj_num=10,
        )
        print("✅ SAM2 video tracker ready (memory-bank propagation + YOLO fallback)")

    # Initialize other components
    _depth_kwargs = {}
    if depth_model == "depth-anything-v3-trt" and trt_engine:
        _depth_kwargs["trt_engine_path"] = trt_engine
    depth_estimator = DepthEstimator(model_type=depth_model, **_depth_kwargs)
    # Load camera intrinsics from file if provided, else use hardcoded defaults.
    # Supported formats:
    #   .npz  — numpy file with key 'K' or 'camera_matrix' (3x3)
    #   .json — dict with key 'K' (3x3 nested list) or flat {fx, fy, cx, cy}
    # Example: --intrinsics calibration/K.npz
    K_calib = None
    if intrinsics is not None:
        import json as _json
        from pathlib import Path as _Path
        _ipath = _Path(intrinsics)
        if not _ipath.exists():
            print(f"[Intrinsics] WARNING: file not found: {intrinsics}, using defaults")
        elif _ipath.suffix == '.npz':
            _data = np.load(str(_ipath))
            if 'K' in _data:
                K_calib = _data['K'].astype(np.float64)
            elif 'camera_matrix' in _data:
                K_calib = _data['camera_matrix'].astype(np.float64)
            else:
                print("[Intrinsics] WARNING: .npz has no key 'K' or 'camera_matrix', using defaults")
        elif _ipath.suffix == '.json':
            with open(_ipath) as _f:
                _d = _json.load(_f)
            if 'K' in _d:
                K_calib = np.array(_d['K'], dtype=np.float64)
            elif all(k in _d for k in ('fx', 'fy', 'cx', 'cy')):
                _fx, _fy, _cx, _cy = _d['fx'], _d['fy'], _d['cx'], _d['cy']
                K_calib = np.array([[_fx,0,_cx],[0,_fy,_cy],[0,0,1]], dtype=np.float64)
            else:
                print("[Intrinsics] WARNING: unrecognised .json format, using defaults")
        elif _ipath.suffix == '.py':
            # Parse the calibration .py file produced by the calibration script.
            # Reads fx/fy/cx/cy scalar assignments directly — no exec/import needed.
            import re as _re
            _src = _ipath.read_text()
            def _extract(name):
                m = _re.search(rf'^{name}\s*=\s*([0-9eE+\-\.]+)', _src, _re.MULTILINE)
                if m:
                    return float(m.group(1))
                return None
            _fx = _extract('fx'); _fy = _extract('fy')
            _cx = _extract('cx'); _cy = _extract('cy')
            if all(v is not None for v in (_fx, _fy, _cx, _cy)):
                K_calib = np.array([[_fx,0,_cx],[0,_fy,_cy],[0,0,1]], dtype=np.float64)
            else:
                print("[Intrinsics] WARNING: could not parse fx/fy/cx/cy from .py file, using defaults")
        if K_calib is not None:
            print(f"[Intrinsics] Loaded from {intrinsics}:")
            print(f"  fx={K_calib[0,0]:.2f}  fy={K_calib[1,1]:.2f}  "
                  f"cx={K_calib[0,2]:.2f}  cy={K_calib[1,2]:.2f}")

    bbox_3d = Stabilized3DBoundingBox(K=K_calib)  # None = use hardcoded defaults
    deepsort = initialize_deepsort()

    # Dataloader
    bs = 1
    if webcam:
        view_img = check_imshow(warn=True)
        dataset = LoadStreams(source, img_size=imgsz, stride=stride, auto=pt, vid_stride=vid_stride)
        bs = len(dataset)
    elif screenshot:
        dataset = LoadScreenshots(source, img_size=imgsz, stride=stride, auto=pt)
    else:
        dataset = LoadImages(source, img_size=imgsz, stride=stride, auto=pt, vid_stride=vid_stride)
    vid_path, vid_writer = [None] * bs, [None] * bs

    # Get FPS for speed calculation
    fps = 30
    if hasattr(dataset, 'cap') and dataset.cap is not None:
        fps = dataset.cap.get(cv2.CAP_PROP_FPS)

    # Run inference
    if detector != 'yolo26':
        model.warmup(imgsz=(1 if pt or model.triton else bs, 3, *imgsz))
    seen, windows, dt = 0, [], (Profile(), Profile(), Profile())
    frame_count = 0
    frame_time = frame_count / fps

    # Cached YOLOP outputs — reused on frames where YOLOP is skipped
    _yolop_da_mask = None   # drivable area mask
    _yolop_ll_mask = None   # lane line mask (processed)
    _yolop_ll_raw  = None   # lane line mask (raw, for debug viz)

    # Cached depth outputs — reused on frames where depth is skipped
    _cached_depth_map = None
    _cached_depth_vis = None

    alert_manager = AlertManager()
    lane_detector = RobustLaneDetector(
        alert_manager=alert_manager,
        log_file="lane_behavior_log.csv"
    )
    # Set camera principal point so lateral position is relative to optical axis,
    # not frame center (fixes systematic rightward bias when cx ≠ frame_width/2).
    lane_detector.camera_cx = float(bbox_3d.K[0, 2])

    ego_speed_estimator = EgoSpeedEstimator(
        camera_height=1.2,
        K=bbox_3d.K,
        debug_mode=False
    )

    car_following = CarFollowingSystem(
        alert_manager=alert_manager,
        log_file="car_following_log.csv",
        camera_height=1.2,
        K=bbox_3d.K,
        debug_mode=False
    )

    # ✅ Initialize collision detector ONCE here
    collision_detector_3d = Working3DCollisionDetection(
        alert_manager=alert_manager,
        log_file="working_3d_collision_log.csv",
        ego_speed_estimator=ego_speed_estimator,  # Shared instance for consistency
        bbox_3d_system=bbox_3d,
        camera_height=1.2,
        K=bbox_3d.K,
        debug_mode=False,
        lane_model=lane_model,
    )
    
    for path, im, im0s, vid_cap, s in dataset:
        frame_count += 1
        with dt[0]:
            im = torch.from_numpy(im).to(device)
            im = im.half() if half else im.float()
            im /= 255
            if len(im.shape) == 3:
                im = im[None]

        # Object detection inference
        if detector == 'yolo26':
            # ultralytics handles preprocessing, NMS, and scaling internally.
            # Results are already in im0 (original frame) coordinates.
            with dt[1]:
                _ul_results = model.predict(
                    im0s,  # BGR numpy frame(s) — ultralytics handles single or batch
                    conf=conf_thres,
                    iou=iou_thres,
                    classes=classes,
                    max_det=max_det,
                    device=_ul_device,
                    verbose=False,
                    half=half,
                )
            # Convert each Result to a [N,6] tensor [x1,y1,x2,y2,conf,cls]
            # and apply a driving-context sanity filter to suppress misclassifications
            # (e.g. a truck labelled as a kite) that survive NMS.
            _DRIVING_CLASSES = {
                0,   # person
                1,   # bicycle
                2,   # car
                3,   # motorcycle
                5,   # bus
                7,   # truck
                9,   # traffic light
                11,  # stop sign
            }
            pred = []
            for r in _ul_results:
                if r.boxes is not None and len(r.boxes):
                    _d = torch.cat([
                        r.boxes.xyxy.cpu(),
                        r.boxes.conf.cpu().unsqueeze(1),
                        r.boxes.cls.cpu().unsqueeze(1),
                    ], dim=1)
                    # --- context filter ---
                    _h_img, _w_img = r.orig_shape
                    _keep = []
                    for _row in _d:
                        _x1, _y1, _x2, _y2, _conf, _cls = _row.tolist()
                        _cls = int(_cls)
                        # Drop non-driving classes entirely
                        if _cls not in _DRIVING_CLASSES:
                            continue
                        _bw, _bh = _x2 - _x1, _y2 - _y1
                        _area_frac = (_bw * _bh) / (_w_img * _h_img)
                        _ar = _bw / (_bh + 1e-6)
                        # Drop implausibly tiny boxes (< 0.05 % of frame)
                        if _area_frac < 0.0005:
                            continue
                        # Drop boxes with extreme aspect ratios for vehicles/people
                        # (kites, balloons, flags tend to be very tall and thin or
                        #  very wide relative to height)
                        if _cls in {2, 5, 7} and not (0.3 < _ar < 6.0):  # vehicles
                            continue
                        if _cls == 0 and not (0.15 < _ar < 2.5):         # person
                            continue
                        _keep.append(_row)
                    _d = torch.stack(_keep) if _keep else torch.zeros((0, 6))
                else:
                    _d = torch.zeros((0, 6))
                pred.append(_d)
            _det_prescaled = True  # boxes are already in im0 space — skip scale_boxes
        else:
            # YOLOv9 inference
            with dt[1]:
                pred = model(im, augment=augment, visualize=visualize)

                # Extract predictions from complex output structure
                if isinstance(pred, (list, tuple)):
                    if len(pred) > 1 and isinstance(pred[1], torch.Tensor):
                        pred = pred[1]
                    elif len(pred) > 0:
                        pred = pred[0]
                elif hasattr(pred, 'pred'):
                    pred = pred.pred

                while isinstance(pred, (list, tuple)) and len(pred) > 0:
                    pred = pred[0]

                if not isinstance(pred, torch.Tensor):
                    raise RuntimeError(f"Cannot extract predictions. Final output: {pred}")

            with dt[2]:
                pred = non_max_suppression(pred, conf_thres, iou_thres, classes, agnostic_nms, max_det=max_det)
            _det_prescaled = False

        # Process predictions
        for i, det in enumerate(pred):
            seen += 1
            if webcam:
                p, im0, frame = path[i], im0s[i].copy(), dataset.count
                s += f'{i}: '
            else:
                p, im0, frame = path, im0s.copy(), getattr(dataset, 'frame', 0)

            p = Path(p)
            save_path = str(save_dir / p.name)
            txt_path = str(save_dir / 'labels' / p.stem) + ('' if dataset.mode == 'image' else f'_{frame}')
            s += '%gx%g ' % im.shape[2:]
            gn = torch.tensor(im0.shape)[[1, 0, 1, 0]]
            imc = im0.copy()
            
            # Create visualization frame
            visualization_frame = im0.copy()

            stats = {
                'car': 0,
                'motorbike': 0,
                'truck': 0,
                'person': 0,
                'alerts': 0,
                'lane_dev': 0.0,
                'lane_departed': False
            }

            if frame_count % yolop_stride == 0:
                # Run the active lane detection backend
                da_seg_mask, ll_seg_mask, ll_seg_mask_raw = lane_backend.detect(im0)

                # Update cache with freshly computed masks
                _yolop_da_mask  = da_seg_mask
                _yolop_ll_mask  = ll_seg_mask
                _yolop_ll_raw   = ll_seg_mask_raw

                # Debug visualisation saved every inference frame
                debug_viz = visualize_lane_mask_debug(ll_seg_mask_raw, da_seg_mask, im0)
                cv2.imwrite(f"debug_lane_{lane_model}_frame_{frame_count}.jpg", debug_viz)

            else:
                # YOLOP skipped this frame — reuse the last computed masks
                if _yolop_da_mask is not None:
                    da_seg_mask    = _yolop_da_mask
                    ll_seg_mask    = _yolop_ll_mask
                    ll_seg_mask_raw = _yolop_ll_raw
                else:
                    # First few frames before YOLOP has run even once
                    h_orig, w_orig = im0.shape[:2]
                    da_seg_mask    = np.zeros((h_orig, w_orig), dtype=np.uint8)
                    ll_seg_mask    = np.zeros((h_orig, w_orig), dtype=np.uint8)
                    ll_seg_mask_raw = np.zeros((h_orig, w_orig), dtype=np.uint8)

            # Apply segmentation overlay (always — uses fresh or cached masks)
            segmentation_overlay = np.zeros_like(visualization_frame)
            if show_drivable:
                segmentation_overlay[da_seg_mask == 1] = [0, 255, 0]  # Drivable area - green
            segmentation_overlay[ll_seg_mask > 0] = [255, 0, 0]  # Lane lines - blue
            cv2.addWeighted(segmentation_overlay, 0.3, visualization_frame, 0.7, 0, visualization_frame)

            # === 🚗 Lane Departure Detection (computation only) ===
            # Run detection and state logic here so ego_lane_bounds is
            # available for collision detection below.  The visual overlay
            # is drawn AFTER draw_boxes_with_depth_improved() so it lands
            # on the final version of visualization_frame.
            ldw_has_lanes = np.sum(ll_seg_mask > 0) > 100
            lateral_pos, is_departing, lane_state = 0.0, False, 'no_lanes'
            if ldw_has_lanes:
                lateral_pos, is_departing, lane_state = lane_detector.analyze(
                    ll_seg_mask,
                    None,           # pass None — skip drawing for now
                    frame_time=frame_time,
                    frame_id=frame_count,
                    vehicle_boxes=bbox_xyxy if len(outputs) > 0 else None,
                )
                stats['lane_dev'] = round(lateral_pos, 2)
                stats['lane_departed'] = is_departing
                stats['last_event'] = lane_state

            # Depth estimation (throttled by depth_stride; cached between runs)
            if frame_count % depth_stride == 0 or _cached_depth_map is None:
                depth_map, depth_vis = depth_estimator.estimate_depth(im0)
                _cached_depth_map = depth_map
                _cached_depth_vis = depth_vis
            else:
                depth_map = _cached_depth_map
                depth_vis = _cached_depth_vis

            # Ensure tracking variables are always defined so code after the
            # detection block can reference them safely on no-detection frames.
            outputs = []
            bbox_xyxy = None
            identities = None
            object_id = None

            if len(det):
                # Rescale boxes from letterboxed inference size to im0 space.
                # YOLO26 (ultralytics) already returns im0-space coordinates.
                if not _det_prescaled:
                    det[:, :4] = scale_boxes(im.shape[2:], det[:, :4], im0.shape).round()

                # Print results
                for c in det[:, 5].unique():
                    n = (det[:, 5] == c).sum()
                    s += f"{n} {names[int(c)]}{'s' * (n > 1)}, "
                
                # DeepSORT tracking
                xywh_bboxs = []
                confs = []
                oids = []
                outputs = []
                
                for *xyxy, conf, cls in reversed(det):
                    x1, y1, x2, y2 = xyxy
                    x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
                    cx, cy = int((x1+x2)/2), int((y1+y2)/2)
                    bbox_width = abs(x1-x2)
                    bbox_height = abs(y1-y2)
                    xcycwh = [cx, cy, bbox_width, bbox_height]
                    xywh_bboxs.append(xcycwh)
                    conf = math.ceil(conf*100)/100
                    confs.append(conf)
                    classNameInt = int(cls)
                    oids.append(classNameInt)
                    
                xywhs = torch.tensor(xywh_bboxs)
                confss = torch.tensor(confs)
                outputs = deepsort.update(xywhs.cpu(), confss.cpu(), oids, imc)

                if len(outputs) > 0:
                    bbox_xyxy = outputs[:, :4]
                    identities = outputs[:, -2]
                    object_id = outputs[:, -1]  # tracker IDs
                    
                    # Instance segmentation (backend selected by --seg-model)
                    masks = []       # list of bool HxW arrays (per-frame path)
                    track_masks = {} # {track_id: bool HxW} (video-tracker path)

                    if seg_model == 'sam2' and _sam2_tracker is not None:
                        # ── Video tracking path: memory-bank propagation ──────────
                        yolo_dets_for_tracker = [
                            (int(object_id[j]), bbox_xyxy[j].tolist())
                            for j in range(len(outputs))
                        ]
                        track_masks = _sam2_tracker.update(im0, yolo_dets_for_tracker)

                    elif seg_model == 'sam2' and _seg_model_inst is not None:
                        # ── Per-frame bbox path (original) ────────────────────────
                        _pred = getattr(_seg_model_inst, 'predictor', None)
                        if _sam2_trt_enc is not None and _pred is not None:
                            _pred.features = _sam2_trt_enc.encode_bgr(im0)
                        sam_results = _seg_model_inst.predict(im0, bboxes=bbox_xyxy.tolist())
                        if _sam2_trt_enc is not None and _pred is not None:
                            _pred.features = None  # reset so stale features aren't reused
                        masks = sam_results[0].masks or []

                    elif seg_model == 'yolo26-seg' and _seg_model_inst is not None:
                        _yolo_seg_res = _seg_model_inst(im0, verbose=False)[0]
                        masks = _yolo_seg_res.masks or []

                    # ── Overlay masks from video tracker ─────────────────────────
                    for tid, mask in track_masks.items():
                        color = tuple(np.random.RandomState(int(tid)).randint(0, 255, 3).tolist())
                        overlay = visualization_frame.copy()
                        overlay[mask] = color
                        visualization_frame = cv2.addWeighted(overlay, 0.4, visualization_frame, 0.6, 0)

                    # ── Overlay masks from per-frame path ─────────────────────────
                    if masks:
                        for j, mask in enumerate(masks):
                            # Convert torch mask → numpy boolean array
                            if hasattr(mask, "data"):  # Ultralytics Mask object
                                mask = mask.data.cpu().numpy().squeeze().astype(bool)
                            else:
                                mask = mask.cpu().numpy().squeeze().astype(bool)

                            # Choose color: use category if available, otherwise track ID or index
                            if object_id is not None and len(object_id) > j:
                                cls_id = int(object_id[j])  # from YOLOv9 categories
                            else:
                                cls_id = j

                            # Deterministic unique color for this ID
                            color = tuple(np.random.RandomState(cls_id).randint(0, 255, 3).tolist())

                            # Overlay mask with transparency
                            overlay = visualization_frame.copy()
                            overlay[mask] = color
                            visualization_frame = cv2.addWeighted(overlay, 0.4, visualization_frame, 0.6, 0)

                    if hasattr(lane_detector, 'ego_lane_bounds') and lane_detector.ego_lane_bounds:
                        ego_lane_bounds = lane_detector.ego_lane_bounds
                    else:
                        # Fallback: use frame center with default width
                        frame_center = visualization_frame.shape[1] // 2
                        lane_width = 180
                        ego_lane_bounds = (frame_center - lane_width // 2, 
                                        frame_center + lane_width // 2)
                    
                    # Draw 3D boxes and tracking
                    try:
                        visualization_frame, stats = draw_boxes_with_depth_improved(
                            visualization_frame,
                            bbox_xyxy,
                            depth_estimator,
                            bbox_3d,
                            identities=identities,
                            categories=object_id,
                            draw_trails=False,
                            data_deque=data_deque,
                            fps=fps
                        )
                    except Exception as e:
                        #print(f"⚠️ draw_boxes_with_depth_improved() failed: {e}")
                        stats = {'car': 0, 'motorbike': 0, 'truck': 0, 'bus':0, 'person': 0, 'alerts': 0}

                    # === 🚗 LDW overlay — drawn here so it survives frame reassignment ===
                    if ldw_has_lanes:
                        lane_detector.visualize(
                            visualization_frame,
                            lane_detector.left_lane_px,
                            lane_detector.right_lane_px,
                            lateral_pos,
                            list(lane_detector.velocity_history)[-1] if lane_detector.velocity_history else 0.0
                        )
                    else:
                        cv2.putText(visualization_frame, "No lane markings detected", (20, 50),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)

                    lead_vehicle, risk_level = car_following.update(
                        visualization_frame,
                        tracked_boxes=bbox_xyxy,
                        categories=object_id,
                        identities=identities,
                        depth_map=depth_map,
                        K=bbox_3d.K,
                        fps=fps,
                        frame_id=frame_count,
                        lane_mask=ll_seg_mask,
                        drivable_mask=da_seg_mask
                    )

                    # Enhanced debug output with distance focus
                    #print(f"[DEBUG] Frame {frame_count}: Analyzing {len(bbox_xyxy)} vehicles for collisions")

                    # Sort vehicles by distance (closest first)
                    vehicles_with_depth = []
                    for i, (box, track_id, category) in enumerate(zip(bbox_xyxy, identities, object_id)):
                        x1, y1, x2, y2 = map(int, box)
                        center_x = (x1 + x2) // 2
                        bottom_y = y2
                        
                        # Get depth
                        depth_sample = depth_map[bottom_y, center_x] if (0 <= bottom_y < depth_map.shape[0] and 0 <= center_x < depth_map.shape[1]) else 1000
                        vehicles_with_depth.append((track_id, depth_sample, center_x))

                    # Sort by distance
                    vehicles_with_depth.sort(key=lambda x: x[1])

                    print(f"Closest 3 vehicles:")
                    for i, (track_id, depth, center_x) in enumerate(vehicles_with_depth[:3]):
                        print(f"  {i+1}. ID {track_id}: {depth:.1f}m, x={center_x}")

                    # Use the same ego speed that CarFollowingSystem computed
                    ego_speed = (list(car_following.ego_speed_history)[-1]
                                 if car_following.ego_speed_history else 20.0)

                    ego_lane_bounds = lane_detector.get_lane_bounds()

                    if ego_lane_bounds is None:
                        # Fallback: use frame center with default width
                        frame_center = visualization_frame.shape[1] // 2
                        lane_width = 180
                        ego_lane_bounds = (frame_center - lane_width // 2,
                                        frame_center + lane_width // 2)
                        print(f"[Lane Bounds] Using fallback: {ego_lane_bounds}")
                    else:
                        print(f"[Lane Bounds] Using detected lanes: {ego_lane_bounds}")

                    # Lane-aware 3D collision detection
                    # ✅ Get both threats and objects
                    threats_3d, objects_3d = collision_detector_3d.update(
                        frame=visualization_frame,
                        bboxes_2d=bbox_xyxy,
                        categories=object_id,
                        identities=identities,
                        depth_map=depth_map,
                        intrinsics=bbox_3d.K,
                        ego_lane_bounds=ego_lane_bounds,
                        drivable_mask=da_seg_mask,
                        fps=fps,
                        frame_id=frame_count,
                        ego_speed_override=ego_speed,
                    )
                    
                    # ✅ Now objects_3d is properly defined
                    if threats_3d:
                        print(f"\n[Collision Distance Comparison] Frame {frame_count}:")
                        print(f"  Total threats: {len(threats_3d)}, Total objects: {len(objects_3d)}")
                        
                        for threat in threats_3d:
                            track_id = threat['track_id']
                            print(f"\n  Track {track_id}:")
                            print(f"    Type: {threat['type']}")
                            print(f"    Distance: {threat['distance']:.2f}m")
                            print(f"    Lane: {threat['lane_position']}")
                            print(f"    Level: {threat['level']}")
                            print(f"    Confidence: {threat.get('confidence', 0):.2f}")
                            
                            if threat.get('ttc'):
                                print(f"    TTC: {threat['ttc']:.2f}s")
                            
                            if threat.get('lane_change_detected'):
                                print(f"    ⚠️ LANE CHANGE! Lateral vel: {threat['lateral_velocity']:.2f} m/s")
                            
                            # Find matching object for depth comparison
                            for obj in objects_3d:
                                if obj.get('track_id') == track_id:
                                    raw = obj.get('raw_depth', 0)
                                    corrected = obj.get('corrected_depth', 0)
                                    if raw > 0 and corrected > 0:
                                        diff = abs(raw - corrected)
                                        correction_pct = (diff / raw) * 100
                                        print(f"    Depth: Raw={raw:.2f}m → Corrected={corrected:.2f}m")
                                        print(f"           Adjustment: {diff:.2f}m ({correction_pct:.1f}%)")
                                    break

                    # Check if we have any vehicles to track
                    vehicle_count = 0
                    if object_id is not None:
                        vehicle_classes = [2, 3, 5, 7]  # car, motorbike, bus, truck
                        vehicle_count = sum(1 for cat in object_id if cat in vehicle_classes)
                        
                    print(f"[DEBUG] Frame {frame_count}: Tracking {vehicle_count} vehicles out of {len(object_id) if object_id is not None else 0} total objects")

                    # Also check if vehicles are being tracked
                    if len(outputs) > 0:
                        print(f"[Collision] Tracking {len(outputs)} objects")
                    
                    # Update statistics
                    stats['car_following_risk'] = risk_level
                    if lead_vehicle:
                        stats['lead_distance'] = lead_vehicle['distance']
                    else:
                        stats['lead_distance'] = None

            #print(f"Depth min: {depth_map.min():.2f}, max: {depth_map.max():.2f}, mean: {depth_map.mean():.2f}")
            print("Depth map dtype:", depth_map.dtype, "min:", depth_map.min(), "max:", depth_map.max())

            # Overlay small depth image in top-right corner
            depth_overlay = cv2.resize(depth_vis, (160, 120))
            visualization_frame[10:130, -170:-10] = depth_overlay

            # BEV overlay — every frame
            pseudo_lidar_bev.clean_frame = im0.copy()
            visualization_frame = pseudo_lidar_bev.update_and_overlay(
                visualization_frame,
                depth_map,
                bbox_3d.K,
                tracked_boxes=bbox_xyxy if len(outputs) > 0 else None,
                categories=object_id if len(outputs) > 0 else None,
                overlay_pos=(10, visualization_frame.shape[0] - 10)
            )

            # PLY export with 3D boxes (gated by --export-pointcloud and depth stride)
            if export_pointcloud and frame_count % depth_stride == 0:
                if len(outputs) > 0 and identities is not None and object_id is not None:
                    boxes_for_ply = bbox_3d.get_boxes_for_ply(identities, object_id)
                    if boxes_for_ply:
                        os.makedirs("/teamspace/studios/this_studio/yolov9/output/pointclouds", exist_ok=True)
                        textured_exporter.export_with_3d_boxes(
                            depth_map, im0, bbox_3d.K,
                            filename=f"frame_{frame_count:06d}_boxes.ply",
                            boxes=boxes_for_ply,
                        )

            cv2.putText(visualization_frame, "Depth Map", (visualization_frame.shape[1] - 170, 5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

            # Stream results
            if view_img:
                if platform.system() == 'Linux' and p not in windows:
                    windows.append(p)
                    cv2.namedWindow(str(p), cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)
                    cv2.resizeWindow(str(p), visualization_frame.shape[1], visualization_frame.shape[0])
                cv2.imshow(str(p), visualization_frame)
                cv2.waitKey(1)
                
            # Save results
            if save_img:
                if save_frames and frames_dir is not None:
                    frame_filename = f"frame_{frame:06d}.jpg"
                    frame_path = str(frames_dir / frame_filename)
                    cv2.imwrite(frame_path, visualization_frame)
                
                # ✅ FIX: Check if vid_writer[i] exists before accessing
                if i >= len(vid_path) or vid_path[i] != save_path:
                    if i >= len(vid_path):
                        # Extend the lists if needed
                        vid_path.extend([None] * (i - len(vid_path) + 1))
                        vid_writer.extend([None] * (i - len(vid_writer) + 1))
                        
                    vid_path[i] = save_path
                    if isinstance(vid_writer[i], cv2.VideoWriter):
                        vid_writer[i].release()
                    if vid_cap:
                        fps = vid_cap.get(cv2.CAP_PROP_FPS)
                        w = int(vid_cap.get(cv2.CAP_PROP_FRAME_WIDTH))
                        h = int(vid_cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
                    else:
                        fps, w, h = 30, visualization_frame.shape[1], visualization_frame.shape[0]
                    save_path = str(Path(save_path).with_suffix('.avi'))
                    vid_path[i] = save_path
                    vid_writer[i] = cv2.VideoWriter(save_path, cv2.VideoWriter_fourcc(*'XVID'), fps, (w, h))
                vid_writer[i].write(visualization_frame)

        # Print time (inference-only)
        LOGGER.info(f"{s}{'' if len(det) else '(no detections), '}{dt[1].dt * 1E3:.1f}ms")

    if update:
        strip_optimizer(weights[0])

    # Always release writers so partial runs produce a valid file
    for w_ in vid_writer:
        if isinstance(w_, cv2.VideoWriter):
            w_.release()

def parse_opt():
    parser = argparse.ArgumentParser()
    parser.add_argument('--weights', nargs='+', type=str, default=ROOT / 'yolo.pt', help='model path or triton URL')
    parser.add_argument('--source', type=str, default=ROOT / 'data/images', help='file/dir/URL/glob/screen/0(webcam)')
    parser.add_argument('--data', type=str, default=ROOT / 'data/coco128.yaml', help='(optional) dataset.yaml path')
    parser.add_argument('--imgsz', '--img', '--img-size', nargs='+', type=int, default=[640], help='inference size h,w')
    parser.add_argument('--conf-thres', type=float, default=0.25, help='confidence threshold')
    parser.add_argument('--iou-thres', type=float, default=0.45, help='NMS IoU threshold')
    parser.add_argument('--max-det', type=int, default=1000, help='maximum detections per image')
    parser.add_argument('--device', default='', help='cuda device, i.e. 0 or 0,1,2,3 or cpu')
    parser.add_argument('--view-img', action='store_true', help='show results')
    parser.add_argument('--nosave', action='store_true', help='do not save images/videos')
    parser.add_argument('--draw-trails', action='store_true', help='draw tracking trails')
    parser.add_argument('--classes', nargs='+', type=int, help='filter by class: --classes 0, or --classes 0 2 3')
    parser.add_argument('--agnostic-nms', action='store_true', help='class-agnostic NMS')
    parser.add_argument('--augment', action='store_true', help='augmented inference')
    parser.add_argument('--visualize', action='store_true', help='visualize features')
    parser.add_argument('--update', action='store_true', help='update all models')
    parser.add_argument('--project', default=ROOT / 'runs/detect', help='save results to project/name')
    parser.add_argument('--name', default='exp', help='save results to project/name')
    parser.add_argument('--exist-ok', action='store_true', help='existing project/name ok, do not increment')
    parser.add_argument('--half', action='store_true', help='use FP16 half-precision inference')
    parser.add_argument('--dnn', action='store_true', help='use OpenCV DNN for ONNX inference')
    parser.add_argument('--vid-stride', type=int, default=1, help='video frame-rate stride')
    parser.add_argument('--save-frames', action='store_true', help='save individual frames with detections')
    parser.add_argument('--pixels-per-meter', type=int, default=20, help='calibration factor for speed calculation')
    parser.add_argument('--intrinsics', type=str, default=None, help='path to camera intrinsics file (.py, .json, or .npz) from calibration script')
    parser.add_argument('--depth-model', type=str, default='depth-anything-v3',
                        choices=['intel-dpt', 'depth-anything-v2', 'depth-anything-v3',
                                 'depth-anything-v3-trt'],
                        help='depth estimation model to use (default: depth-anything-v3)')
    parser.add_argument('--trt-engine', type=str,
                        default='/teamspace/studios/this_studio/yolov9/da3metric_large_fp16.engine',
                        help='path to TRT engine file (only used with --depth-model depth-anything-v3-trt)')
    parser.add_argument('--yolop-stride', type=int, default=4,
                        help='run YOLOP every N frames; cached masks reused in between (default: 4)')
    parser.add_argument('--depth-stride', type=int, default=1,
                        help='run depth estimator every N frames; cached depth map reused in between '
                             '(default: 1 = every frame; try 3 or 4 to cut depth cost to ~25%%)')
    parser.add_argument('--no-drivable', action='store_false', dest='show_drivable',
                        help='hide the drivable area segmentation overlay')
    parser.add_argument('--no-pointcloud', action='store_false', dest='export_pointcloud',
                        help='disable per-frame .ply point cloud export and BEV overlay')
    parser.add_argument('--lane-model', type=str, default='yolop',
                        choices=['yolop', 'clrernet'],
                        help='lane detection backend (default: yolop)')
    parser.add_argument('--clrernet-config', type=str, default=None,
                        help='path to CLRerNet config .py (required when --lane-model=clrernet)')
    parser.add_argument('--clrernet-checkpoint', type=str, default=None,
                        help='path to CLRerNet checkpoint .pth (required when --lane-model=clrernet)')
    parser.add_argument('--clrernet-trt', type=str, default=None,
                        help='path to CLRerNet TRT FP16 engine for accelerated lane inference '
                             '(optional; falls back to PyTorch if not provided)')
    parser.add_argument('--detector', type=str, default='yolov9',
                        choices=['yolov9', 'yolo26'],
                        help='object detector backend (default: yolov9)')
    parser.add_argument('--yolo26-weights', type=str, default='yolo26n.pt',
                        help='ultralytics YOLO26 weights — n/s/m/l/x variants, e.g. yolo26s.pt (default: yolo26n.pt)')
    parser.add_argument('--seg-model', type=str, default='sam2',
                        choices=['sam2', 'yolo26-seg', 'none'],
                        help='instance segmentation backend: sam2 (high quality, slower), '
                             'yolo26-seg (single-pass, ~30x faster), none (box overlay only) '
                             '(default: sam2)')
    parser.add_argument('--seg-weights', type=str, default='yolo26n-seg.pt',
                        help='YOLO26-seg weights when --seg-model=yolo26-seg (default: yolo26n-seg.pt)')
    parser.add_argument('--sam2-trt', type=str, default=None,
                        help='path to SAM2 encoder TRT FP16 engine (sam2_s_encoder_fp16.engine) '
                             'for ~3.9× faster image encoding; decoder stays in PyTorch')
    parser.add_argument('--sam2-video-track', action='store_true', default=False,
                        help='use SAM2 video memory-bank tracking instead of per-frame bbox prompting; '
                             'masks propagate across frames with YOLO-guided fallback re-initialization')
    parser.set_defaults(show_drivable=True, export_pointcloud=True)
    opt = parser.parse_args()
    opt.imgsz *= 2 if len(opt.imgsz) == 1 else 1  # expand
    print_args(vars(opt))
    return opt

def main(opt):
    # check_requirements(exclude=('tensorboard', 'thop'))
    run(**vars(opt))

if __name__ == "__main__":
    opt = parse_opt()
    main(opt)


#  python lane_change_perception5.py --weights 'yolov9-c.pt' --source '/teamspace/studios/this_studio/yolov9/saved_odometry.mp4' --device 'cpu' --save-frames --draw-trails --intrinsics /teamspace/studios/this_studio/calibration_output/intrinsics_best.py --depth-model depth-anything-v3 --yolop-stride 6

# python lane_change_perception5.py --detector yolo26 --yolo26-weights '/teamspace/studios/this_studio/yolo26n.engine' --source '/teamspace/studios/this_studio/yolov9/video-1749239504000-outside.mp4' --device 0 --save-frames --draw-trails --intrinsics /teamspace/studios/this_studio/calibration_output/intrinsics_best.py --depth-model depth-anything-v3 --yolop-stride 6 --no-drivable --lane-model clrernet --clrernet-config /teamspace/studios/this_studio/CLRerNet/configs/clrernet/culane/clrernet_culane_dla34.py --clrernet-checkpoint /teamspace/studios/this_studio/CLRerNet/clrernet_culane_dla34.pth