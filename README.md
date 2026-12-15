# ADAS Perception Pipeline

Monocular ADAS perception for a forward-facing truck dashcam: vehicle detection and tracking, metric depth, lane-aware cut-in detection with time-to-collision (TTC), lead-vehicle following distance, lane centering, 3D boxes and a bird's-eye-view (BEV) point cloud, all from a single camera.

![Cut-in detection](docs/images/cutin_detection.jpg)

*A truck cutting in from the left at 7.8 m with a TTC of 2.1 s, while the lead vehicle stays at a safe 24.7 m. Top right: depth map. Bottom left: BEV point cloud. Bottom right: ego lane centering.*

## What it does

| Module | What it reports |
|---|---|
| Detection + tracking | YOLOv9 or YOLO26 detections, tracked across frames with DeepSORT |
| Instance masks | SAM 2 (bbox-prompted or video memory-bank tracking), YOLO26-seg, or none |
| Metric depth | Depth Anything 3 (default), Depth Anything V2, or Intel DPT; optional TensorRT engine |
| Lanes | YOLOP (lane lines + drivable area) or CLRerNet (lane polylines), switchable with one flag |
| Ego speed | Estimated from road-surface optical flow, depth change of static objects and lane-marking motion |
| Car following | Lead-vehicle distance, speed-based safe distance, relative speed and TTC |
| Collision threats | Frontal, lateral (cut-in / merge), rear and side threats, each with distance and TTC |
| Lane change | Per-track lane position (ego, left, right, edges) and lateral velocity to flag lane changes early |
| Lane centering | Ego offset and drift velocity inside the detected lane |
| 3D scene | Depth-lifted 3D boxes, pseudo-LiDAR BEV view and per-frame `.ply` point clouds |

## Architecture

```mermaid
flowchart LR
    A([Dashcam frame]) --> B[Detector<br/>YOLOv9 / YOLO26]
    B --> C[DeepSORT tracker]
    A --> D[Depth<br/>DA3 / DA2 / DPT]
    A --> E[Lanes<br/>YOLOP / CLRerNet]
    C --> F[SAM 2 masks]
    F --> G[Depth per object<br/>+ 3D boxes]
    D --> G
    D --> H[Ego speed<br/>estimator]
    E --> H
    E --> I[Lane position<br/>per track]
    G --> I
    G --> J[Car following<br/>distance + TTC]
    H --> J
    I --> K[Collision + cut-in<br/>threats]
    J --> K
    D --> L[BEV point cloud<br/>+ .ply export]
    K --> M([Annotated video,<br/>CSV threat log])
    J --> M
    L --> M
```

Everything runs in [`lane_change_perception.py`](lane_change_perception.py). Heavy models can run on a stride (`--yolop-stride`, `--depth-stride`) with cached results reused in between.

## Results

**CLRerNet vs YOLOP lane backends.** On the same cut-in event (frame 56), CLRerNet with a widened ego-lane edge keeps the left truck out of the ego lane, while YOLOP's wider mask places it in the ego lane at 14.5 m. Both flag the pickup cutting in from the right (7.3 m).

![CLRerNet vs YOLOP](docs/images/clrernet_vs_yolop.jpg)

**Following distance and 3D boxes.** Lead vehicle at 9.4 m against a 6.9 m safe distance at an estimated 12 km/h, with tracked 3D boxes and per-vehicle speeds.

![Following distance](docs/images/following_and_3d_boxes.jpg)

**TensorRT speed-ups (development measurements):** CLRerNet FP16 engine at about 2.7 ms per frame, and the SAM 2 image encoder about 3.9x faster in FP16 than in PyTorch.

## Repository layout

```
lane_change_perception.py   main pipeline (detection → depth → lanes → threats → overlay)
calibrate_camera_auto.py    estimate camera intrinsics from dashcam frames
profile_pipeline.py         per-component latency profiler
deep_sort_pytorch/          DeepSORT tracker (+ configs/deep_sort.yaml)
models/, utils/, data/      YOLOv9 detection code (GPL-3.0, from WongKinYiu/yolov9)
tools/                      ONNX / TensorRT export and benchmarks for SAM 2 and Depth Anything 3
experiments/                SAM 2, YOLO26-seg and CLRerNet ablations on depth and collision alerts
docs/images/                demo frames
```

## Setup

```bash
git clone https://github.com/ROBERT-ADDO-ASANTE-DARKO/adas-perception-pipeline
cd adas-perception-pipeline
pip install -r requirements.txt

# Sibling repos the pipeline imports from ../
git clone https://github.com/hustvl/YOLOP ../YOLOP                   # always needed; weights at ../YOLOP/weights/End-to-end.pth
git clone https://github.com/DepthAnything/Depth-Anything-V2 ../Depth-Anything-V2
git clone https://github.com/hirotomusiker/CLRerNet ../CLRerNet      # only for --lane-model clrernet
```

Weights you provide (not committed): YOLOv9 or YOLO26 detector weights, `sam2_s.pt` / `sam2_t.pt`, and the DeepSORT ReID checkpoint at `deep_sort_pytorch/deep_sort/deep/checkpoint/ckpt.t7`.

## Run

```bash
# Calibrate once per camera
python calibrate_camera_auto.py --frames path/to/frames --output calibration_output/my_cam

# YOLOv9 + Depth Anything 3 + YOLOP lanes
python lane_change_perception.py --weights yolov9-c.pt --source drive.mp4 --device 0 \
    --intrinsics path/to/intrinsics --depth-model depth-anything-v3 \
    --save-frames --draw-trails --yolop-stride 6

# YOLO26 + CLRerNet lanes
python lane_change_perception.py --detector yolo26 --yolo26-weights yolo26n.pt \
    --source drive.mp4 --device 0 --intrinsics path/to/intrinsics \
    --lane-model clrernet \
    --clrernet-config ../CLRerNet/configs/clrernet/culane/clrernet_culane_dla34.py \
    --clrernet-checkpoint ../CLRerNet/clrernet_culane_dla34.pth --no-drivable
```

Useful flags: `--seg-model {sam2,yolo26-seg,none}`, `--sam2-trt`, `--sam2-video-track`, `--depth-model depth-anything-v3-trt --trt-engine ...`, `--no-pointcloud`. Run `python lane_change_perception.py -h` for the full list.

## Related

- [adas-vo-pipeline](https://github.com/ROBERT-ADDO-ASANTE-DARKO/adas-vo-pipeline): monocular visual odometry on the same dashcam footage. This repo was split out of it with history kept.

## License

GPL-3.0, inherited from the YOLOv9 code in `models/` and `utils/`. DeepSORT, YOLOP, Depth Anything, SAM 2 and CLRerNet keep their own licenses.
