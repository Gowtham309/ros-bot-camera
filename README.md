# Terrain-Aware Vision & Mobility Perception System for Autonomous ROS Rover

A modular, research-grade perception system for differential-drive rovers using the **Intel RealSense D435i RGB-D Camera**. Built for progressive development across Windows Laptop, NVIDIA Jetson Nano Developer Kit (4GB), and NVIDIA Jetson AGX Orin.

---

## 1. System Architecture

```
rover_vision/
├── config/
│   ├── camera.yaml            # RealSense D435i resolutions, filters, thresholds
│   ├── detection.yaml         # YOLOv5n detection parameters, classes & depth sampling
│   ├── segmentation.yaml      # Multi-cue terrain semantic segmentation settings
│   ├── jetson_nano.yaml       # Hardware-specific profile for Jetson Nano 4GB (MAXN / FP16)
│   ├── geometry.yaml          # Pointcloud, RANSAC ground plane, roughness
│   └── traversability.yaml    # Traversability cost weights & hazard gating
│
├── rover_vision/
│   ├── camera/
│   │   ├── __init__.py
│   │   └── realsense_camera.py   # D435i hardware driver, non-blocking grabber & health
│   ├── detection/
│   │   ├── __init__.py
│   │   ├── object_detector.py    # YOLOv5n 3D spatial localization & depth sampling
│   │   ├── backend_engine.py     # 3-tier backend (TensorRT -> CUDA -> CPU)
│   │   └── tracker.py            # Lightweight IoU tracker & distance smoother
│   ├── segmentation/
│   │   ├── __init__.py
│   │   └── terrain_segmenter.py  # 19-class indoor flooring & terrain CV classifier
│   ├── pipeline/
│   │   ├── __init__.py
│   │   └── perception_pipeline.py # Decoupled asynchronous multi-threaded pipeline
│   ├── hardware/
│   │   ├── __init__.py
│   │   ├── jetson_env.py         # Hardware environment & JetPack diagnostics
│   │   └── performance_monitor.py # CPU, RAM, GPU load & thermal zone monitor
│   ├── ros2/
│   │   ├── __init__.py
│   │   └── perception_node.py    # ROS 2 perception node (objects, distance, terrain, mask)
│   ├── visualization/
│   │   ├── __init__.py
│   │   └── dashboard.py          # Unified multi-panel perception dashboard canvas
│   └── gui/                      # PySide6 robotics workstation console
│
├── models/
│   └── detection/
│       └── yolov5n.onnx          # Lightweight ONNX model (3.98 MB)
│
├── docs/
│   └── JETSON_NANO_DEPLOYMENT_GUIDE.md  # Complete Jetson Nano 4GB setup & optimization
│
├── scripts/
│   ├── benchmark_jetson.py       # Repeatable 6-stage hardware & accuracy benchmark
│   ├── build_tensorrt_engine.py  # Generates FP16 TensorRT engine on Jetson Nano
│   ├── inspect_environment.py    # Hardware inspection & JetPack audit
│   ├── test_realsense.py         # Hardware validation & intrinsics extraction
│   ├── detection_viewer.py       # Standalone 3D detection viewer
│   └── terrain_viewer.py         # Standalone 19-class terrain viewer
│
├── tests/                        # Full unit test suite (37 passing tests)
├── requirements.txt
└── run.py                        # Unified entry point (PySide6 / OpenCV / Headless)
```

---

## 2. Key Capabilities Implemented

### 1. RealSense D435i Interface & Non-Blocking Acquisition
- **Hardware Alignment:** Hardware-synchronized depth-to-color alignment via `rs.align`.
- **Dynamic Intrinsics:** Dynamic extraction of focal length ($f_x, f_y$), principal point ($c_x, c_y$), and lens distortion from active stream profiles.
- **Metric Distance Conversion:** Millimeter-to-meter conversion using calibrated sensor depth scale ($0.001\,\text{m/unit}$).
- **Threaded Frame Grabber:** Single-slot latest-frame buffer prevents librealsense internal queue buildup and eliminates pipeline lag.
- **USB Speed Descriptor Guard:** Automatic verification that the camera operates at USB 3.0/3.2 speeds (alerts if degraded to USB 2.1).

### 2. 3D Object Detection & Spatial Perception (YOLOv5n)
- **3-Tier Backend Engine:** Prioritized execution:
  1. Native TensorRT FP16 Engine (`.engine`) for Jetson Nano / Orin GPU.
  2. ONNX Runtime with CUDA Execution Provider (`CUDAExecutionProvider`).
  3. ONNX Runtime CPU Execution Provider fallback.
- **Lower-Central Ground-Contact Sampling:** Isolates sampling box to lower-central object base ($X \in [35\%, 65\%], Y \in [55\%, 85\%]$) with $15\% - 85\%$ percentile trimming to eliminate torso and background bleed.
- **Metric 3D Coordinates:** Calculates true orthogonal axial depth $Z$ and Euclidean range $R = \sqrt{X^2 + Y^2 + Z^2}$ in camera optical frame.
- **Lightweight Tracker:** Fast IoU tracking with exponential moving average distance smoothing and persistent `track_id`.

### 3. Indoor Flooring & Semantic Terrain Recognition
- **19 Terrain Classes:**
  - **Indoor (10):** `tile_ceramic_vitrified`, `marble`, `granite`, `polished_stone`, `concrete_floor`, `wood_laminate`, `vinyl_linoleum`, `carpet`, `rubber_floor`, `indoor_mat`.
  - **Outdoor (8):** `concrete_outdoor`, `asphalt`, `grass`, `gravel`, `sand`, `soil`, `mud`, `wet_surface`.
  - **Uncertainty (1):** `unknown` (preserved on low confidence $< 0.38$).
- **Grout Line Detection:** Rectilinear morphological filters ($15\times 1$ and $1\times 15$) for orthogonal tile grid joints.
- **Ceiling Glare Protection:** Separates dry glossy tile spotlights ($V > 225, S < 35$) from water puddles with darkened substrate ($L^* < 115$).
- **Organic Marble Veining:** Black Top-Hat morphological filtering.
- **Wood Grain Anisotropy:** Normalized directional gradient anisotropy.
- **Jetson Nano Embedded Optimization:** Ground ROI pre-slicing and configurable `processing_scale: 0.50` delivers a **4.15x speedup (16.4 ms / 60 FPS)**.

### 4. ROS 2 Integration & Decoupled Pipeline
- Decoupled asynchronous multi-threaded pipeline with bounded queues.
- Standard ROS 2 outputs:
  - `/vision/objects`
  - `/vision/object_distance`
  - `/vision/terrain_class`
  - `/vision/terrain_mask`
  - `/vision/health`
- Pure Python fallback when ROS 2 is not installed.

---

## 3. Quick Start & Execution Commands

### Primary Launch Commands
```powershell
# 1. Desktop Workstation GUI (PySide6 Dark Robotics Console)
python run.py

# 2. Jetson Nano Optimized Configuration (OpenCV local viewer)
python run.py --config config/jetson_nano.yaml --opencv

# 3. Autonomous Rover Headless Daemon (Zero GUI overhead, 1 Hz telemetry)
python run.py --config config/jetson_nano.yaml --headless
```

### Verification & Benchmarking
```bash
# Run full unit test suite (37 tests)
python -m unittest discover tests

# Run 6-stage hardware & accuracy benchmark
python scripts/benchmark_jetson.py --config config/jetson_nano.yaml

# Inspect hardware environment (CUDA, TensorRT, cuDNN, USB speed)
python scripts/inspect_environment.py
```

---

## 4. Hardware Calibration Data (Measured from Connected D435i)

- **Device:** Intel RealSense D435I
- **Serial Number:** `261222076261`
- **Firmware:** `5.17.3.10`
- **USB Interface:** USB 3.2
- **Color Stream Intrinsics ($640 \times 480$):**
  - $f_x = 607.536\,\text{px}$, $f_y = 607.358\,\text{px}$
  - $c_x = 320.693\,\text{px}$, $c_y = 246.379\,\text{px}$
- **Depth Scale:** $0.001000\,\text{m/unit}$
