# NVIDIA Jetson Nano Developer Kit 4GB - Perception System Deployment & Optimization Guide

This document details the configuration, deployment, and operation of the Intel RealSense D435i + YOLOv5n ONNX + classical multi-cue terrain perception system on the **NVIDIA Jetson Nano Developer Kit (4GB)**.

---

## 1. Jetson Nano Target Hardware & Software Stack

| Component | Target Version / Specification | Jetson Nano Notes |
| :--- | :--- | :--- |
| **Compute Board** | NVIDIA Jetson Nano Developer Kit 4GB (B01) | Quad-core ARM Cortex-A57 @ 1.43 GHz |
| **GPU** | 128-core NVIDIA Maxwell™ architecture | Compute Capability 5.3 |
| **RAM** | 4GB 64-bit LPDDR4 (Shared Unified Memory) | Bandwidth capped at 25.6 GB/s |
| **OS / BSP** | NVIDIA Linux for Tegra (L4T) R32.7.x | **JetPack 4.6.6** (Ubuntu 18.04 LTS Bionic) |
| **Python** | Python 3.6.9 (JetPack Default) or Python 3.8 | Default system Python on Bionic is 3.6 |
| **CUDA** | CUDA 10.2.89 (`/usr/local/cuda-10.2`) | Pre-installed by JetPack 4.6.x |
| **cuDNN** | cuDNN 8.2.1 | Pre-installed by JetPack 4.6.x |
| **TensorRT** | TensorRT 8.2.1 | Pre-installed by JetPack 4.6.x |
| **OpenCV** | OpenCV 4.1.1 (or 4.5+ with CUDA) | Pre-installed in `/usr/lib/python3/dist-packages/cv2` |
| **Camera** | Intel RealSense D435i | Firmware $\ge$ 5.12.7.100, connected via USB 3.0 |

> [!WARNING]
> The Jetson Nano is based exclusively on the **JetPack 4 generation** (Linux Kernel 4.9, Ubuntu 18.04). **Never attempt to install JetPack 5, 6, or 7** on the Jetson Nano Developer Kit; those releases are strictly for Jetson Xavier and Orin hardware and will fail to flash.

---

## 2. Dependency Audit & Compatibility Matrix

| Dependency | PC Development Machine | Jetson Nano (JetPack 4.6.6) | Deployment Action Required on Nano |
| :--- | :--- | :--- | :--- |
| `pyrealsense2` | `2.59.1` (pip) | `2.53.1` or `2.50.0` | Build librealsense from source with `-DFORCE_RSUSB_BACKEND=true` |
| `opencv-python` | `5.0.0` | `4.1.1` (JetPack System) | Use pre-installed JetPack system OpenCV. Do not run `pip install opencv-python` |
| `numpy` | `2.2.0` | `1.19.4` or `1.21.6` | Install via apt/pip: `pip3 install "numpy<1.22"` |
| `onnxruntime` | `1.31.1` (CPU) | `onnxruntime-gpu 1.10.0` | Install NVIDIA official JetPack 4 wheel or use native TensorRT |
| `tensorrt` | N/A | `8.2.1` (Pre-installed) | Included in JetPack (`python3 -c "import tensorrt"`) |
| `PySide6` | `6.12.0` | **Incompatible** | Requires glibc $\ge$ 2.28. Use `--opencv` or `--headless` mode on Nano |
| `scipy` | `1.15.0` | `1.5.4` | `sudo apt-get install python3-scipy` |
| `pyyaml` | `6.0.2` | `5.3.1` | `sudo apt-get install python3-yaml` |
| `psutil` | `7.0.0` | `5.7.0` | `pip3 install psutil` |

---

## 3. Step-by-Step Installation on Jetson Nano

### Step 3.1: Power and Swap Configuration (CRITICAL for 4GB RAM)
Before running inference, configure the Jetson Nano to 10W MAXN power mode and enable a 4GB to 6GB swapfile:

```bash
# 1. Enable 10W MAXN power profile and lock clocks
sudo nvpmodel -m 0
sudo jetson_clocks

# 2. Create and enable 6GB swap space (prevents Out-Of-Memory kills)
sudo fallocate -l 6G /swapfile
sudo chmod 600 /swapfile
sudo mkswap /swapfile
sudo swapon /swapfile
echo "/swapfile swap swap defaults 0 0" | sudo tee -a /etc/fstab
```

### Step 3.2: System Packages & Python Setup
```bash
sudo apt-get update
sudo apt-get install -y python3-pip python3-dev python3-scipy python3-yaml \
    libcanberra-gtk-module libcanberra-gtk3-module libhdf5-serial-dev hdf5-tools
pip3 install --upgrade pip
pip3 install psutil "numpy<1.22"
```

### Step 3.3: Intel RealSense D435i Setup (RSUSB Backend)
Because the Jetson Nano runs Linux Kernel 4.9, Intel provides an RSUSB backend that operates through user-space USB (`libusb`) without needing custom kernel patches:

```bash
# Install prerequisites
sudo apt-get install -y git cmake libssl-dev libusb-1.0-0-dev pkg-config libgtk-3-dev

# Clone librealsense v2.50.0 (verified stable for JetPack 4.6)
git clone -b v2.50.0 https://github.com/IntelRealSense/librealsense.git
cd librealsense

# Build with Python 3 bindings and RSUSB backend
mkdir build && cd build
cmake .. \
    -DCMAKE_BUILD_TYPE=Release \
    -DFORCE_RSUSB_BACKEND=true \
    -DBUILD_PYTHON_BINDINGS=true \
    -DPYTHON_EXECUTABLE=/usr/bin/python3 \
    -DBUILD_EXAMPLES=false \
    -DBUILD_GRAPHICAL_EXAMPLES=false

make -j$(nproc)
sudo make install
sudo ldconfig

# Add udev rules
cd ..
sudo cp config/99-realsense-libusb.rules /etc/udev/rules.d/
sudo udevadm control --reload-rules && sudo udevadm trigger
```

### Step 3.4: Install ONNX Runtime with CUDA / TensorRT for JetPack 4.6
NVIDIA hosts pre-built `onnxruntime-gpu` wheels for JetPack 4.6.6 (Python 3.6 / aarch64):

```bash
wget https://nvidia.box.com/shared/static/1cl9942jc9k540jwwin471fsrb44k528.whl -O onnxruntime_gpu-1.10.0-cp36-cp36m-linux_aarch64.whl
pip3 install onnxruntime_gpu-1.10.0-cp36-cp36m-linux_aarch64.whl
```

---

## 4. TensorRT Engine Generation for YOLOv5n

To achieve maximum inference throughput on the Nano's Maxwell GPU (~15-20 FPS), compile the existing ONNX model to an FP16 TensorRT engine:

```bash
python3 scripts/build_tensorrt_engine.py --onnx models/detection/yolov5n.onnx --workspace 512
```

Alternatively, use the JetPack CLI directly:
```bash
/usr/src/tensorrt/bin/trtexec \
    --onnx=models/detection/yolov5n.onnx \
    --saveEngine=models/detection/yolov5n_fp16.engine \
    --fp16 \
    --workspace=512
```
*Note: Engine generation takes 2 to 4 minutes on the Jetson Nano. The original ONNX model remains untouched.*

---

## 5. Execution Commands

### 1. Headless Production Mode (Recommended for Autonomous Rover)
Runs the asynchronous perception pipeline with zero GUI overhead, publishing live telemetry at 1 Hz:
```bash
python3 run.py --config config/jetson_nano.yaml --headless
```

### 2. Lightweight OpenCV Viewer (For Local Debugging / Benchmarking)
Displays bounding boxes, 3D metric tags, and terrain overlay on local HDMI monitor:
```bash
python3 run.py --config config/jetson_nano.yaml --opencv
```

### 3. Desktop Robotics Workstation (On Windows Development PC)
```powershell
python run.py
```

### 4. ROS 2 Perception Node (When ROS 2 is active)
```bash
python3 -m rover_vision.ros2.perception_node
```

---

## 6. Repeatable Benchmark Commands

Execute the 6-stage automated benchmark suite:
```bash
# Standard benchmark (approx 45 seconds)
python3 scripts/benchmark_jetson.py --config config/jetson_nano.yaml

# 20-minute continuous thermal & stability burn-in test
python3 scripts/benchmark_jetson.py --config config/jetson_nano.yaml --stability-min 20.0
```

---

## 7. Troubleshooting & Hardware Verification

### Issue 1: RealSense Camera Negotiates USB 2.1 Instead of USB 3.0
- **Symptoms:** Frame rate capped at 6 FPS, depth stream drops, high latency.
- **Diagnostics:** Run `python3 scripts/inspect_environment.py`. If `camera_usb_descriptor` shows `2.1`:
- **Fix:**
  1. Plug the RealSense D435i strictly into the **blue USB 3.0 ports** on the Jetson Nano.
  2. Use a high-quality USB 3.0 Type-C to Type-A cable (rated for 5 Gbps).
  3. Ensure the Jetson Nano is powered via the **5V 4A DC barrel jack** (J25 jumper bridged). Powering over Micro-USB limits current to 2A, which causes the USB 3.0 controller to brown-out under camera load.

### Issue 2: Process Terminated by Linux OOM Killer (`Killed`)
- **Symptoms:** Script abruptly stops with `Killed`.
- **Cause:** Total RAM exceeded 3.8 GB without swapfile.
- **Fix:** Verify swapfile: `free -h`. Ensure a 6GB swapfile is enabled (`sudo swapon /swapfile`).

### Issue 3: High Temperature & Thermal Throttling
- **Symptoms:** FPS drops from 15 to 4 after 10 minutes.
- **Diagnostics:** Monitor with `sudo tegrastats --interval 1000`. Look at `thermal zones` (CPU-therm, GPU-therm). If temperatures exceed 75°C, thermal throttling engages.
- **Fix:** Attach a 5V 40mm PWM cooling fan to the Jetson Nano heatsink.
