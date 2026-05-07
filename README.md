# Real-Time 3D Room Reconstruction

A real-time depth estimation app that streams live webcam video through a MiDaS monocular depth model and displays an RGB + colorized depth view side by side.

Runs on **macOS** (Apple Silicon: MPS acceleration), **Windows** (NVIDIA GPU: CUDA acceleration; otherwise CPU), or **Linux** (CUDA / CPU).

## Pipeline

```
Webcam (background thread)
        │
        ▼ RGB frame
 predict_depth — MiDaS_small via PyTorch
        │
        ▼ depth map
 ┌──────┴───────────────┐
 ▼                       ▼
PointCloudVisualizer   PointCloudAccumulator
 cv2 side-by-side       per-pixel projection
 FPS overlay            voxel-grid downsample
                         export → .ply
```

## 3D Reconstruction

While the live view runs, every third frame is projected into 3D using approximate webcam intrinsics (~70° FOV) and added to a voxel-downsampled point cloud accumulator. The cloud builds up as you sweep the camera around a room.

**Controls** (with the viewer window focused):
- **s** — save the current point cloud as `scan_<timestamp>.ply` in the project folder
- **r** — clear the accumulator and start a new scan
- **q** / **Esc** — quit (auto-saves before exit if any points exist)

Open the saved `.ply` in **[MeshLab](https://www.meshlab.net/)** (free, cross-platform) or any 3D viewer that supports PLY to inspect the reconstruction.

> Scale is relative, not metric — MiDaS gives unitless inverse depth, so distances in the cloud are proportional to reality but not in meters. The geometry is correct in shape; the absolute size is arbitrary.

## Requirements

- Python 3.9+
- A webcam
- Camera permission granted to the terminal/IDE you launch from
  - **macOS:** System Settings → Privacy & Security → Camera
  - **Windows:** Settings → Privacy & security → Camera

## Setup & Run

### macOS / Linux

```bash
bash run.sh
```

### Windows

```bat
run.bat
```

Both scripts create a `.venv` virtual environment and install dependencies on first run. Subsequent runs skip setup and launch immediately.

To quit, press **q** or **Esc** in the viewer window.

## NVIDIA GPU on Windows / Linux

By default `pip install torch` gives you the CPU build. For CUDA acceleration, after the first run install a CUDA build of PyTorch into the venv:

```bat
:: Windows (PowerShell or CMD)
.venv\Scripts\pip.exe install --upgrade torch torchvision --index-url https://download.pytorch.org/whl/cu121
```

```bash
# Linux
.venv/bin/pip install --upgrade torch torchvision --index-url https://download.pytorch.org/whl/cu121
```

Pick the CUDA version (`cu121`, `cu118`, etc.) that matches your driver — see [pytorch.org/get-started](https://pytorch.org/get-started/locally/).

## Manual setup (optional)

```bash
# macOS / Linux
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python main.py
```

```bat
:: Windows
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python main.py
```

## Project structure

```
├── main.py            # Entry point — wires the pipeline together
├── camera_stream.py   # WebcamStream — threaded camera ingestion
├── depth_engine.py    # MiDaS inference (auto-selects CUDA / MPS / CPU)
├── renderer_3d.py     # PointCloudVisualizer — cv2 display with overlay
├── point_cloud.py     # 3D projection + voxel-downsampled accumulator + PLY export
├── requirements.txt   # Pinned dependencies
├── run.sh             # macOS / Linux launcher
└── run.bat            # Windows launcher
```

## Performance

| Stage | Typical latency |
|---|---|
| Camera capture | ~33 ms (30 fps) |
| MiDaS_small (CUDA) | ~10–25 ms |
| MiDaS_small (MPS) | ~30–60 ms |
| MiDaS_small (CPU) | ~150–300 ms |
| Display | <5 ms |
