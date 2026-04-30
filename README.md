# MedRoute AI — Emergency Vehicle Priority System v5.3

**Production-Grade Intelligent Traffic Signal Control for Emergency Vehicles**

MedRoute AI is an advanced, high-performance edge AI pipeline designed to detect ambulances in real-time and provide them with priority green corridors at traffic intersections. Powered by YOLOv8, OCR, and a robust 3-method voting architecture, it drastically minimizes false positives and seamlessly triggers traffic signal changes via Firebase Realtime Database. 

Version 5.3 introduces a complete multithreaded overhaul with **RTX-optimized zero-copy queues**, strict FPS protection, and an adaptive PriorityDropQueue to ensure zero ambulance frame drops even under extreme computational load.

---

## 🌟 Key Features

- **Robust 3-Method Voting System:** Validates detections using YOLO, OCR (text/symbol recognition), and Color/Siren analysis. Requires a 2/3 consensus to prevent false positives and system hijacking.
- **Advanced Pipeline Multithreading (v5.3):** 
  - **Zero-Copy Frame Queues:** Pre-allocates buffers to avoid expensive per-frame memory allocation.
  - **PriorityDropQueue:** Intelligently prioritizes ambulance frames (Priority 0) over normal frames (Priority 1) during traffic spikes.
  - Dedicated threads for Capture, Inference, Processing, Logging, and Firebase.
- **Hardware-Aware Optimizations:** Automatic FP16 inference, CUDA kernel warmups, and dynamic frame skipping for low-RAM/low-FPS conditions.
- **Automated Watchdog & Stability:** Built-in watchdog monitor that automatically restarts stalled threads or recovers from camera disconnections.
- **Developer Debugging (`SIMPLE_MODE`):** A bypass mode that drops all threads and runs sequentially for isolated debugging and playback speed control.
- **Traffic Congestion Management:** Dynamically evaluates traffic density and adjusts signal prioritization logic.
- **Web Dashboard:** Real-time visual interface mapping junction signals and ambulance alerts.

---

## 🏗️ System Architecture (v5.3 Threading Model)

MedRoute AI v5.3 utilizes a bounded, producer-consumer queue system ensuring thread safety and unblocked inference:

```mermaid
graph TD
    A["📷 Video Capture Thread"] -->|frame_queue| B["🧠 Inference Worker Thread"]
    B -->|processed_frame_queue (PriorityDrop)| C["⚙️ Processing Worker Thread"]
    
    subgraph "Inference Logic (Runs sequentially per frame)"
    B1["🔍 YOLO (FP16/Batch)"] --> B2["🗳️ Voting (OCR + Color)"]
    B2 --> B3["📌 ConfirmTracker (Temporal Smoothing)"]
    end
    B -.-> B1

    C -->|display_queue| D["🖥️ Main UI Loop (cv2.imshow)"]
    C -->|firebase_queue| E["☁️ Firebase Sender Thread"]
    C -->|logging_queue| F["📝 Async Logging Thread"]
```

---

## 📂 Core Project Structure

The project has been heavily modularized for enterprise maintainability:

```text
ASEP/
├── detect.py                # Main application entry point & Orchestrator
├── config.py                # Centralized configuration (thresholds, hardware flags)
├── pipeline_threads.py      # The 5 core asynchronous worker threads
├── queue_manager.py         # Custom queue implementations (DropOldest, PriorityDrop)
├── tracking/                # Tracking logic (Enhanced SORT tracker)
├── trackers.py              # ConfirmTracker and PerfMonitor
├── detection_methods.py     # Inference execution (YOLO, OCR, Color)
├── hud.py                   # OpenCV drawing utilities and metrics overlay
├── firebase_sender.py       # Firebase DB connection and writing logic
├── model_manager.py         # Dynamic model loading, validation, and fallback
├── watchdog.py              # Automated system recovery monitor
├── tools/                   # Validation, evaluation, and debug tools
├── dashboard/               # Real-time web dashboard (HTML/JS)
└── README.md                # Documentation
```

---

## 💻 Installation & Setup

MedRoute AI is designed to run across multiple environments including Windows, Linux, and Edge devices (like Jetson Nano).

### Prerequisites
- Python 3.10 or 3.11
- NVIDIA GPU (Highly Recommended, RTX series optimized)
- CUDA Toolkit 12.x & cuDNN
- Tesseract OCR (installed on the system)

### 1. Clone the Repository
```bash
git clone https://github.com/katharv59-hub/MedRoute-AI-v5.2.0.git
cd MedRoute-AI-v5.2.0
```

### 2. Install Dependencies

**For Windows / Linux (Ubuntu):**
```bash
python -m venv venv
# Windows
venv\Scripts\activate
# Linux/macOS
source venv/bin/activate

pip install --upgrade pip
pip install -r requirements.txt
```

### 3. Setup Environment Variables

Copy the example environment file and edit it:
```bash
# Windows
copy .env.example .env
```
Inside `.env`, configure your database path and performance mode:
```env
FIREBASE_KEY_PATH=serviceAccountKey.json
PERF_MODE=BALANCED   # Options: LOW, BALANCED, HIGH, EXTREME
```

### 4. Setup Firebase (Required for Green Corridors & Dashboard)
1. Create a project on [Firebase Console](https://console.firebase.google.com/).
2. Enable **Realtime Database**.
3. Generate a service account private key (`Project Settings > Service Accounts`).
4. Save the downloaded JSON file as `serviceAccountKey.json` in the root of the project.

### 5. Add Trained Model and Video Source
- Ensure your YOLOv8 weights (e.g., `best.pt`) are placed in the `models/` directory or the path defined by `MODEL_PATH` in `config.py`. The `model_manager.py` will auto-discover valid models.
- Place your test video (e.g., `test_ambulance.mp4`) in the project root or adjust `VIDEO_SOURCE` in `config.py`.

---

## 🚀 Quick Start

Launch the main pipeline using the provided batch script or via Python:

```bash
python detect.py
```

### Debugging with `SIMPLE_MODE`
If you are developing new detection methods and want to bypass the multithreading logic to avoid asynchronous complexities, enable `SIMPLE_MODE` in `config.py`:
```python
SIMPLE_MODE = True
```
This forces a sequential, single-threaded loop. You can also control video playback during `SIMPLE_MODE`:
- `[SPACE]` : Pause/Resume
- `[+]` / `[-]` : Increase or decrease playback speed
- `[T]` : Inject a fake test ambulance for Firebase testing

---

## ⚙️ Advanced Configuration (Performance Modes)

Adjust compute load dynamically by changing `PERF_MODE` in `config.py` or `.env`:

| Mode       | Resolution | Skip Frames | Best For |
|------------|------------|-------------|----------|
| **LOW**    | 416px      | High (skip 2)| CPU-only, low-end edge devices |
| **BALANCED**| 640px      | Medium (skip 1)| Standard deployment (Recommended) |
| **HIGH**   | 1280px     | Low (skip 0) | High-end GPUs (RTX 3060+) |

### Hardware Optimizations
Check `config.py` for RTX-specific flags:
- `USE_BATCH_INFERENCE = True` (Batches frames to maximize GPU utilization)
- `USE_GPU_WARMUP = True` (Prevents first-frame latency spikes)
- `USE_PRIORITY_QUEUE = True` (Drops empty frames instead of ambulance frames when overloaded)

---

## 🛠️ Fault Tolerance & Monitoring

- **Watchdog Recovery**: The pipeline threads monitor their own heartbeats. If the `InferenceWorkerThread` stalls for >5 seconds, it is automatically terminated and restarted without crashing the main program.
- **Memory Guards**: The system actively checks available RAM and increases `FRAME_SKIP` dynamically if system memory drops below 1.0 GB.
- **Log Files**: Logs are continuously written to the `logs/` directory. Check `system_metrics.json` for benchmark data (drop rates, average confidence).

---

## 👨‍💻 Author & License

**Author:** katharv59  
**Version:** 5.3  
**License:** Intended for academic, portfolio, and research purposes.
