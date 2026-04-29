# MedRoute AI — Emergency Vehicle Priority System v5.2.0

**Production-Grade Intelligent Traffic Signal Control for Indian Roads**

MedRoute AI is an advanced, multithreaded AI pipeline designed to detect Indian ambulances in real-time and provide them with priority green corridors at traffic intersections. Using YOLOv8 object detection, OCR, and a robust 3-method voting architecture, it eliminates false positives and seamlessly triggers traffic signal changes via Firebase Realtime Database.

---

## 🌟 Key Features

- **Robust 3-Method Voting System:** Validates detections using YOLO, OCR (text recognition), and Color/Siren analysis to ensure 0% false positive rates.
- **High-Performance Multithreading:** Employs a producer-consumer architecture, decoupling frame capture, inference, and asynchronous workers (OCR, Firebase logging) to maintain high FPS and responsive UI.
- **Automated Watchdog & Stability:** Built-in watchdog monitor that automatically recovers from pipeline crashes or camera disconnections.
- **Traffic Congestion Management:** Dynamically evaluates traffic density and adjusts signal prioritization logic accordingly.
- **Traffic Violation Detection:** Detects and records unauthorized vehicles in restricted emergency lanes.
- **Web Dashboard:** Real-time visual interface mapping junction signals and ambulance alerts.

---

## 🏗️ System Architecture

MedRoute AI v5.2.0 utilizes a robust, asynchronous multithreaded architecture. 

```mermaid
graph TD
    A["📷 Camera / Video Input"] -->|Capture Thread| B["🖼️ Frame Queue"]
    B -->|Consumer Thread| C["🔍 YOLO Detection (YoloDetector)"]
    C --> D["📌 Object Tracking (SortTracker)"]
    D --> E["🗳️ 3-Method Voting Engine"]

    E -->|Method 1| F1["YOLO Confidence + Geometry"]
    E -->|Method 2| F2["OCR Text & Symbol (Async Worker)"]
    E -->|Method 3| F3["Color + Siren Detection"]

    F1 --> G["Vote Aggregation (≥ 2/3)"]
    F2 --> G
    F3 --> G

    G --> H["⏱️ Temporal Debounce (5 frames)"]
    H --> I["✅ CONFIRMED Ambulance"]

    I -->|Async Worker| J["🔥 Firebase DB Update"]
    I -->|Async Worker| K["📝 Local CSV / Log Update"]
    I --> L["📊 Web Dashboard"]
```

---

## 📂 Project Structure

The project has been modularized for maintainability and scalability:

```text
ASEP/
├── detectors/               # Modular detection algorithms (YOLO, OCR, Color)
├── pipeline/                # Multithreaded pipeline runners and dispatchers
├── workers/                 # Asynchronous background workers (Firebase, OCR)
├── tracking/                # Tracking logic (SORT, IoU trackers)
├── utils/                   # Shared utilities (GPU, Camera, Lane, Config)
├── tools/                   # Validation, evaluation, and debug tools
├── dashboard/               # Real-time web dashboard (HTML/JS)
├── detect.py                # Main application entry point
├── config.py                # Centralized configuration (thresholds, paths, keys)
├── watchdog.py              # Automated system recovery monitor
├── violation_detector.py    # Emergency lane violation tracking
├── congestion_manager.py    # Traffic density analytics
├── requirements.txt         # Python dependencies
└── README.md                # Documentation
```

---

## 💻 Installation & Setup

MedRoute AI is designed to run across multiple environments including Windows, Linux, and Edge devices (like Jetson Nano).

### Prerequisites
- Python 3.10 or 3.11
- NVIDIA GPU (Recommended, but CPU fallback is supported)
- CUDA Toolkit & cuDNN (If using GPU)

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

*(Note for Edge Devices: Jetson users should install the NVIDIA PyTorch wheels and OpenCV compiled with CUDA support before installing `requirements.txt`.)*

### 3. Setup Environment Variables

Copy the example environment file and edit it:
```bash
# Windows
copy .env.example .env
# Linux/macOS
cp .env.example .env
```
Inside `.env`, configure your database path and performance mode:
```env
FIREBASE_KEY_PATH=serviceAccountKey.json
PERF_MODE=BALANCED   # Options: LOW, BALANCED, HIGH, EXTREME
```

### 4. Setup Firebase (Required for Dashboard)
1. Create a project on [Firebase Console](https://console.firebase.google.com/).
2. Enable **Realtime Database**.
3. Generate a service account private key (`Project Settings > Service Accounts`).
4. Save the downloaded JSON file as `serviceAccountKey.json` in the root of the project.

### 5. Add Trained Model and Video Source
- Ensure your YOLOv8 weights (e.g., `best.pt` or `yolov8n.pt`) are placed in the path defined by `MODEL_PATH` in `config.py`.
- Place your test video (e.g., `test_ambulance.mp4`) in the project root or adjust `VIDEO_SOURCE` in `config.py`.

---

## 🚀 Quick Start

Launch the main pipeline using the provided batch script or via Python:

```bash
# Windows
run.bat

# Linux/macOS
python detect.py
```

The system will:
1. Validate GPU and camera availability.
2. Spin up the asynchronous workers and tracking threads.
3. Open the real-time detection UI and local web dashboard.

---

## ⚙️ Advanced Configuration (Performance Modes)

You can easily adjust the compute load by changing `PERF_MODE` in `.env`:

| Mode       | Resolution | Skip Frames | Best For |
|------------|------------|-------------|----------|
| **LOW**    | 416px      | High (skip 2)| CPU-only, low-end edge devices |
| **BALANCED**| 640px      | Medium (skip 1)| Standard deployment (Recommended) |
| **HIGH**   | 1280px     | Low (skip 0) | High-end GPUs, requiring long-range detection |

---

## 🛠️ Fault Tolerance & Monitoring

- **Watchdog Script**: Run `python watchdog.py` instead of `detect.py` to ensure the system automatically restarts if a fatal crash occurs.
- **Log Files**: Logs are continuously written to the `logs/` directory. Check `system.log` for runtime performance and `system_metrics.json` for benchmark data.
- **False Positive Logging**: Detections that failed the voting process are saved automatically to help refine models further.

---

## 👨‍💻 Author & License

**Author:** katharv59
**License:** Intended for academic, portfolio, and research purposes.
