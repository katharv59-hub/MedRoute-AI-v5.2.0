"""
MedRoute AI — Emergency Vehicle Priority System
===================================================
Central Configuration File  •  v5.2 Production
"""

import os
from dotenv import load_dotenv

load_dotenv()

# ============ PATHS ============
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET_YAML = os.path.join(BASE_DIR, "dataset_merged", "data.yaml")
LOG_DIR = os.path.join(BASE_DIR, "logs")
SERVICE_ACCOUNT_KEY = os.getenv("FIREBASE_KEY_PATH")

# ---------- Base Training Model ----------
BASE_MODEL = os.path.join(BASE_DIR, "models", "yolov8s.pt")
if not os.path.exists(BASE_MODEL):
    BASE_MODEL = "yolov8n.pt"

# ---------- Inference Model ----------
MODEL_PATH = os.path.join(
    BASE_DIR, "runs", "detect", "runs", "detect",
    "ambulance_model_v3-2", "weights", "best.pt"
)

MODEL_FALLBACKS = [
    os.path.join(BASE_DIR, "runs", "detect", "runs", "detect",
                 "ambulance_model_v2", "weights", "best.pt"),
    os.path.join(BASE_DIR, "yolo26n.pt"),
    os.path.join(BASE_DIR, "yolov8n.pt"),
]

if not SERVICE_ACCOUNT_KEY:
    print("[WARN] FIREBASE_KEY_PATH not set in .env — Firebase disabled.")

# ============ VIDEO SOURCE ============
_video_candidates = [
    os.path.join(BASE_DIR, "Test_67.mp4"),
    os.path.join(BASE_DIR, "TEST_67.mp4"),
    os.path.join(BASE_DIR, "test_67.mp4"),
]
VIDEO_SOURCE = next(
    (p for p in _video_candidates if os.path.exists(p)),
    os.path.join(BASE_DIR, "Test_67.mp4"),
)

# ============================================================
#  PERFORMANCE MODES
# ============================================================
_MODES = {
    "LOW": {
        "INFERENCE_RESOLUTION": 320,
        "FRAME_SKIP": 1,
        "OCR_EVERY_N_FRAMES": 50,
        "FIREBASE_MIN_INTERVAL_S": 8.0,
        "DISPLAY_WINDOW": True,
        "FPS_LOG_INTERVAL": 30,
    },
    "BALANCED": {
        "INFERENCE_RESOLUTION": 640,
        "FRAME_SKIP": 1,
        "OCR_EVERY_N_FRAMES": 8,
        "FIREBASE_MIN_INTERVAL_S": 2.0,
        "DISPLAY_WINDOW": True,
        "FPS_LOG_INTERVAL": 50,
    },
    "HIGH": {
        "INFERENCE_RESOLUTION": 1280,
        "FRAME_SKIP": 1,
        "OCR_EVERY_N_FRAMES": 3,
        "FIREBASE_MIN_INTERVAL_S": 0.5,
        "DISPLAY_WINDOW": True,
        "FPS_LOG_INTERVAL": 100,
    },
}

PERFORMANCE_MODE = os.getenv("PERF_MODE", "BALANCED").upper()
if PERFORMANCE_MODE not in _MODES:
    PERFORMANCE_MODE = "BALANCED"

_cfg = _MODES[PERFORMANCE_MODE]

INFERENCE_RESOLUTION = _cfg["INFERENCE_RESOLUTION"]
FRAME_SKIP = _cfg["FRAME_SKIP"]
OCR_EVERY_N_FRAMES = _cfg["OCR_EVERY_N_FRAMES"]
FIREBASE_MIN_INTERVAL_S = _cfg["FIREBASE_MIN_INTERVAL_S"]
DISPLAY_WINDOW = _cfg["DISPLAY_WINDOW"]
FPS_LOG_INTERVAL = _cfg["FPS_LOG_INTERVAL"]

# Legacy alias
FRAME_RESIZE = INFERENCE_RESOLUTION

# NOTE: Auto-tune DISABLED — was overriding VIDEO_PLAYBACK_SPEED
# _auto_tune_performance() removed intentionally

# ============================================================
#  DETECTION — Core Thresholds
# ============================================================
CONFIDENCE_THRESHOLD = 0.50
VOTING_THRESHOLD = 2
USE_GPU = True
TRACKER_TYPE = "CSRT"

MIN_BOX_AREA_RATIO = 0.005
MAX_BOX_AREA_RATIO = 0.50
MIN_ASPECT_RATIO = 0.8
MIN_BOX_PX = 40
MAX_BOX_PX = 2000

CONFIRM_FRAMES = 2

RED_CROSS_MIN_SOLIDITY = 0.35
RED_CROSS_MAX_SOLIDITY = 0.75
RED_CROSS_MIN_AREA = 0.005

AMBULANCE_KEYWORDS = [
    "AMBULANCE", "ECNALUBMA",
    "108",
    "EMERGENCY", "YCNEGRME",
    "HOSPITAL",
]

# ============================================================
#  WEIGHTED VOTING SYSTEM
# ============================================================
VOTE_WEIGHT_YOLO = 0.50
VOTE_WEIGHT_OCR = 0.30
VOTE_WEIGHT_COLOR = 0.20
VOTE_YOLO_HC_BONUS = 0.15
WEIGHTED_VOTE_THRESHOLD = 0.60

# ============================================================
#  DETECTION STABILIZATION
# ============================================================
TEMPORAL_WINDOW = 8
CONFIDENCE_DECAY_RATE = 0.10
CONFIDENCE_REMOVE_THRESHOLD = 0.25
DETECTION_COOLDOWN_FRAMES = 5
DUPLICATE_IOU_THRESHOLD = 0.70
STATIC_OBJECT_FRAMES = 30
STATIC_OBJECT_IOU = 0.95

ADAPTIVE_CONF_ENABLED = True
ADAPTIVE_CONF_SMALL_BOOST = 0.10
ADAPTIVE_CONF_LARGE_BOOST = 0.05

# ============================================================
#  TRACKING
# ============================================================
SORT_MAX_AGE = 30
SORT_MIN_HITS = 3
SORT_IOU_THRESHOLD = 0.3
TRACK_HISTORY_LENGTH = 60
MAX_SPEED_KMH = 200
SPEED_JUMP_THRESHOLD = 80

# ============================================================
#  FALSE POSITIVE MANAGEMENT
# ============================================================
DEBUG_MODE = os.getenv("DEBUG_MODE", "0") == "1"
DEBUG_PERFORMANCE = True
SAVE_FALSE_POSITIVES = DEBUG_MODE
FP_SAVE_DIR = os.path.join(LOG_DIR, "false_positives")
FP_LOG_FILE = os.path.join(LOG_DIR, "false_positives.csv")
FP_MAX_SAVED = 500

# ============================================================
#  MODEL MANAGEMENT
# ============================================================
MODEL_VERSIONS_DIR = os.path.join(BASE_DIR, "models")
MODEL_CHECKSUM_FILE = os.path.join(BASE_DIR, "models", "checksums.json")
ENABLE_MODEL_VALIDATION = True

# ============================================================
#  FIREBASE
# ============================================================
FIREBASE_URL = "https://ev-priority-sys-001-default-rtdb.asia-southeast1.firebasedatabase.app/"
GREEN_CORRIDOR_DURATION = 60
AUTO_RESET_ENABLED = True
FIREBASE_RETRY_ATTEMPTS = 3
FIREBASE_RETRY_BASE_DELAY = 0.5
FIREBASE_CONF_CHANGE_MIN = 0.05

# ============================================================
#  JUNCTIONS
# ============================================================
JUNCTIONS = {
    "J1": VIDEO_SOURCE,
}
ALL_JUNCTION_IDS = list(JUNCTIONS.keys())

CAMERA_CONFIGS = {}

# ============================================================
#  FAULT TOLERANCE
# ============================================================
CAMERA_FAIL_THRESHOLD = 5
CAMERA_RECONNECT_TRIES = 3
CAMERA_RECONNECT_DELAY = 2.0
WATCHDOG_INTERVAL_S = 5.0
WATCHDOG_THREAD_TIMEOUT_S = 30.0
FROZEN_FRAME_THRESHOLD = 10
MAX_MEMORY_MB = 4096
FPS_WARNING_THRESHOLD = 5.0

# ============================================================
#  PIPELINE QUEUES
# ============================================================
FRAME_QUEUE_SIZE = 4
FIREBASE_QUEUE_SIZE = 32
OCR_QUEUE_SIZE = 8
CACHE_EXPIRY_SECONDS = 30.0
MAX_QUEUE_SIZE = 64
MAX_FRAME_DROP_RATE = 0.30
MEMORY_CRITICAL_MB = 6144

# ============================================================
#  STATISTICS
# ============================================================
METRICS_SAVE_INTERVAL = 100

# ============================================================
#  TRAINING
# ============================================================
TRAIN_EPOCHS = 60
TRAIN_BATCH = 16
TRAIN_PATIENCE = 20
TRAIN_WORKERS = 4
TRAIN_AMP = True

AUGMENTATION = {
    "hsv_h": 0.015, "hsv_s": 0.7, "hsv_v": 0.4,
    "degrees": 10.0, "translate": 0.1, "scale": 0.5,
    "fliplr": 0.5, "mosaic": 1.0, "mixup": 0.1,
    "copy_paste": 0.1,
}

# ============================================================
#  SYSTEM IDENTITY
# ============================================================
VERSION = "5.2.0"
SYSTEM_NAME = "MedRoute AI"
LOCATION = "India"

# ============================================================
#  SPEED ESTIMATION
# ============================================================
PIXELS_PER_METER = 8
SPEED_SMOOTHING_FRAMES = 5
SPEED_MIN_DISPLAY_KMH = 5

# ============================================================
#  CONGESTION THRESHOLDS
# ============================================================
CONGESTION_LOW = 5
CONGESTION_HIGH = 10

# ============================================================
#  TRAFFIC LAW ENFORCEMENT (v4.0+)
# ============================================================
USE_VIOLATION_DETECTION = False
USE_VEHICLE_DATABASE = False
USE_AMBULANCE_HISTORY = False
USE_TRAFFIC_ANALYTICS = False
USE_WATCHLIST = False
USE_SMART_CONGESTION = False
USE_DAILY_REPORTS = True
VIOLATION_IMAGE_SAVE = True

VIOLATIONS_FOLDER = os.path.join(BASE_DIR, "violations")
REPORTS_FOLDER = os.path.join(BASE_DIR, "reports")
EXPORTS_FOLDER = os.path.join(BASE_DIR, "exports")

PLATE_OCR_CONFIDENCE = 0.3
PLATE_CROP_BOTTOM_RATIO = 0.35
VIOLATION_COOLDOWN_S = 10.0
VIOLATION_CONFIDENCE_SCORE = True

VEHICLE_DB_UPDATE_INTERVAL_S = 2.0
VEHICLE_CLASSES = {
    "car": ["car", "sedan", "suv"],
    "truck": ["truck", "bus", "lorry"],
    "bike": ["motorcycle", "bike", "scooter"],
    "auto": ["auto", "rickshaw"],
    "ambulance": ["ambulance"],
}

ANALYTICS_INTERVAL_S = 5.0
PEAK_HOURS = [(8, 10), (17, 20)]
WATCHLIST_AUTO_ADD_THRESHOLD = 3

MIN_GREEN_TIME_S = 15
MAX_GREEN_TIME_S = 60
GREEN_TIME_PER_VEHICLE = 5

CORRIDOR_ETA_ENABLED = True
CORRIDOR_PRECLEAR_DISTANCE_M = 200
CORRIDOR_MAX_EXTEND_S = 30
CORRIDOR_MULTI_AMBULANCE = True

REPORT_TIME = "00:00"

# ============================================================
#  FIREBASE PATHS
# ============================================================
FB_PATH_JUNCTIONS = "/junctions"
FB_PATH_HISTORY = "/history"
FB_PATH_VIOLATIONS = "/violations"
FB_PATH_VEHICLES = "/vehicles"
FB_PATH_AMBULANCE_HIST = "/ambulance_history"
FB_PATH_AMBULANCE_STATS = "/ambulance_stats"
FB_PATH_TRAFFIC = "/traffic_analytics"
FB_PATH_WATCHLIST = "/watchlist"
FB_PATH_WATCHLIST_ALERTS = "/watchlist_alerts"
FB_PATH_SIGNAL_TIMINGS = "/signal_timings"
FB_PATH_REPORTS = "/reports"
FB_PATH_SYSTEM = "/system"

# ============================================================
#  SIMULATION
# ============================================================
SIMULATION_MODE = os.getenv("SIM_MODE", "0") == "1"
STRESS_TEST_FPS = 60
STRESS_TEST_DURATION_S = 300

# ============================================================
#  DYNAMIC PERFORMANCE MODE SWITCHING
# ============================================================
def switch_performance_mode(mode: str) -> bool:
    global PERFORMANCE_MODE, INFERENCE_RESOLUTION, FRAME_SKIP
    global OCR_EVERY_N_FRAMES, FIREBASE_MIN_INTERVAL_S
    global DISPLAY_WINDOW, FPS_LOG_INTERVAL, FRAME_RESIZE
    mode = mode.upper()
    if mode not in _MODES:
        return False
    cfg = _MODES[mode]
    PERFORMANCE_MODE = mode
    INFERENCE_RESOLUTION = cfg["INFERENCE_RESOLUTION"]
    FRAME_SKIP = cfg["FRAME_SKIP"]
    OCR_EVERY_N_FRAMES = cfg["OCR_EVERY_N_FRAMES"]
    FIREBASE_MIN_INTERVAL_S = cfg["FIREBASE_MIN_INTERVAL_S"]
    DISPLAY_WINDOW = cfg["DISPLAY_WINDOW"]
    FPS_LOG_INTERVAL = cfg["FPS_LOG_INTERVAL"]
    FRAME_RESIZE = INFERENCE_RESOLUTION
    return True

# ============================================================
#  STARTUP VALIDATION
# ============================================================
def validate_config() -> list:
    issues = []
    if not (0.0 < CONFIDENCE_THRESHOLD <= 1.0):
        issues.append(f"CONFIDENCE_THRESHOLD={CONFIDENCE_THRESHOLD} out of (0,1]")
    if not (0.0 < WEIGHTED_VOTE_THRESHOLD <= 1.0):
        issues.append(f"WEIGHTED_VOTE_THRESHOLD={WEIGHTED_VOTE_THRESHOLD} out of (0,1]")
    if FRAME_SKIP < 1:
        issues.append(f"FRAME_SKIP={FRAME_SKIP} must be >= 1")
    if CONFIRM_FRAMES < 1:
        issues.append(f"CONFIRM_FRAMES={CONFIRM_FRAMES} must be >= 1")
    if TEMPORAL_WINDOW < CONFIRM_FRAMES:
        issues.append(f"TEMPORAL_WINDOW should be >= CONFIRM_FRAMES")
    weight_sum = VOTE_WEIGHT_YOLO + VOTE_WEIGHT_OCR + VOTE_WEIGHT_COLOR
    if abs(weight_sum - 1.0) > 0.01:
        issues.append(f"Vote weights sum to {weight_sum:.2f}, expected ~1.0")
    if not os.path.exists(LOG_DIR):
        try:
            os.makedirs(LOG_DIR, exist_ok=True)
        except Exception:
            issues.append(f"Cannot create LOG_DIR: {LOG_DIR}")
    return issues

# ============================================================
#  TEST MODE
#  Set TEST_MODE = False for production
# ============================================================
TEST_MODE = True
TEST_SIMULATE_AMBULANCE = True
TEST_INJECT_EVERY_N_FRAMES = 150

# ============================================================
#  VIDEO PLAYBACK SPEED
#  1.0 = normal speed, 0.5 = half, 0.25 = quarter
#  Press + / - during playback to adjust
# ============================================================
VIDEO_PLAYBACK_SPEED = 0.5
VIDEO_FRAME_DELAY_MS = 30

# ============================================================
#  SIMPLE MODE
#  True = direct main-loop detection (no threads, no drops)
#  False = multi-threaded pipeline (v5.3 optimized)
# ============================================================
SIMPLE_MODE = True

# ============================================================
#  PIPELINE — RTX 4050 Optimizations (v5.3)
# ============================================================
USE_BATCH_INFERENCE = False    # batch N frames for GPU efficiency
BATCH_SIZE = 2                 # frames per batch (when enabled)
USE_GPU_WARMUP = True          # warm up CUDA kernels before main loop
USE_PRIORITY_QUEUE = True      # ambulance frames get priority in queue

# ── Inference optimization ──
INFERENCE_IOU = 0.45           # NMS IOU threshold
INFERENCE_MAX_DET = 20         # max detections per frame
USE_AGNOSTIC_NMS = True        # class-agnostic NMS
USE_MULTISCALE = False         # multi-scale detection (slower but better for far)

# ── Threading ──
USE_DEDICATED_FIREBASE_THREAD = True
USE_OCR_THREAD_POOL = True
OCR_THREAD_POOL_SIZE = 2
USE_ZERO_COPY_FRAMES = True

# ── Detection quality ──
USE_TEMPORAL_ENSEMBLE = True
TEMPORAL_ENSEMBLE_FRAMES = 5
USE_LANE_CONFIDENCE_BOOST = True
LANE_BOOST_VALUE = 0.05
LANE_BOOST_MIN_FRAMES = 3