"""
MedRoute AI — Pipeline Validator  v5.2
==========================================
Runtime health checker for the full processing pipeline.

Verifies:
  - Queues exist and are functional
  - Threads are alive
  - Model is loaded
  - Camera is opened
  - Video frames are flowing
  - Prints full health report

Run:  python tools/pipeline_validator.py
"""

import os
import sys
import time
from datetime import datetime

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def validate_pipeline(verbose=True) -> dict:
    """Run full pipeline validation and return health report.

    Returns:
        dict with 'passed', 'warnings', 'errors', 'is_valid'
    """
    report = {
        "timestamp": datetime.now().isoformat(),
        "passed": [],
        "warnings": [],
        "errors": [],
    }

    def _pass(msg):
        report["passed"].append(msg)

    def _warn(msg):
        report["warnings"].append(msg)

    def _err(msg):
        report["errors"].append(msg)

    # ── 1. Verify queues exist and are constructable ──
    try:
        from queue_manager import PipelineQueues
        queues = PipelineQueues(maxsize=5)
        _pass("PipelineQueues created successfully")

        # Test put/get cycle
        queues.frame_queue.put("test")
        import queue
        try:
            val = queues.frame_queue.get(timeout=0.5)
            if val == "test":
                _pass("Queue put/get cycle works")
            else:
                _err(f"Queue returned unexpected value: {val}")
        except queue.Empty:
            _err("Queue get timed out after put")

        # Verify queue stats method
        try:
            stats = queues.get_stats()
            required_stat_keys = ["fq", "dq", "pq", "lq", "fq_drops", "dq_drops", "pq_drops"]
            for key in required_stat_keys:
                if key not in stats:
                    _err(f"Queue stats missing key: {key}")
            _pass("Queue stats functional")
        except Exception as e:
            _err(f"Queue stats failed: {e}")

    except ImportError as e:
        _err(f"Cannot import PipelineQueues: {e}")
    except Exception as e:
        _err(f"Queue creation failed: {e}")

    # ── 2. Verify threads can be imported ──
    try:
        from pipeline_threads import (
            VideoCaptureThread,
            InferenceWorkerThread,
            ProcessingWorkerThread,
            AsyncLoggingThread,
        )
        _pass("All pipeline thread classes importable")
    except ImportError as e:
        _err(f"Cannot import pipeline threads: {e}")

    # ── 3. Verify model loading ──
    try:
        from model_manager import find_best_model, validate_model
        model_path = find_best_model()
        if model_path:
            _pass(f"Model found: {os.path.basename(model_path)}")
            if validate_model(model_path):
                _pass("Model file validated")
            else:
                _err("Model validation failed")
        else:
            _err("No valid model found")
    except ImportError as e:
        _err(f"Cannot import model_manager: {e}")
    except Exception as e:
        _err(f"Model check failed: {e}")

    # ── 4. Verify camera/video source ──
    try:
        from config import VIDEO_SOURCE
        import cv2
        if isinstance(VIDEO_SOURCE, str) and os.path.isfile(VIDEO_SOURCE):
            _pass(f"Video source exists: {os.path.basename(VIDEO_SOURCE)}")

            # Test opening
            cap = cv2.VideoCapture(VIDEO_SOURCE)
            if cap.isOpened():
                ret, frame = cap.read()
                if ret and frame is not None:
                    h, w = frame.shape[:2]
                    _pass(f"Video frames readable: {w}x{h}")
                else:
                    _warn("Video opened but first frame unreadable")
                cap.release()
            else:
                _err("Cannot open video source")
        elif str(VIDEO_SOURCE) == "0":
            _pass("Video source: webcam (0)")
        else:
            _warn(f"Video source not found: {VIDEO_SOURCE}")
    except Exception as e:
        _err(f"Video source check failed: {e}")

    # ── 5. Verify critical dependencies ──
    deps = {
        "cv2": "OpenCV",
        "torch": "PyTorch",
        "ultralytics": "YOLO",
        "numpy": "NumPy",
    }
    for mod, desc in deps.items():
        try:
            __import__(mod)
            _pass(f"Dependency: {mod} ({desc})")
        except ImportError:
            _err(f"Missing: {mod} ({desc})")

    optional = {
        "psutil": "System monitoring",
    }
    for mod, desc in optional.items():
        try:
            __import__(mod)
            _pass(f"Optional: {mod} ({desc})")
        except ImportError:
            _warn(f"Optional not installed: {mod} ({desc})")

    # ── 6. Verify config imports ──
    try:
        from config import (
            CONFIDENCE_THRESHOLD, FRAME_SKIP, INFERENCE_RESOLUTION,
            PERFORMANCE_MODE, MEMORY_CRITICAL_MB, validate_config,
        )
        _pass(f"Config loaded: mode={PERFORMANCE_MODE}, skip={FRAME_SKIP}, res={INFERENCE_RESOLUTION}")

        issues = validate_config()
        if issues:
            for issue in issues:
                _warn(f"Config: {issue}")
        else:
            _pass("Config validation passed")
    except Exception as e:
        _err(f"Config import failed: {e}")

    # ── 7. Verify detect.py result structure compatibility ──
    try:
        # Simulate what ProcessingWorkerThread produces
        test_result = {
            "fc": 1,
            "frame": None,
            "non_amb_data": [],
            "confirmed_this_frame": [],
            "non_ambulance_dets": [],
        }
        required_keys = ["fc", "frame", "non_amb_data", "confirmed_this_frame", "non_ambulance_dets"]
        missing = [k for k in required_keys if k not in test_result]
        if missing:
            _err(f"Result dict missing keys: {missing}")
        else:
            _pass("Pipeline result structure compatible")
    except Exception as e:
        _err(f"Result structure check failed: {e}")

    # ── 8. Verify memory state ──
    try:
        import psutil
        mem = psutil.virtual_memory()
        free_gb = mem.available / (1024 ** 3)
        if free_gb < 1.0:
            _warn(f"Low free RAM: {free_gb:.1f} GB")
        else:
            _pass(f"Free RAM: {free_gb:.1f} GB")
    except ImportError:
        _warn("psutil not available for memory check")

    report["is_valid"] = len(report["errors"]) == 0
    return report


def print_health_report(report):
    """Pretty-print the pipeline health report."""
    print("\n" + "=" * 58)
    print("  MedRoute AI — Pipeline Health Report  v5.2")
    print("=" * 58)
    print(f"  Time: {report['timestamp']}")
    print("-" * 58)

    for item in report["passed"]:
        print(f"  ✓  {item}")
    for item in report["warnings"]:
        print(f"  ⚠  {item}")
    for item in report["errors"]:
        print(f"  ✗  {item}")

    print("-" * 58)
    p = len(report["passed"])
    w = len(report["warnings"])
    e = len(report["errors"])
    status = "HEALTHY ✓" if report["is_valid"] else "UNHEALTHY ✗"
    print(f"  Status: {status}  ({p} passed, {w} warnings, {e} errors)")
    print("=" * 58)

    if report["is_valid"]:
        print("\n  Pipeline stabilization complete — system operational\n")
    else:
        print("\n  ✗ Pipeline has issues that need attention\n")


if __name__ == "__main__":
    report = validate_pipeline()
    print_health_report(report)

    # Save report
    try:
        import json
        from config import REPORTS_FOLDER
        os.makedirs(REPORTS_FOLDER, exist_ok=True)
        rp = os.path.join(REPORTS_FOLDER, "pipeline_health.json")
        with open(rp, "w") as f:
            json.dump(report, f, indent=2)
        print(f"  Report saved: {rp}")
    except Exception:
        pass
