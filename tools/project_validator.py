"""
MedRoute AI — Project Structure Validator  v5.1
==================================================
Verifies that the project is correctly set up:
- Required directories exist
- Model file exists
- Logs directory exists
- Config values are valid
- Dependencies are available

Run:  python tools/project_validator.py
"""

import os, sys, json
from datetime import datetime

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def validate_project() -> dict:
    """Run full project structure validation.

    Returns:
        Report dict with 'passed', 'warnings', 'errors' lists
    """
    from config import (
        BASE_DIR, LOG_DIR, MODEL_PATH, MODEL_FALLBACKS,
        DATASET_YAML, REPORTS_FOLDER, VIOLATIONS_FOLDER,
        EXPORTS_FOLDER, SERVICE_ACCOUNT_KEY, validate_config,
    )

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

    # ── Required directories ──
    required_dirs = {
        "logs": LOG_DIR,
        "reports": REPORTS_FOLDER,
        "violations": VIOLATIONS_FOLDER,
        "exports": EXPORTS_FOLDER,
        "tools": os.path.join(BASE_DIR, "tools"),
        "tracking": os.path.join(BASE_DIR, "tracking"),
        "utils": os.path.join(BASE_DIR, "utils"),
    }
    for name, path in required_dirs.items():
        if os.path.exists(path):
            _pass(f"Directory exists: {name}/")
        else:
            try:
                os.makedirs(path, exist_ok=True)
                _warn(f"Created missing directory: {name}/")
            except Exception:
                _err(f"Cannot create directory: {name}/ ({path})")

    # ── Model file ──
    model_found = False
    if os.path.exists(MODEL_PATH):
        sz = os.path.getsize(MODEL_PATH)
        if sz > 1024 * 1024:
            _pass(f"Primary model found: {os.path.basename(MODEL_PATH)} ({sz/(1024*1024):.1f} MB)")
            model_found = True
        else:
            _warn(f"Primary model too small: {sz} bytes")
    else:
        _warn(f"Primary model not found: {MODEL_PATH}")

    if not model_found:
        for fb in MODEL_FALLBACKS:
            if os.path.exists(fb):
                _pass(f"Fallback model found: {os.path.basename(fb)}")
                model_found = True
                break

    # Scan runs/detect
    if not model_found:
        runs_dir = os.path.join(BASE_DIR, "runs", "detect")
        if os.path.exists(runs_dir):
            for root, dirs, files in os.walk(runs_dir):
                if "best.pt" in files:
                    _pass(f"Trained model found: {os.path.join(root, 'best.pt')}")
                    model_found = True
                    break

    if not model_found:
        _err("No valid model file found!")

    # ── Required source files ──
    required_files = [
        "detect.py", "config.py", "logger.py", "model_manager.py",
        "detection_stabilizer.py", "detection_methods.py", "hud.py",
        "gpu_utils.py", "camera_utils.py", "watchdog.py", "fp_logger.py",
        "trackers.py", "lane_utils.py",
    ]
    for f in required_files:
        path = os.path.join(BASE_DIR, f)
        if os.path.exists(path):
            _pass(f"Source file: {f}")
        else:
            _err(f"Missing source file: {f}")

    # ── Package init files ──
    for pkg in ["tools", "tracking", "utils"]:
        init = os.path.join(BASE_DIR, pkg, "__init__.py")
        if not os.path.exists(init):
            try:
                with open(init, "w") as fp:
                    fp.write(f"# {pkg} package\n")
                _warn(f"Created missing {pkg}/__init__.py")
            except Exception:
                _err(f"Cannot create {pkg}/__init__.py")

    # ── Config validation ──
    config_issues = validate_config()
    if config_issues:
        for issue in config_issues:
            _warn(f"Config: {issue}")
    else:
        _pass("Configuration values are valid")

    # ── Firebase key ──
    if SERVICE_ACCOUNT_KEY and os.path.exists(str(SERVICE_ACCOUNT_KEY)):
        _pass("Firebase service account key found")
    else:
        _warn("Firebase key not configured (Firebase features disabled)")

    # ── Dependencies ──
    deps = {
        "ultralytics": "YOLO inference",
        "cv2": "OpenCV video processing",
        "torch": "PyTorch backend",
        "numpy": "Array operations",
    }
    for mod, desc in deps.items():
        try:
            __import__(mod)
            _pass(f"Dependency: {mod} ({desc})")
        except ImportError:
            _err(f"Missing dependency: {mod} ({desc})")

    optional_deps = {
        "psutil": "System monitoring",
        "easyocr": "OCR detection",
        "firebase_admin": "Firebase integration",
        "dotenv": "Environment variables",
    }
    for mod, desc in optional_deps.items():
        try:
            __import__(mod)
            _pass(f"Optional: {mod} ({desc})")
        except ImportError:
            _warn(f"Optional not installed: {mod} ({desc})")

    # ── Dataset ──
    if os.path.exists(DATASET_YAML):
        _pass(f"Dataset config: {os.path.basename(DATASET_YAML)}")
    else:
        _warn("Dataset YAML not found (training not available)")

    # ── Video files ──
    mp4s = [f for f in os.listdir(BASE_DIR) if f.endswith(".mp4")]
    if mp4s:
        _pass(f"Video files found: {len(mp4s)}")
    else:
        _warn("No .mp4 video files found in project root")

    report["is_valid"] = len(report["errors"]) == 0
    return report


def print_report(report):
    """Pretty-print the validation report."""
    print("\n" + "=" * 55)
    print("  MedRoute AI — Project Validator v5.1")
    print("=" * 55)

    for item in report["passed"]:
        print(f"  ✓  {item}")
    for item in report["warnings"]:
        print(f"  ⚠  {item}")
    for item in report["errors"]:
        print(f"  ✗  {item}")

    print("-" * 55)
    p, w, e = len(report["passed"]), len(report["warnings"]), len(report["errors"])
    status = "PASS ✓" if report["is_valid"] else "FAIL ✗"
    print(f"  Result: {status}  ({p} passed, {w} warnings, {e} errors)")
    print("=" * 55)


if __name__ == "__main__":
    report = validate_project()
    print_report(report)

    # Save report
    try:
        from config import REPORTS_FOLDER
        os.makedirs(REPORTS_FOLDER, exist_ok=True)
        rp = os.path.join(REPORTS_FOLDER, "project_validation.json")
        with open(rp, "w") as f:
            json.dump(report, f, indent=2)
        print(f"\n  Report saved: {rp}")
    except Exception:
        pass
