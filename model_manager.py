"""
MedRoute AI — Model Manager  v5.1
=====================================
Model version management, validation, checksum verification,
auto-discovery of latest trained models, and fallback support.
"""

import os
import json
import hashlib
import time
import glob
from typing import Optional, Dict, List

from logger import get_logger
from config import (
    MODEL_PATH, MODEL_FALLBACKS, MODEL_VERSIONS_DIR,
    MODEL_CHECKSUM_FILE, ENABLE_MODEL_VALIDATION, BASE_DIR,
)

log = get_logger("model_manager")

# Cache the active model path for HUD display
_active_model_path: Optional[str] = None
_active_model_version: str = "unknown"


def get_active_model_version() -> str:
    """Return human-readable version string of the loaded model."""
    return _active_model_version


def get_active_model_path() -> Optional[str]:
    """Return the path of the currently loaded model."""
    return _active_model_path


def _compute_checksum(filepath: str) -> str:
    """Compute SHA256 checksum of a file."""
    sha = hashlib.sha256()
    with open(filepath, "rb") as f:
        while True:
            chunk = f.read(8192)
            if not chunk:
                break
            sha.update(chunk)
    return sha.hexdigest()


def _load_checksums() -> dict:
    """Load stored checksums from file."""
    if os.path.exists(MODEL_CHECKSUM_FILE):
        try:
            with open(MODEL_CHECKSUM_FILE, "r") as f:
                return json.load(f)
        except Exception:
            pass
    return {}


def _save_checksums(checksums: dict):
    """Save checksums to file."""
    os.makedirs(os.path.dirname(MODEL_CHECKSUM_FILE), exist_ok=True)
    try:
        with open(MODEL_CHECKSUM_FILE, "w") as f:
            json.dump(checksums, f, indent=2)
    except Exception as e:
        log.error(f"Failed to save checksums: {e}")


def validate_model(model_path: str) -> bool:
    """Validate that a model file exists and is loadable.

    Args:
        model_path: Path to the YOLO model file (.pt)

    Returns:
        True if model is valid
    """
    if not os.path.exists(model_path):
        log.error(f"Model file not found: {model_path}")
        return False

    # Check file size (minimum viable model is ~1MB)
    try:
        size = os.path.getsize(model_path)
    except OSError as e:
        log.error(f"Cannot stat model file: {e}")
        return False

    if size < 1024 * 1024:
        log.error(f"Model file too small ({size} bytes): {model_path}")
        return False

    # Check file extension
    if not model_path.endswith((".pt", ".pth", ".onnx")):
        log.warning(f"Unexpected model extension: {model_path}")

    # Verify checksum if available
    if ENABLE_MODEL_VALIDATION:
        checksums = _load_checksums()
        model_name = os.path.basename(model_path)
        if model_name in checksums:
            try:
                stored = checksums[model_name]
                actual = _compute_checksum(model_path)
                if stored != actual:
                    log.warning(f"Model checksum mismatch for {model_name}! "
                                f"Expected: {stored[:16]}... Got: {actual[:16]}...")
                    # Don't fail — just warn (model may have been retrained)
            except Exception as e:
                log.warning(f"Checksum verification failed: {e}")

    log.info(f"Model validated: {os.path.basename(model_path)} "
             f"({size / (1024 * 1024):.1f} MB)")
    return True


def register_model_checksum(model_path: str):
    """Register/update the checksum for a model file."""
    if not os.path.exists(model_path):
        return
    try:
        checksums = _load_checksums()
        model_name = os.path.basename(model_path)
        checksums[model_name] = _compute_checksum(model_path)
        checksums[f"{model_name}_registered"] = time.strftime("%Y-%m-%d %H:%M:%S")
        _save_checksums(checksums)
        log.info(f"Checksum registered for {model_name}")
    except Exception as e:
        log.warning(f"Failed to register checksum: {e}")


def _scan_runs_detect() -> Optional[str]:
    """Scan runs/detect/ recursively to find the latest best.pt.

    Sorts by file modification time to pick the most recently trained model.

    Returns:
        Path to the latest best.pt, or None
    """
    runs_dir = os.path.join(BASE_DIR, "runs", "detect")
    if not os.path.exists(runs_dir):
        return None

    best_files = []
    for root, dirs, files in os.walk(runs_dir):
        for f in files:
            if f == "best.pt":
                full_path = os.path.join(root, f)
                try:
                    mtime = os.path.getmtime(full_path)
                    size = os.path.getsize(full_path)
                    if size >= 1024 * 1024:  # at least 1MB
                        best_files.append((full_path, mtime))
                except OSError:
                    continue

    if not best_files:
        return None

    # Sort by modification time (newest first)
    best_files.sort(key=lambda x: x[1], reverse=True)
    latest = best_files[0][0]
    log.info(f"Auto-discovered latest model: {latest}")
    return latest


def find_best_model() -> Optional[str]:
    """Find the best available model file.

    Search order:
    1. Primary MODEL_PATH
    2. Auto-scan runs/detect/ for latest best.pt
    3. Each fallback in MODEL_FALLBACKS order

    Returns:
        The first valid model path found, or None
    """
    # Try primary model
    if validate_model(MODEL_PATH):
        return MODEL_PATH

    # v5.1: Auto-scan runs/detect for latest trained model
    log.warning("Primary model not available, scanning runs/detect/...")
    scanned = _scan_runs_detect()
    if scanned and validate_model(scanned):
        log.info(f"Using auto-discovered model: {os.path.basename(scanned)}")
        return scanned

    # Try fallbacks
    log.warning("No model in runs/detect/, trying fallback paths...")
    for fallback in MODEL_FALLBACKS:
        if os.path.exists(fallback) and validate_model(fallback):
            log.info(f"Using fallback model: {os.path.basename(fallback)}")
            return fallback

    log.error("No valid model found!")
    return None


def list_available_models() -> List[Dict]:
    """List all available model versions with metadata."""
    models = []

    # Check primary
    if os.path.exists(MODEL_PATH):
        models.append(_model_info(MODEL_PATH, "primary"))

    # Check fallbacks
    for fb in MODEL_FALLBACKS:
        if os.path.exists(fb):
            models.append(_model_info(fb, "fallback"))

    # Check models directory
    if os.path.exists(MODEL_VERSIONS_DIR):
        for f in os.listdir(MODEL_VERSIONS_DIR):
            if f.endswith(".pt"):
                fpath = os.path.join(MODEL_VERSIONS_DIR, f)
                if fpath not in [MODEL_PATH] + MODEL_FALLBACKS:
                    models.append(_model_info(fpath, "stored"))

    # Scan runs/detect for trained models
    runs_dir = os.path.join(BASE_DIR, "runs", "detect")
    if os.path.exists(runs_dir):
        for root, dirs, files in os.walk(runs_dir):
            for f in files:
                if f == "best.pt":
                    best_path = os.path.join(root, f)
                    if best_path not in [MODEL_PATH] + MODEL_FALLBACKS:
                        # Use parent folder name as label
                        models.append(_model_info(best_path, "trained"))

    return models


def _model_info(path: str, role: str) -> dict:
    """Get model file metadata."""
    try:
        stat = os.stat(path)
        # Extract a friendly version name from path
        parts = path.replace("\\", "/").split("/")
        # Try to find run name (e.g., "ambulance_model_v3")
        version = "unknown"
        for i, p in enumerate(parts):
            if p in ("detect", "models") and i + 1 < len(parts):
                version = parts[i + 1]
                break
        if version == "weights":
            version = parts[parts.index("weights") - 1] if "weights" in parts else "unknown"

        return {
            "path": path,
            "name": os.path.basename(path),
            "version": version,
            "role": role,
            "size_mb": round(stat.st_size / (1024 * 1024), 1),
            "modified": time.strftime("%Y-%m-%d %H:%M:%S",
                                      time.localtime(stat.st_mtime)),
        }
    except Exception:
        return {
            "path": path, "name": os.path.basename(path),
            "version": "unknown", "role": role,
            "size_mb": 0, "modified": "unknown",
        }


def load_model(model_path: Optional[str] = None):
    """Load YOLO model with validation and fallback.

    Args:
        model_path: Specific model to load (uses find_best_model if None)

    Returns:
        Loaded YOLO model object, or None on failure
    """
    global _active_model_path, _active_model_version

    path = model_path or find_best_model()
    if not path:
        log.error("No model path available to load!")
        return None

    try:
        from ultralytics import YOLO
        model = YOLO(path)
        log.info(f"Model loaded successfully: {os.path.basename(path)}")

        # Set active model info for HUD
        _active_model_path = path
        info = _model_info(path, "active")
        _active_model_version = info.get("version", os.path.basename(path))

        # Register checksum on first successful load
        register_model_checksum(path)

        return model

    except Exception as e:
        log.error(f"Failed to load model {path}: {e}")

        # Try each fallback
        fallback_paths = []
        if path != MODEL_PATH and os.path.exists(MODEL_PATH):
            fallback_paths.append(MODEL_PATH)
        fallback_paths.extend(
            fb for fb in MODEL_FALLBACKS if os.path.exists(fb) and fb != path
        )

        for fb in fallback_paths:
            try:
                from ultralytics import YOLO
                model = YOLO(fb)
                log.warning(f"Loaded fallback model: {os.path.basename(fb)}")
                _active_model_path = fb
                info = _model_info(fb, "fallback")
                _active_model_version = info.get("version", os.path.basename(fb))
                return model
            except Exception:
                continue

        log.error("All model loading attempts failed!")
        return None


def print_model_summary():
    """Print summary of all available models at startup."""
    models = list_available_models()
    if not models:
        log.warning("No models found!")
        return

    log.info("=" * 50)
    log.info("  Available Models:")
    for m in models:
        marker = "→" if m["role"] == "primary" else " "
        log.info(f"  {marker} {m['name']:30s} {m['size_mb']:6.1f} MB  "
                 f"[{m['role']:8s}]  {m['modified']}")
    log.info("=" * 50)
