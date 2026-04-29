"""
MedRoute AI — Traffic Violation Detector  v5.0
================================================
Detects multiple violation types:
- Green corridor breach (vehicle in RED lane during ambulance corridor)
- Speed violations (exceeding speed limit)
- Wrong-lane violations

Features:
- Crops vehicle bbox, runs EasyOCR for plate reading
- Violation confidence scoring
- Saves violation records to Firebase + local images
"""

import cv2
import os
import re
import time
import datetime
import threading

from logger import get_logger
from config import (
    VIOLATIONS_FOLDER, VIOLATION_IMAGE_SAVE,
    PLATE_OCR_CONFIDENCE, PLATE_CROP_BOTTOM_RATIO,
    VIOLATION_COOLDOWN_S, FB_PATH_VIOLATIONS,
    USE_GPU, VIOLATION_CONFIDENCE_SCORE,
    MAX_SPEED_KMH,
)

log = get_logger("violation")

_ocr_reader = None
_ocr_lock = threading.Lock()
_recent_violations = {}  # plate -> last_violation_time


def _get_plate_ocr():
    """Lazy-load EasyOCR reader for plate recognition."""
    global _ocr_reader
    if _ocr_reader is None:
        with _ocr_lock:
            if _ocr_reader is None:
                import easyocr
                log.info("Loading EasyOCR for plate recognition...")
                _ocr_reader = easyocr.Reader(['en'], gpu=USE_GPU)
                log.info("Plate OCR ready.")
    return _ocr_reader


def _sanitize_plate(text: str) -> str:
    """Clean and normalize detected plate text."""
    # Remove special characters, keep alphanumeric
    cleaned = re.sub(r'[^A-Z0-9]', '', text.upper().strip())
    # Indian plate pattern: 2 letters + 2 digits + 2 letters + 4 digits
    # Also accept partial matches (at least 6 chars)
    if len(cleaned) >= 4:
        return cleaned
    return ""


def _is_indian_plate(text: str) -> bool:
    """Check if text loosely matches Indian plate format."""
    if len(text) < 4:
        return False
    # Common Indian patterns: MH12AB1234, KA01CD5678, etc.
    patterns = [
        r'^[A-Z]{2}\d{2}[A-Z]{1,3}\d{1,4}$',  # Standard: MH12AB1234
        r'^[A-Z]{2}\d{2}\d{4}$',                # Short: MH121234
        r'^\d{2}[A-Z]{2}\d{4}$',                # Alt: 12AB1234
    ]
    for pat in patterns:
        if re.match(pat, text):
            return True
    # Fallback: if it has letters and numbers and length >= 6
    return len(text) >= 6 and any(c.isalpha() for c in text) and any(c.isdigit() for c in text)


def read_plate_from_crop(vehicle_crop):
    """
    Run EasyOCR on the bottom portion of a vehicle crop to read number plate.
    Returns (plate_text, confidence) or (None, 0.0).
    """
    if vehicle_crop is None or vehicle_crop.size == 0:
        return None, 0.0

    h, w = vehicle_crop.shape[:2]
    if h < 20 or w < 20:
        return None, 0.0

    # Crop bottom portion where plate usually is
    bottom_start = int(h * (1 - PLATE_CROP_BOTTOM_RATIO))
    plate_region = vehicle_crop[bottom_start:h, :]

    if plate_region.size == 0:
        return None, 0.0

    try:
        ocr = _get_plate_ocr()
        # Enhance for plate reading
        gray = cv2.cvtColor(plate_region, cv2.COLOR_BGR2GRAY)
        enhanced = cv2.equalizeHist(gray)

        results = ocr.readtext(enhanced)

        best_plate = None
        best_conf = 0.0

        for (bbox, text, conf) in results:
            if conf < PLATE_OCR_CONFIDENCE:
                continue
            cleaned = _sanitize_plate(text)
            if cleaned and _is_indian_plate(cleaned):
                if conf > best_conf:
                    best_plate = cleaned
                    best_conf = conf

        # If no Indian plate found, try raw crop too
        if best_plate is None:
            results_raw = ocr.readtext(plate_region)
            for (bbox, text, conf) in results_raw:
                if conf < PLATE_OCR_CONFIDENCE:
                    continue
                cleaned = _sanitize_plate(text)
                if cleaned and len(cleaned) >= 4:
                    if conf > best_conf:
                        best_plate = cleaned
                        best_conf = conf

        return best_plate, best_conf

    except Exception as e:
        log.error(f"Plate OCR failed: {e}")
        return None, 0.0


def _save_violation_image(vehicle_crop, plate_text, timestamp_str):
    """Save cropped violation image to violations/ folder."""
    if not VIOLATION_IMAGE_SAVE or vehicle_crop is None:
        return None

    os.makedirs(VIOLATIONS_FOLDER, exist_ok=True)

    safe_ts = timestamp_str.replace(":", "-").replace(".", "-")
    plate = plate_text or "UNKNOWN"
    filename = f"{plate}_{safe_ts}.jpg"
    filepath = os.path.join(VIOLATIONS_FOLDER, filename)

    try:
        cv2.imwrite(filepath, vehicle_crop)
        log.info(f"Violation image saved: {filename}")
        return f"violations/{filename}"
    except Exception as e:
        log.error(f"Failed to save violation image: {e}")
        return None


def check_violation(frame, bbox, lane, junction_id, signal_status,
                    green_corridor_active, db_ref=None):
    """
    Check if a vehicle in a RED-signal lane is violating the green corridor.

    Args:
        frame: Full video frame
        bbox: (x1, y1, x2, y2) of the detected vehicle
        lane: Lane where the vehicle is detected
        junction_id: Junction identifier
        signal_status: dict with {north: GREEN/RED, south: ..., ...}
        green_corridor_active: Whether ambulance green corridor is active
        db_ref: Firebase database reference (firebase_admin.db)

    Returns:
        dict with violation info, or None if no violation
    """
    if not green_corridor_active:
        return None

    # Check if this lane has RED signal
    lane_signal = signal_status.get(lane.lower(), "RED")
    if lane_signal != "RED":
        return None  # Vehicle is in a GREEN lane, not a violation

    x1, y1, x2, y2 = bbox
    h, w = frame.shape[:2]

    # Crop the violating vehicle
    crop = frame[max(0, y1):min(h, y2), max(0, x1):min(w, x2)]
    if crop.size == 0:
        return None

    # Read number plate
    plate_text, plate_conf = read_plate_from_crop(crop)

    # Cooldown check — don't flag same plate repeatedly
    if plate_text and plate_text in _recent_violations:
        elapsed = time.time() - _recent_violations[plate_text]
        if elapsed < VIOLATION_COOLDOWN_S:
            return None

    now = datetime.datetime.now()
    ts_iso = now.isoformat()
    ts_key = now.strftime("%Y%m%d_%H%M%S_%f")

    # Save violation image
    image_path = _save_violation_image(crop, plate_text, ts_key)

    violation = {
        "plate": plate_text or "UNREADABLE",
        "violation_type": "green_corridor_breach",
        "junction": junction_id,
        "lane": lane.lower(),
        "timestamp": ts_iso,
        "confidence": round(plate_conf, 2),
        "image_path": image_path or "",
    }

    # Record cooldown
    if plate_text:
        _recent_violations[plate_text] = time.time()

    # Save to Firebase
    if db_ref is not None:
        try:
            db_ref.reference(f"{FB_PATH_VIOLATIONS}/{ts_key}").set(violation)
            log.info(f"VIOLATION → {plate_text or 'UNREADABLE'} | "
                     f"{junction_id}/{lane} | conf={plate_conf:.2f}")
        except Exception as e:
            log.error(f"Firebase violation write failed: {e}")

    return violation


def check_speed_violation(plate: str, speed_kmh: float, speed_limit: float = 60.0,
                         junction_id: str = "", lane: str = "",
                         db_ref=None) -> dict:
    """Check if a vehicle exceeds the speed limit.

    Returns:
        dict with violation info, or None
    """
    if speed_kmh <= speed_limit or speed_kmh > MAX_SPEED_KMH:
        return None

    if not plate or plate == "UNREADABLE":
        return None

    # Cooldown
    cooldown_key = f"speed_{plate}"
    if cooldown_key in _recent_violations:
        if time.time() - _recent_violations[cooldown_key] < VIOLATION_COOLDOWN_S:
            return None

    now = datetime.datetime.now()
    violation = {
        "plate": plate,
        "violation_type": "speed_violation",
        "junction": junction_id,
        "lane": lane,
        "timestamp": now.isoformat(),
        "speed_kmh": round(speed_kmh, 1),
        "speed_limit_kmh": speed_limit,
        "excess_kmh": round(speed_kmh - speed_limit, 1),
        "confidence": _calculate_violation_confidence(
            speed_kmh, speed_limit, "speed") if VIOLATION_CONFIDENCE_SCORE else 1.0,
    }

    _recent_violations[cooldown_key] = time.time()

    if db_ref is not None:
        try:
            ts_key = now.strftime("%Y%m%d_%H%M%S_%f")
            db_ref.reference(f"{FB_PATH_VIOLATIONS}/{ts_key}").set(violation)
            log.info(f"SPEED VIOLATION → {plate} | {speed_kmh:.0f} km/h "
                     f"(limit: {speed_limit:.0f})")
        except Exception as e:
            log.error(f"Speed violation write failed: {e}")

    return violation


def check_wrong_lane(plate: str, expected_lane: str, actual_lane: str,
                     junction_id: str = "", db_ref=None) -> dict:
    """Check if a vehicle is in the wrong lane."""
    if not plate or plate == "UNREADABLE":
        return None
    if expected_lane == actual_lane:
        return None

    cooldown_key = f"lane_{plate}"
    if cooldown_key in _recent_violations:
        if time.time() - _recent_violations[cooldown_key] < VIOLATION_COOLDOWN_S:
            return None

    now = datetime.datetime.now()
    violation = {
        "plate": plate,
        "violation_type": "wrong_lane",
        "junction": junction_id,
        "expected_lane": expected_lane,
        "actual_lane": actual_lane,
        "timestamp": now.isoformat(),
        "confidence": 0.7,
    }

    _recent_violations[cooldown_key] = time.time()

    if db_ref is not None:
        try:
            ts_key = now.strftime("%Y%m%d_%H%M%S_%f")
            db_ref.reference(f"{FB_PATH_VIOLATIONS}/{ts_key}").set(violation)
            log.info(f"WRONG LANE → {plate} | expected={expected_lane} "
                     f"actual={actual_lane}")
        except Exception as e:
            log.error(f"Wrong lane violation write failed: {e}")

    return violation


def _calculate_violation_confidence(value: float, threshold: float,
                                    vtype: str) -> float:
    """Calculate confidence score for a violation (0.0 - 1.0)."""
    if vtype == "speed":
        excess_ratio = (value - threshold) / max(threshold, 1)
        return min(1.0, 0.5 + excess_ratio * 0.5)
    elif vtype == "corridor":
        return min(1.0, 0.6 + value * 0.4)
    return 0.5


def get_recent_violations():
    """Return list of recent violation plates for dashboard alerts."""
    now = time.time()
    expired = [k for k, v in _recent_violations.items()
               if now - v > VIOLATION_COOLDOWN_S * 10]
    for k in expired:
        del _recent_violations[k]
    return list(_recent_violations.keys())


def get_violation_stats() -> dict:
    """Return violation statistics summary."""
    now = time.time()
    active = {k: v for k, v in _recent_violations.items()
              if now - v < VIOLATION_COOLDOWN_S * 10}
    types = {"corridor": 0, "speed": 0, "lane": 0}
    for k in active:
        if k.startswith("speed_"): types["speed"] += 1
        elif k.startswith("lane_"): types["lane"] += 1
        else: types["corridor"] += 1
    return {
        "total_recent": len(active),
        "by_type": types,
        "unique_plates": len(set(
            k.split("_", 1)[-1] if "_" in k else k for k in active
        )),
    }
