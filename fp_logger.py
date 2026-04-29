"""
MedRoute AI — False Positive Logger  v5.1
============================================
Records and saves false positive detections for later analysis:
- Saves cropped FP images to logs/false_positives/ directory
- Logs FP metadata to CSV
- Auto-records detections that fail multi-frame confirmation
- Generates FP analysis reports
"""

import os, csv, cv2, time, datetime, threading
from collections import deque
from typing import Optional
from logger import get_logger
from config import FP_SAVE_DIR, FP_LOG_FILE, FP_MAX_SAVED, SAVE_FALSE_POSITIVES, DEBUG_MODE, LOG_DIR

log = get_logger("fp_logger")
_fp_count = 0
_fp_lock = threading.Lock()
_fp_history: deque = deque(maxlen=1000)
_FP_CSV_HEADERS = ["timestamp","frame_num","track_id","x1","y1","x2","y2","confidence","weighted_score","yolo_vote","ocr_vote","color_vote","methods","reason","image_path"]

def _ensure_dirs():
    os.makedirs(FP_SAVE_DIR, exist_ok=True)
    os.makedirs(LOG_DIR, exist_ok=True)

def _ensure_csv():
    _ensure_dirs()
    if not os.path.exists(FP_LOG_FILE):
        try:
            with open(FP_LOG_FILE, "w", newline="", encoding="utf-8") as f:
                csv.writer(f).writerow(_FP_CSV_HEADERS)
        except Exception as e:
            log.error(f"Failed to create FP CSV: {e}")

def _count_saved_fps() -> int:
    if not os.path.exists(FP_SAVE_DIR): return 0
    try:
        return len([f for f in os.listdir(FP_SAVE_DIR) if f.endswith((".jpg", ".png"))])
    except Exception:
        return 0

def log_false_positive(frame, bbox, frame_num, track_id, confidence, weighted_score=0.0, yolo_vote=True, ocr_vote=False, color_vote=False, methods="YOLO", reason="failed_confirmation") -> Optional[str]:
    """Record a false positive detection safely."""
    global _fp_count
    if not SAVE_FALSE_POSITIVES: return None
    try:
        with _fp_lock: _fp_count += 1; current_count = _fp_count
        image_path = None
        if _count_saved_fps() < FP_MAX_SAVED:
            image_path = _save_fp_image(frame, bbox, current_count, frame_num)
        _log_fp_csv(frame_num, track_id, bbox, confidence, weighted_score, yolo_vote, ocr_vote, color_vote, methods, reason, image_path)
        _fp_history.append({"frame_num": frame_num, "track_id": track_id, "confidence": confidence, "weighted_score": weighted_score, "reason": reason, "timestamp": time.time()})
        if DEBUG_MODE:
            log.info(f"FP #{current_count} | T{track_id} | conf={confidence:.2f} | score={weighted_score:.2f} | {reason}")
        return image_path
    except Exception as e:
        log.error(f"FP logging failed: {e}")
        return None

def _save_fp_image(frame, bbox, fp_id, frame_num) -> Optional[str]:
    try:
        _ensure_dirs()
        x1, y1, x2, y2 = bbox
        h, w = frame.shape[:2]
        pad = 20
        crop = frame[max(0, y1 - pad):min(h, y2 + pad), max(0, x1 - pad):min(w, x2 + pad)]
        if crop.size == 0: return None
        ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"fp_{fp_id:04d}_f{frame_num}_{ts}.jpg"
        filepath = os.path.join(FP_SAVE_DIR, filename)
        cv2.imwrite(filepath, crop, [cv2.IMWRITE_JPEG_QUALITY, 85])
        return filepath
    except Exception as e:
        log.error(f"Failed to save FP image: {e}")
        return None

def _log_fp_csv(frame_num, track_id, bbox, confidence, weighted_score, yolo_vote, ocr_vote, color_vote, methods, reason, image_path):
    try:
        _ensure_csv()
        x1, y1, x2, y2 = bbox
        row = [datetime.datetime.now().isoformat(), frame_num, track_id, x1, y1, x2, y2, round(confidence, 3), round(weighted_score, 3), int(yolo_vote), int(ocr_vote), int(color_vote), methods, reason, image_path or ""]
        with open(FP_LOG_FILE, "a", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow(row)
    except Exception as e:
        log.error(f"FP CSV write failed: {e}")

def get_fp_stats() -> dict:
    with _fp_lock: total = _fp_count
    recent = list(_fp_history)
    if not recent: return {"total_fps": total, "recent_fps": 0, "avg_confidence": 0.0, "common_reasons": {}}
    avg_conf = sum(fp["confidence"] for fp in recent) / len(recent)
    reasons = {}
    for fp in recent: r = fp["reason"]; reasons[r] = reasons.get(r, 0) + 1
    return {"total_fps": total, "recent_fps": len(recent), "avg_confidence": round(avg_conf, 3), "common_reasons": reasons, "saved_images": _count_saved_fps()}

def cleanup_old_fps(max_age_days=7):
    if not os.path.exists(FP_SAVE_DIR): return 0
    now = time.time(); max_age_s = max_age_days * 86400; removed = 0
    try:
        for f in os.listdir(FP_SAVE_DIR):
            fpath = os.path.join(FP_SAVE_DIR, f)
            if os.path.isfile(fpath) and now - os.path.getmtime(fpath) > max_age_s:
                try: os.remove(fpath); removed += 1
                except Exception: pass
    except Exception: pass
    if removed > 0: log.info(f"Cleaned up {removed} old FP images")
    return removed
