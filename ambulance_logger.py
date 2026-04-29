"""
MedRoute AI — Ambulance History Logger  v4.0
==============================================
Tracks every ambulance detection in Firebase:
/ambulance_history/{id}/ — individual detection records
/ambulance_stats/        — aggregated statistics
"""

import time
import datetime
import threading
import uuid

from logger import get_logger
from config import (
    FB_PATH_AMBULANCE_HIST, FB_PATH_AMBULANCE_STATS,
    GREEN_CORRIDOR_DURATION,
)

log = get_logger("amb_history")

# In-memory stats accumulator
_stats = {
    "detections_today": [],   # list of timestamps
    "all_confidences": [],
    "all_response_times": [],
    "junction_counts": {},     # junction -> count
    "hour_counts": {},         # "HH:00-HH+1:00" -> count
    "total_alltime": 0,
}
_stats_lock = threading.Lock()
_last_stats_push = 0


def log_ambulance_detection(junction_id: str, lane: str, confidence: float,
                            detection_method: str, votes: int,
                            plate_number: str = None, speed_kmh: float = None,
                            green_corridor_activated: bool = True,
                            vehicles_cleared: int = 0,
                            response_time_ms: float = 0,
                            db_ref=None):
    """
    Record a single ambulance detection event.
    """
    now = datetime.datetime.now()
    detection_id = str(uuid.uuid4())[:12]

    record = {
        "detection_id": detection_id,
        "timestamp": now.isoformat(),
        "junction": junction_id,
        "lane": lane.lower(),
        "confidence": round(confidence, 2),
        "detection_method": detection_method,
        "votes_received": votes,
        "plate_number": plate_number or "undetected",
        "speed_kmh": round(speed_kmh, 1) if speed_kmh else 0,
        "green_corridor_activated": green_corridor_activated,
        "corridor_duration_seconds": GREEN_CORRIDOR_DURATION if green_corridor_activated else 0,
        "vehicles_cleared": vehicles_cleared,
        "response_time_ms": round(response_time_ms, 1),
    }

    # Update in-memory stats
    with _stats_lock:
        today = now.strftime("%Y-%m-%d")
        _stats["detections_today"].append(now.isoformat())
        # Clean old entries (keep only today)
        _stats["detections_today"] = [
            ts for ts in _stats["detections_today"]
            if ts.startswith(today)
        ]
        _stats["all_confidences"].append(confidence)
        _stats["all_confidences"] = _stats["all_confidences"][-500:]

        if response_time_ms > 0:
            _stats["all_response_times"].append(response_time_ms)
            _stats["all_response_times"] = _stats["all_response_times"][-500:]

        _stats["junction_counts"][junction_id] = \
            _stats["junction_counts"].get(junction_id, 0) + 1
        _stats["total_alltime"] += 1

        hour_key = f"{now.hour:02d}:00-{(now.hour+1)%24:02d}:00"
        _stats["hour_counts"][hour_key] = \
            _stats["hour_counts"].get(hour_key, 0) + 1

    # Write to Firebase
    if db_ref is not None:
        try:
            # Individual detection record
            db_ref.reference(f"{FB_PATH_AMBULANCE_HIST}/{detection_id}").set(record)
            log.info(f"Ambulance logged: {detection_id} | {junction_id}/{lane} | "
                     f"conf={confidence:.2f} | {detection_method}")

            # Update aggregated stats (throttled)
            _push_stats(db_ref)

        except Exception as e:
            log.error(f"Ambulance history write failed: {e}")

    return detection_id


def _push_stats(db_ref):
    """Push aggregated stats to Firebase (throttled to every 10s)."""
    global _last_stats_push
    now = time.time()
    if now - _last_stats_push < 10.0:
        return
    _last_stats_push = now

    with _stats_lock:
        today_count = len(_stats["detections_today"])
        confs = _stats["all_confidences"]
        avg_conf = round(sum(confs) / len(confs), 2) if confs else 0
        rts = _stats["all_response_times"]
        avg_rt = round(sum(rts) / len(rts), 1) if rts else 0

        # Busiest junction
        jc = _stats["junction_counts"]
        busiest_junction = max(jc, key=jc.get) if jc else "none"

        # Busiest hour
        hc = _stats["hour_counts"]
        busiest_hour = max(hc, key=hc.get) if hc else "none"

        stats_payload = {
            "total_detections_today": today_count,
            "total_detections_alltime": _stats["total_alltime"],
            "avg_response_time_ms": avg_rt,
            "avg_confidence": avg_conf,
            "busiest_junction": busiest_junction,
            "busiest_hour": busiest_hour,
            "last_updated": datetime.datetime.now().isoformat(),
        }

    try:
        db_ref.reference(FB_PATH_AMBULANCE_STATS).set(stats_payload)
    except Exception as e:
        log.error(f"Ambulance stats push failed: {e}")


def get_today_count() -> int:
    """Return number of ambulance detections today."""
    with _stats_lock:
        return len(_stats["detections_today"])


def get_stats_summary() -> dict:
    """Return current stats for dashboard/reporting."""
    with _stats_lock:
        confs = _stats["all_confidences"]
        rts = _stats["all_response_times"]
        jc = _stats["junction_counts"]
        return {
            "today": len(_stats["detections_today"]),
            "alltime": _stats["total_alltime"],
            "avg_confidence": round(sum(confs) / len(confs), 2) if confs else 0,
            "avg_response_ms": round(sum(rts) / len(rts), 1) if rts else 0,
            "busiest_junction": max(jc, key=jc.get) if jc else "none",
        }
