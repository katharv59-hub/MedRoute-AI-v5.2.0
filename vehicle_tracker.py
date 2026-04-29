"""
MedRoute AI — Continuous Vehicle Database  v4.0
================================================
Tracks ALL detected vehicles in Firebase:
/vehicles/{plate_number}/
    first_seen, last_seen, total_sightings,
    vehicle_type, junctions_visited, violations,
    speed_readings, average_speed, status
"""

import time
import datetime
import threading

from logger import get_logger
from config import (
    FB_PATH_VEHICLES, VEHICLE_DB_UPDATE_INTERVAL_S,
    VEHICLE_CLASSES, WATCHLIST_AUTO_ADD_THRESHOLD,
    FB_PATH_WATCHLIST,
)

log = get_logger("vehicle_db")

# Local cache to throttle Firebase writes
_vehicle_cache = {}  # plate -> {last_update_ts, data}
_cache_lock = threading.Lock()


def classify_vehicle_type(label: str) -> str:
    """Map YOLO label to vehicle category."""
    label_lower = label.lower()
    for vtype, keywords in VEHICLE_CLASSES.items():
        for kw in keywords:
            if kw in label_lower:
                return vtype
    return "unknown"


def update_vehicle(plate: str, junction_id: str, vehicle_type: str = "car",
                   speed_kmh: float = None, db_ref=None):
    """
    Update or create vehicle record in Firebase.
    Throttled to avoid excessive writes.
    """
    if not plate or plate == "UNREADABLE" or db_ref is None:
        return

    now = time.time()
    now_iso = datetime.datetime.now().isoformat()

    with _cache_lock:
        cached = _vehicle_cache.get(plate)
        if cached and (now - cached["last_update_ts"]) < VEHICLE_DB_UPDATE_INTERVAL_S:
            return  # Throttled
        _vehicle_cache[plate] = {"last_update_ts": now, "data": None}

    try:
        veh_ref = db_ref.reference(f"{FB_PATH_VEHICLES}/{plate}")
        existing = veh_ref.get()

        if existing:
            # Update existing record
            junctions = existing.get("junctions_visited", [])
            if junction_id not in junctions:
                junctions.append(junction_id)

            speeds = existing.get("speed_readings", [])
            if speed_kmh is not None:
                speeds.append(round(speed_kmh, 1))
                # Keep last 50 readings
                speeds = speeds[-50:]

            avg_speed = round(sum(speeds) / len(speeds), 1) if speeds else 0

            updates = {
                "last_seen": now_iso,
                "total_sightings": existing.get("total_sightings", 0) + 1,
                "junctions_visited": junctions,
                "speed_readings": speeds,
                "average_speed": avg_speed,
            }

            if vehicle_type and vehicle_type != "unknown":
                updates["vehicle_type"] = vehicle_type

            veh_ref.update(updates)
        else:
            # Create new record
            record = {
                "first_seen": now_iso,
                "last_seen": now_iso,
                "total_sightings": 1,
                "vehicle_type": vehicle_type or "unknown",
                "junctions_visited": [junction_id],
                "violations": 0,
                "speed_readings": [round(speed_kmh, 1)] if speed_kmh else [],
                "average_speed": round(speed_kmh, 1) if speed_kmh else 0,
                "status": "normal",
            }
            veh_ref.set(record)
            log.info(f"New vehicle registered: {plate} ({vehicle_type})")

    except Exception as e:
        log.error(f"Vehicle DB update failed for {plate}: {e}")


def record_violation(plate: str, db_ref=None):
    """
    Increment violation count for a vehicle.
    Auto-add to watchlist if threshold reached.
    """
    if not plate or plate == "UNREADABLE" or db_ref is None:
        return

    try:
        veh_ref = db_ref.reference(f"{FB_PATH_VEHICLES}/{plate}")
        existing = veh_ref.get()

        if existing:
            new_count = existing.get("violations", 0) + 1
            updates = {"violations": new_count}

            if new_count >= WATCHLIST_AUTO_ADD_THRESHOLD:
                updates["status"] = "watch_list"
                # Auto-add to watchlist
                _auto_watchlist(plate, new_count, db_ref)

            elif new_count > 0:
                updates["status"] = "violator"

            veh_ref.update(updates)
            log.warning(f"Violation #{new_count} for {plate}")
        else:
            # Vehicle not yet in DB, create with violation
            record = {
                "first_seen": datetime.datetime.now().isoformat(),
                "last_seen": datetime.datetime.now().isoformat(),
                "total_sightings": 1,
                "vehicle_type": "unknown",
                "junctions_visited": [],
                "violations": 1,
                "speed_readings": [],
                "average_speed": 0,
                "status": "violator",
            }
            veh_ref.set(record)

    except Exception as e:
        log.error(f"Violation record failed for {plate}: {e}")


def _auto_watchlist(plate: str, violation_count: int, db_ref):
    """Automatically add vehicle to watchlist after threshold violations."""
    try:
        wl_ref = db_ref.reference(f"{FB_PATH_WATCHLIST}/{plate}")
        existing = wl_ref.get()
        if not existing:
            wl_ref.set({
                "plate": plate,
                "reason": "repeat_violator",
                "added_by": "system",
                "added_at": datetime.datetime.now().isoformat(),
                "alert_level": "HIGH" if violation_count >= 5 else "LOW",
                "violation_count": violation_count,
            })
            log.warning(f"AUTO-WATCHLIST: {plate} added ({violation_count} violations)")
    except Exception as e:
        log.error(f"Auto-watchlist failed for {plate}: {e}")


def get_vehicle_info(plate: str, db_ref=None) -> dict:
    """Fetch full vehicle record from Firebase."""
    if not plate or db_ref is None:
        return {}
    try:
        data = db_ref.reference(f"{FB_PATH_VEHICLES}/{plate}").get()
        return data or {}
    except Exception:
        return {}
