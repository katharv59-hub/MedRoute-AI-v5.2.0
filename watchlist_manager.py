"""
MedRoute AI — Watchlist Manager  v4.0
=======================================
Vehicle watchlist system:
/watchlist/{plate}/
    plate, reason, added_by, added_at, alert_level

- Manual add/remove via API
- Auto-add on 3+ violations
- Real-time alert when watchlisted vehicle detected
"""

import datetime
import threading

from logger import get_logger
from config import (
    FB_PATH_WATCHLIST, FB_PATH_WATCHLIST_ALERTS,
    WATCHLIST_AUTO_ADD_THRESHOLD,
)

log = get_logger("watchlist")

# Local cache of watchlisted plates for fast lookup
_watchlist_cache = {}  # plate -> {reason, alert_level, ...}
_cache_lock = threading.Lock()
_cache_loaded = False


def load_watchlist(db_ref):
    """Load watchlist from Firebase into local cache."""
    global _cache_loaded
    if db_ref is None:
        return

    try:
        data = db_ref.reference(FB_PATH_WATCHLIST).get()
        with _cache_lock:
            _watchlist_cache.clear()
            if data and isinstance(data, dict):
                _watchlist_cache.update(data)
            _cache_loaded = True
        log.info(f"Watchlist loaded: {len(_watchlist_cache)} entries")
    except Exception as e:
        log.error(f"Watchlist load failed: {e}")


def is_watchlisted(plate: str) -> bool:
    """Check if a plate is on the watchlist."""
    if not plate or plate == "UNREADABLE":
        return False
    with _cache_lock:
        return plate in _watchlist_cache


def get_watchlist_info(plate: str) -> dict:
    """Get watchlist entry for a plate."""
    with _cache_lock:
        return _watchlist_cache.get(plate, {})


def add_to_watchlist(plate: str, reason: str = "manual",
                     added_by: str = "system", alert_level: str = "LOW",
                     db_ref=None):
    """
    Add a vehicle to the watchlist.
    """
    if not plate or plate == "UNREADABLE":
        return False

    entry = {
        "plate": plate,
        "reason": reason,
        "added_by": added_by,
        "added_at": datetime.datetime.now().isoformat(),
        "alert_level": alert_level,
    }

    with _cache_lock:
        _watchlist_cache[plate] = entry

    if db_ref is not None:
        try:
            db_ref.reference(f"{FB_PATH_WATCHLIST}/{plate}").set(entry)
            log.warning(f"WATCHLIST ADD: {plate} | reason={reason} | level={alert_level}")
            return True
        except Exception as e:
            log.error(f"Watchlist add failed: {e}")
            return False

    return True


def remove_from_watchlist(plate: str, db_ref=None):
    """Remove a vehicle from the watchlist."""
    with _cache_lock:
        _watchlist_cache.pop(plate, None)

    if db_ref is not None:
        try:
            db_ref.reference(f"{FB_PATH_WATCHLIST}/{plate}").delete()
            log.info(f"WATCHLIST REMOVE: {plate}")
            return True
        except Exception as e:
            log.error(f"Watchlist remove failed: {e}")
            return False
    return True


def check_and_alert(plate: str, junction_id: str, db_ref=None) -> dict:
    """
    Check if a detected plate is watchlisted.
    If yes, send alert to Firebase and return alert info.
    """
    if not is_watchlisted(plate):
        return None

    info = get_watchlist_info(plate)
    alert = {
        "plate": plate,
        "junction": junction_id,
        "timestamp": datetime.datetime.now().isoformat(),
        "reason": info.get("reason", "unknown"),
        "alert_level": info.get("alert_level", "LOW"),
        "message": f"WATCHLIST VEHICLE DETECTED: {plate}",
    }

    log.warning(f"🚨 WATCHLIST ALERT: {plate} at {junction_id} | "
                f"reason={info.get('reason')} | level={info.get('alert_level')}")

    if db_ref is not None:
        try:
            ts_key = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
            db_ref.reference(f"{FB_PATH_WATCHLIST_ALERTS}/{ts_key}").set(alert)
        except Exception as e:
            log.error(f"Watchlist alert write failed: {e}")

    return alert


def get_all_watchlisted() -> dict:
    """Return all watchlisted plates."""
    with _cache_lock:
        return dict(_watchlist_cache)
