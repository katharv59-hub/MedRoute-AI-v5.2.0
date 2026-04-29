"""
MedRoute AI — Real-Time Traffic Analytics  v4.0
=================================================
Updates Firebase every 5 seconds with:
/traffic_analytics/{junction}/
    vehicles_per_minute, current_vehicles_in_frame,
    vehicle_breakdown, avg_speed_kmh, congestion_level, peak_hour
"""

import time
import datetime
import threading
from collections import deque

from logger import get_logger
from config import (
    FB_PATH_TRAFFIC, ANALYTICS_INTERVAL_S,
    CONGESTION_LOW, CONGESTION_HIGH, PEAK_HOURS,
)

log = get_logger("analytics")


class TrafficAnalytics:
    """Per-junction traffic analytics engine."""

    def __init__(self, junction_id: str):
        self.junction_id = junction_id
        self._vehicle_counts = deque(maxlen=60)  # last 60 samples (1/sec)
        self._current_breakdown = {"cars": 0, "trucks": 0, "bikes": 0, "ambulances": 0, "other": 0}
        self._current_total = 0
        self._speeds = deque(maxlen=100)
        self._last_push = 0
        self._lock = threading.Lock()

    def update(self, detections: list, vehicle_types: dict = None):
        """
        Update analytics with current frame detections.

        Args:
            detections: List of (x1,y1,x2,y2,conf,label) tuples
            vehicle_types: Optional dict mapping track_id -> vehicle_type
        """
        with self._lock:
            self._current_total = len(detections)
            self._vehicle_counts.append((time.time(), len(detections)))

            # Reset breakdown
            breakdown = {"cars": 0, "trucks": 0, "bikes": 0, "ambulances": 0, "other": 0}
            for det in detections:
                label = det[5].lower() if len(det) > 5 else "unknown"
                if label in ("car", "sedan", "suv"):
                    breakdown["cars"] += 1
                elif label in ("truck", "bus", "lorry"):
                    breakdown["trucks"] += 1
                elif label in ("motorcycle", "bike", "scooter"):
                    breakdown["bikes"] += 1
                elif label == "ambulance":
                    breakdown["ambulances"] += 1
                else:
                    breakdown["other"] += 1
            self._current_breakdown = breakdown

    def add_speed(self, speed_kmh: float):
        """Record a speed reading."""
        if speed_kmh > 0:
            with self._lock:
                self._speeds.append(speed_kmh)

    def get_congestion_level(self) -> str:
        """Determine congestion level based on vehicle count."""
        if self._current_total < CONGESTION_LOW:
            return "LOW"
        elif self._current_total <= CONGESTION_HIGH:
            return "MEDIUM"
        return "HIGH"

    def get_vehicles_per_minute(self) -> float:
        """Calculate vehicles per minute from recent samples."""
        with self._lock:
            if len(self._vehicle_counts) < 2:
                return 0.0
            first_t, _ = self._vehicle_counts[0]
            last_t, _ = self._vehicle_counts[-1]
            elapsed = last_t - first_t
            if elapsed <= 0:
                return 0.0
            # Average vehicles across samples, scaled to per-minute
            total = sum(count for _, count in self._vehicle_counts)
            avg_per_sample = total / len(self._vehicle_counts)
            samples_per_min = 60.0 / (elapsed / len(self._vehicle_counts))
            return round(avg_per_sample * samples_per_min / 60, 1)

    def is_peak_hour(self) -> bool:
        """Check if current hour falls within peak hours."""
        current_hour = datetime.datetime.now().hour
        for start, end in PEAK_HOURS:
            if start <= current_hour < end:
                return True
        return False

    def push_to_firebase(self, db_ref):
        """Push analytics to Firebase (throttled by ANALYTICS_INTERVAL_S)."""
        now = time.time()
        if now - self._last_push < ANALYTICS_INTERVAL_S:
            return
        self._last_push = now

        with self._lock:
            speeds = list(self._speeds)
            avg_speed = round(sum(speeds) / len(speeds), 1) if speeds else 0

            payload = {
                "timestamp": datetime.datetime.now().isoformat(),
                "vehicles_per_minute": self.get_vehicles_per_minute(),
                "current_vehicles_in_frame": self._current_total,
                "vehicle_breakdown": dict(self._current_breakdown),
                "avg_speed_kmh": avg_speed,
                "congestion_level": self.get_congestion_level(),
                "peak_hour": self.is_peak_hour(),
            }

        try:
            db_ref.reference(f"{FB_PATH_TRAFFIC}/{self.junction_id}").set(payload)
        except Exception as e:
            log.error(f"[{self.junction_id}] Analytics push failed: {e}")

    def get_snapshot(self) -> dict:
        """Return current analytics snapshot for local display."""
        with self._lock:
            speeds = list(self._speeds)
            return {
                "total": self._current_total,
                "breakdown": dict(self._current_breakdown),
                "congestion": self.get_congestion_level(),
                "vpm": self.get_vehicles_per_minute(),
                "avg_speed": round(sum(speeds) / len(speeds), 1) if speeds else 0,
                "peak": self.is_peak_hour(),
            }


# Global analytics instances per junction
_analytics = {}
_analytics_lock = threading.Lock()


def get_analytics(junction_id: str) -> TrafficAnalytics:
    """Get or create analytics instance for a junction."""
    with _analytics_lock:
        if junction_id not in _analytics:
            _analytics[junction_id] = TrafficAnalytics(junction_id)
        return _analytics[junction_id]
