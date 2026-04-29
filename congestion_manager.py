"""
MedRoute AI — Smart Congestion Manager  v4.0
==============================================
When NO ambulance is detected, manages normal traffic:
- Counts vehicles in each lane
- Gives longer green to lanes with more vehicles
- Formula: green_time = 15 + (vehicle_count * 5)
- Clamps between MIN_GREEN_TIME_S and MAX_GREEN_TIME_S
- Updates signal timings in Firebase every cycle
"""

import time
import datetime
import threading

from logger import get_logger
from config import (
    MIN_GREEN_TIME_S, MAX_GREEN_TIME_S, GREEN_TIME_PER_VEHICLE,
    FB_PATH_SIGNAL_TIMINGS,
)

log = get_logger("congestion")

LANES = ["north", "south", "east", "west"]


class CongestionManager:
    """Smart signal timing manager for a single junction."""

    def __init__(self, junction_id: str):
        self.junction_id = junction_id
        self._lane_counts = {lane: 0 for lane in LANES}
        self._signal_plan = []       # [(lane, green_seconds), ...]
        self._current_lane_idx = 0
        self._current_green_start = 0
        self._current_green_duration = MIN_GREEN_TIME_S
        self._active = False
        self._lock = threading.Lock()
        self._last_firebase_push = 0

    def update_lane_counts(self, lane_vehicles: dict):
        """
        Update vehicle counts per lane.
        lane_vehicles: {north: 3, south: 5, east: 2, west: 1}
        """
        with self._lock:
            for lane in LANES:
                self._lane_counts[lane] = lane_vehicles.get(lane, 0)

    def calculate_signal_plan(self) -> list:
        """
        Generate signal plan based on vehicle counts.
        Returns list of (lane, green_seconds) sorted by priority (most vehicles first).
        """
        with self._lock:
            plan = []
            for lane in LANES:
                count = self._lane_counts.get(lane, 0)
                green_time = MIN_GREEN_TIME_S + (count * GREEN_TIME_PER_VEHICLE)
                green_time = max(MIN_GREEN_TIME_S, min(MAX_GREEN_TIME_S, green_time))
                plan.append((lane, round(green_time, 1), count))

            # Sort by vehicle count descending (highest gets green first)
            plan.sort(key=lambda x: x[2], reverse=True)
            self._signal_plan = [(lane, gt) for lane, gt, _ in plan]
            return self._signal_plan

    def get_current_signal(self) -> dict:
        """
        Get current signal state based on the plan.
        Returns dict with signal status and countdown.
        """
        if not self._signal_plan:
            self.calculate_signal_plan()

        now = time.time()

        if not self._active or self._current_green_start == 0:
            self._active = True
            self._current_green_start = now
            self._current_lane_idx = 0
            if self._signal_plan:
                self._current_green_duration = self._signal_plan[0][1]

        # Check if current green period expired
        elapsed = now - self._current_green_start
        if elapsed >= self._current_green_duration:
            # Advance to next lane
            self._current_lane_idx = (self._current_lane_idx + 1) % max(1, len(self._signal_plan))
            self._current_green_start = now
            if self._signal_plan:
                self._current_green_duration = self._signal_plan[self._current_lane_idx][1]
            elapsed = 0

        # Build signal status
        current_lane = self._signal_plan[self._current_lane_idx][0] if self._signal_plan else "north"
        remaining = max(0, self._current_green_duration - elapsed)

        signal_status = {}
        for lane in LANES:
            signal_status[lane] = "GREEN" if lane == current_lane else "RED"

        return {
            "signal_status": signal_status,
            "current_green_lane": current_lane,
            "green_remaining_s": round(remaining, 1),
            "green_duration_s": round(self._current_green_duration, 1),
            "lane_counts": dict(self._lane_counts),
        }

    def pause(self):
        """Pause smart congestion (when ambulance detected)."""
        with self._lock:
            self._active = False

    def resume(self):
        """Resume smart congestion after ambulance corridor ends."""
        with self._lock:
            self._active = True
            self._current_green_start = time.time()

    def push_to_firebase(self, db_ref):
        """Push current signal plan to Firebase."""
        now = time.time()
        if now - self._last_firebase_push < 2.0:
            return
        self._last_firebase_push = now

        state = self.get_current_signal()
        state["timestamp"] = datetime.datetime.now().isoformat()
        state["junction"] = self.junction_id

        try:
            db_ref.reference(f"{FB_PATH_SIGNAL_TIMINGS}/{self.junction_id}").set(state)
        except Exception as e:
            log.error(f"[{self.junction_id}] Signal timing push failed: {e}")


def count_vehicles_per_lane(detections, frame_w, frame_h) -> dict:
    """
    Count detections per lane based on bounding box positions.
    Uses same logic as detect_lane() in detect.py.
    """
    counts = {lane: 0 for lane in LANES}
    for det in detections:
        x1, y1, x2, y2 = det[:4]
        cx = (x1 + x2) / 2 / frame_w
        cy = (y1 + y2) / 2 / frame_h
        if cy < 0.35:
            counts["north"] += 1
        elif cy > 0.65:
            counts["south"] += 1
        elif cx < 0.4:
            counts["west"] += 1
        else:
            counts["east"] += 1
    return counts


# ── v5.0: Green Corridor Intelligence ─────────────────────────

class GreenCorridorIntelligence:
    """Intelligent green corridor management with ETA prediction
    and multi-ambulance conflict resolution.
    """

    def __init__(self, junction_id: str):
        self.junction_id = junction_id
        self._ambulance_positions = {}  # tid -> [(cx, cy, time), ...]
        self._active_corridors = {}     # lane -> {start_time, tid, priority}
        self._lock = threading.Lock()

    def update_ambulance(self, tid: int, cx: float, cy: float,
                         speed_kmh: float, lane: str, priority: float):
        """Track ambulance position for ETA estimation."""
        with self._lock:
            if tid not in self._ambulance_positions:
                self._ambulance_positions[tid] = []
            self._ambulance_positions[tid].append({
                "cx": cx, "cy": cy, "time": time.time(),
                "speed": speed_kmh, "lane": lane, "priority": priority,
            })
            # Keep last 30 positions
            self._ambulance_positions[tid] = self._ambulance_positions[tid][-30:]

    def estimate_eta(self, tid: int, junction_distance_m: float = 200) -> float:
        """Estimate time of arrival in seconds."""
        with self._lock:
            positions = self._ambulance_positions.get(tid, [])
            if len(positions) < 2:
                return float('inf')
            recent = positions[-1]
            speed_ms = recent["speed"] / 3.6  # km/h to m/s
            if speed_ms <= 0:
                return float('inf')
            return junction_distance_m / speed_ms

    def resolve_conflict(self, ambulances: list) -> list:
        """Resolve multi-ambulance conflicts by priority scoring.

        Args:
            ambulances: list of dicts with tid, lane, priority, speed

        Returns:
            Sorted list (highest priority first)
        """
        if len(ambulances) <= 1:
            return ambulances

        # Score: priority + speed bonus + ETA bonus
        scored = []
        for amb in ambulances:
            score = amb.get("priority", 0)
            speed = amb.get("speed_kmh", 0)
            if speed > 40:
                score += 0.2  # Fast-moving gets slight priority
            eta = self.estimate_eta(amb["tid"])
            if eta < 10:
                score += 0.3  # Very close gets priority boost
            scored.append((score, amb))

        scored.sort(key=lambda x: x[0], reverse=True)
        return [amb for _, amb in scored]

    def should_preclear(self, tid: int, threshold_s: float = 15) -> bool:
        """Check if signals should be pre-cleared for approaching ambulance."""
        eta = self.estimate_eta(tid)
        return eta < threshold_s and eta > 0

    def cleanup_lost(self, active_ids: set):
        with self._lock:
            lost = set(self._ambulance_positions.keys()) - active_ids
            for tid in lost:
                self._ambulance_positions.pop(tid, None)


# Global instances per junction
_managers = {}
_mgr_lock = threading.Lock()
_corridor_intel = {}
_ci_lock = threading.Lock()


def get_congestion_manager(junction_id: str) -> CongestionManager:
    """Get or create congestion manager for a junction."""
    with _mgr_lock:
        if junction_id not in _managers:
            _managers[junction_id] = CongestionManager(junction_id)
        return _managers[junction_id]


def get_corridor_intelligence(junction_id: str) -> GreenCorridorIntelligence:
    """Get or create corridor intelligence for a junction."""
    with _ci_lock:
        if junction_id not in _corridor_intel:
            _corridor_intel[junction_id] = GreenCorridorIntelligence(junction_id)
        return _corridor_intel[junction_id]

