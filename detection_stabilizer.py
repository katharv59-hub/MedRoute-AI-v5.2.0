"""
MedRoute AI — Detection Stabilizer  v5.0
==========================================
Multi-layer detection stabilization:
- TemporalSmoother: N-frame consecutive confirmation
- ConfidenceDecay: decay unstable tracks
- AdaptiveThreshold: size-based confidence adjustment
- DuplicateSuppressor: NMS + cooldown
- DetectionHistoryBuffer: per-track voting history
- StaticObjectFilter: suppress background objects
"""

import time
from collections import deque, defaultdict
from typing import Dict, List, Optional, Tuple

from logger import get_logger
from config import (
    TEMPORAL_WINDOW, CONFIDENCE_DECAY_RATE, CONFIDENCE_REMOVE_THRESHOLD,
    DETECTION_COOLDOWN_FRAMES, DUPLICATE_IOU_THRESHOLD,
    STATIC_OBJECT_FRAMES, STATIC_OBJECT_IOU,
    ADAPTIVE_CONF_ENABLED, ADAPTIVE_CONF_SMALL_BOOST, ADAPTIVE_CONF_LARGE_BOOST,
    MIN_BOX_PX, MAX_BOX_PX,
    VOTE_WEIGHT_YOLO, VOTE_WEIGHT_OCR, VOTE_WEIGHT_COLOR,
    VOTE_YOLO_HC_BONUS, WEIGHTED_VOTE_THRESHOLD,
    CONFIRM_FRAMES,
)

log = get_logger("stabilizer")


# ── IoU helper ────────────────────────────────────────────────

def _iou(a: Tuple[int, ...], b: Tuple[int, ...]) -> float:
    """Calculate IoU between two bboxes (x1,y1,x2,y2)."""
    xa = max(a[0], b[0]); ya = max(a[1], b[1])
    xb = min(a[2], b[2]); yb = min(a[3], b[3])
    inter = max(0, xb - xa) * max(0, yb - ya)
    aa = (a[2] - a[0]) * (a[3] - a[1])
    ab = (b[2] - b[0]) * (b[3] - b[1])
    return inter / (aa + ab - inter + 1e-6)


class TemporalSmoother:
    """Confirm detections only after N consecutive positive frames.
    Suppress detections that last fewer than N frames.
    """

    def __init__(self, required: int = CONFIRM_FRAMES):
        self.required = required
        self._streaks: Dict[int, int] = {}
        self._confirmed: set = set()
        self._total_frames: Dict[int, int] = {}  # track total seen frames

    def update(self, track_id: int, detected: bool) -> bool:
        """Update streak for a track. Returns True if confirmed."""
        self._total_frames[track_id] = self._total_frames.get(track_id, 0) + 1

        if detected:
            self._streaks[track_id] = self._streaks.get(track_id, 0) + 1
            if self._streaks[track_id] >= self.required:
                self._confirmed.add(track_id)
                return True
        else:
            # Don't immediately disconfirm — allow brief gaps
            streak = self._streaks.get(track_id, 0)
            if streak > 0:
                self._streaks[track_id] = max(0, streak - 1)
            if self._streaks.get(track_id, 0) == 0:
                self._confirmed.discard(track_id)

        return track_id in self._confirmed

    def is_confirmed(self, track_id: int) -> bool:
        return track_id in self._confirmed

    def get_streak(self, track_id: int) -> int:
        return self._streaks.get(track_id, 0)

    def reset(self, track_id: int):
        self._streaks.pop(track_id, None)
        self._confirmed.discard(track_id)
        self._total_frames.pop(track_id, None)

    def cleanup_lost(self, active_ids: set):
        """Remove entries for tracks no longer active."""
        lost = set(self._streaks.keys()) - active_ids
        for tid in lost:
            self.reset(tid)


class ConfidenceDecay:
    """Decay confidence for unstable detections.
    Tracks that aren't consistently detected lose confidence over time.
    """

    def __init__(self, decay_rate: float = CONFIDENCE_DECAY_RATE,
                 remove_threshold: float = CONFIDENCE_REMOVE_THRESHOLD):
        self._decay_rate = decay_rate
        self._remove_threshold = remove_threshold
        self._confidence_map: Dict[int, float] = {}  # track_id -> smoothed conf

    def update(self, track_id: int, detected: bool, raw_confidence: float = 0.0) -> float:
        """Update and return smoothed confidence for a track."""
        if detected:
            # Blend with existing confidence (EMA)
            prev = self._confidence_map.get(track_id, raw_confidence)
            self._confidence_map[track_id] = 0.7 * raw_confidence + 0.3 * prev
        else:
            # Decay confidence
            prev = self._confidence_map.get(track_id, 0.0)
            self._confidence_map[track_id] = max(0, prev - self._decay_rate)

        return self._confidence_map.get(track_id, 0.0)

    def should_remove(self, track_id: int) -> bool:
        """Check if a track has decayed below removal threshold."""
        return self._confidence_map.get(track_id, 0.0) < self._remove_threshold

    def get_confidence(self, track_id: int) -> float:
        return self._confidence_map.get(track_id, 0.0)

    def cleanup_lost(self, active_ids: set):
        lost = set(self._confidence_map.keys()) - active_ids
        for tid in lost:
            self._confidence_map.pop(tid, None)


class AdaptiveThreshold:
    """Adjust confidence threshold based on bounding box size.
    Small boxes need higher confidence (more prone to FP).
    Very large boxes also need higher confidence (unrealistic).
    """

    def __init__(self, frame_area: int = 1920 * 1080):
        self._frame_area = frame_area

    def set_frame_area(self, w: int, h: int):
        self._frame_area = w * h

    def adjust_threshold(self, base_threshold: float,
                         x1: int, y1: int, x2: int, y2: int) -> float:
        """Return adjusted confidence threshold for a given bbox."""
        if not ADAPTIVE_CONF_ENABLED:
            return base_threshold

        bw = x2 - x1
        bh = y2 - y1

        # Reject extremely small or large boxes
        if bw < MIN_BOX_PX or bh < MIN_BOX_PX:
            return 1.0  # effectively reject
        if bw > MAX_BOX_PX or bh > MAX_BOX_PX:
            return 1.0  # effectively reject

        box_area = bw * bh
        area_ratio = box_area / max(self._frame_area, 1)

        threshold = base_threshold
        if area_ratio < 0.01:  # very small box
            threshold += ADAPTIVE_CONF_SMALL_BOOST
        elif area_ratio > 0.30:  # very large box
            threshold += ADAPTIVE_CONF_LARGE_BOOST

        return min(threshold, 0.95)

    def is_valid_box(self, x1: int, y1: int, x2: int, y2: int) -> bool:
        """Check if bounding box dimensions are realistic."""
        bw = x2 - x1
        bh = y2 - y1
        if bw < MIN_BOX_PX or bh < MIN_BOX_PX:
            return False
        if bw > MAX_BOX_PX or bh > MAX_BOX_PX:
            return False
        return True


class DuplicateSuppressor:
    """Suppress duplicate detections within a frame and across frames.
    - Within-frame: NMS with configurable IoU threshold
    - Cross-frame: cooldown to prevent re-detection of same area
    """

    def __init__(self, iou_threshold: float = DUPLICATE_IOU_THRESHOLD,
                 cooldown_frames: int = DETECTION_COOLDOWN_FRAMES):
        self._iou_threshold = iou_threshold
        self._cooldown = cooldown_frames
        self._recent_areas: deque = deque(maxlen=100)

    def suppress_duplicates(self, detections: list) -> list:
        """Remove duplicate detections from a single frame (NMS-like)."""
        if len(detections) <= 1:
            return detections

        # Sort by confidence descending
        sorted_dets = sorted(detections, key=lambda d: d[4], reverse=True)
        keep = []

        for det in sorted_dets:
            is_dup = False
            for kept in keep:
                if _iou(det[:4], kept[:4]) > self._iou_threshold:
                    is_dup = True
                    break
            if not is_dup:
                keep.append(det)

        suppressed = len(detections) - len(keep)
        if suppressed > 0:
            log.debug(f"NMS suppressed {suppressed} duplicate detections")

        return keep

    def check_cooldown(self, bbox: Tuple[int, ...], frame_num: int) -> bool:
        """Check if a detection area is in cooldown. Returns True if should be suppressed."""
        for (stored_bbox, stored_frame) in self._recent_areas:
            if frame_num - stored_frame < self._cooldown:
                if _iou(bbox, stored_bbox) > self._iou_threshold:
                    return True
        return False

    def record_detection(self, bbox: Tuple[int, ...], frame_num: int):
        """Record a detection area for cooldown tracking."""
        self._recent_areas.append((bbox, frame_num))


class DetectionHistoryBuffer:
    """Ring buffer per track storing voting history for analysis."""

    def __init__(self, window: int = TEMPORAL_WINDOW):
        self._window = window
        self._history: Dict[int, deque] = defaultdict(
            lambda: deque(maxlen=window)
        )

    def record(self, track_id: int, votes: int, methods: list,
               confidence: float, passed: bool):
        """Record a voting result for a track."""
        self._history[track_id].append({
            "votes": votes,
            "methods": list(methods),
            "confidence": confidence,
            "passed": passed,
            "timestamp": time.time(),
        })

    def get_history(self, track_id: int) -> list:
        return list(self._history.get(track_id, []))

    def get_pass_rate(self, track_id: int) -> float:
        """Return fraction of recent frames that passed voting."""
        hist = self._history.get(track_id, [])
        if not hist:
            return 0.0
        return sum(1 for h in hist if h["passed"]) / len(hist)

    def get_avg_confidence(self, track_id: int) -> float:
        hist = self._history.get(track_id, [])
        if not hist:
            return 0.0
        return sum(h["confidence"] for h in hist) / len(hist)

    def cleanup_lost(self, active_ids: set):
        lost = set(self._history.keys()) - active_ids
        for tid in lost:
            self._history.pop(tid, None)


class StaticObjectFilter:
    """Detect and suppress static/background objects.
    Objects that don't move for STATIC_OBJECT_FRAMES are suppressed.
    """

    def __init__(self, max_frames: int = STATIC_OBJECT_FRAMES,
                 iou_threshold: float = STATIC_OBJECT_IOU):
        self._max_frames = max_frames
        self._iou_threshold = iou_threshold
        self._static_tracker: Dict[int, dict] = {}

    def update(self, track_id: int, bbox: Tuple[int, ...]) -> bool:
        """Returns True if the object is static (should be suppressed)."""
        if track_id not in self._static_tracker:
            self._static_tracker[track_id] = {
                "initial_bbox": bbox,
                "static_frames": 0,
            }
            return False

        entry = self._static_tracker[track_id]
        if _iou(bbox, entry["initial_bbox"]) > self._iou_threshold:
            entry["static_frames"] += 1
        else:
            entry["initial_bbox"] = bbox
            entry["static_frames"] = 0

        return entry["static_frames"] >= self._max_frames

    def cleanup_lost(self, active_ids: set):
        lost = set(self._static_tracker.keys()) - active_ids
        for tid in lost:
            self._static_tracker.pop(tid, None)


# ── Weighted Voting System ─────────────────────────────────

def weighted_vote(yolo_conf: float, ocr_ok: bool, color_ok: bool,
                  yolo_high_conf: bool = False) -> Tuple[float, bool, list]:
    """Calculate weighted vote score.

    Args:
        yolo_conf: YOLO detection confidence (0-1)
        ocr_ok: Whether OCR/Symbol detection passed
        color_ok: Whether Color/Siren detection passed
        yolo_high_conf: Whether YOLO confidence > 0.85

    Returns:
        (weighted_score, passed, methods_list)
    """
    score = 0.0
    methods = ["YOLO"]

    # YOLO always contributes (it's how we got the detection)
    score += VOTE_WEIGHT_YOLO * min(yolo_conf / 0.5, 1.0)

    # High-confidence YOLO bonus
    if yolo_high_conf:
        score += VOTE_YOLO_HC_BONUS
        methods.append("YOLO_HC")

    # OCR / Symbol
    if ocr_ok:
        score += VOTE_WEIGHT_OCR
        methods.append("OCR")

    # Color / Siren
    if color_ok:
        score += VOTE_WEIGHT_COLOR
        methods.append("COLOR")

    passed = score >= WEIGHTED_VOTE_THRESHOLD
    return score, passed, methods


class DetectionStabilizer:
    """Unified stabilization pipeline combining all filters.

    Usage:
        stabilizer = DetectionStabilizer(frame_w, frame_h)
        # For each frame:
        filtered_dets = stabilizer.filter_detections(raw_dets, frame_num)
        # For each tracked detection after voting:
        is_confirmed = stabilizer.confirm_track(tid, passed, conf)
        # Cleanup:
        stabilizer.cleanup(active_track_ids)
    """

    def __init__(self, frame_w: int = 1920, frame_h: int = 1080):
        self.temporal = TemporalSmoother()
        self.decay = ConfidenceDecay()
        self.adaptive = AdaptiveThreshold(frame_w * frame_h)
        self.dedup = DuplicateSuppressor()
        self.history = DetectionHistoryBuffer()
        self.static_filter = StaticObjectFilter()

    def filter_detections(self, detections: list, frame_num: int) -> list:
        """Apply all pre-tracking filters to raw detections."""
        # Step 1: Suppress duplicates (NMS)
        filtered = self.dedup.suppress_duplicates(detections)

        # Step 2: Reject invalid box sizes
        filtered = [d for d in filtered if self.adaptive.is_valid_box(*d[:4])]

        return filtered

    def confirm_track(self, track_id: int, passed: bool,
                      confidence: float, votes: int = 0,
                      methods: list = None) -> bool:
        """Apply temporal smoothing and confidence decay to a track.
        Returns True if the track is confirmed.
        """
        # Record in history
        self.history.record(track_id, votes, methods or [], confidence, passed)

        # Update confidence decay
        smoothed_conf = self.decay.update(track_id, passed, confidence)

        # Check if should be removed due to decay
        if self.decay.should_remove(track_id):
            self.temporal.reset(track_id)
            return False

        # Update temporal confirmation
        return self.temporal.update(track_id, passed)

    def is_static(self, track_id: int, bbox: Tuple[int, ...]) -> bool:
        """Check if a tracked object is static (background)."""
        return self.static_filter.update(track_id, bbox)

    def get_track_info(self, track_id: int) -> dict:
        """Get stabilization info for a track."""
        return {
            "streak": self.temporal.get_streak(track_id),
            "confirmed": self.temporal.is_confirmed(track_id),
            "smoothed_conf": self.decay.get_confidence(track_id),
            "pass_rate": self.history.get_pass_rate(track_id),
            "avg_conf": self.history.get_avg_confidence(track_id),
        }

    def cleanup(self, active_ids: set):
        """Remove data for lost tracks."""
        self.temporal.cleanup_lost(active_ids)
        self.decay.cleanup_lost(active_ids)
        self.history.cleanup_lost(active_ids)
        self.static_filter.cleanup_lost(active_ids)
