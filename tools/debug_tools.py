"""
MedRoute AI — Debug & Visualization Tools  v5.1
==================================================
- Detection stage visualization
- Detection heatmap generation
- Track history visualization
- Bounding box metadata display
- Raw detection output logging
- Debug overlay mode
"""

import os, sys, cv2, time
import numpy as np
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from logger import get_logger
from config import BASE_DIR, DEBUG_MODE

log = get_logger("debug_tools")
_DEBUG_DIR = os.path.join(BASE_DIR, "debug_output")


def save_debug_frame(frame, label, frame_num):
    """Save an intermediate frame for debugging."""
    if not DEBUG_MODE:
        return
    try:
        os.makedirs(_DEBUG_DIR, exist_ok=True)
        path = os.path.join(_DEBUG_DIR, f"{label}_f{frame_num:06d}.jpg")
        cv2.imwrite(path, frame, [cv2.IMWRITE_JPEG_QUALITY, 80])
    except Exception as e:
        log.error(f"Failed to save debug frame: {e}")


def log_raw_detections(detections, frame_num):
    """Log raw detection outputs for debugging."""
    if not DEBUG_MODE or not detections:
        return
    log.debug(f"Frame {frame_num}: {len(detections)} raw detections")
    for i, d in enumerate(detections[:10]):
        x1, y1, x2, y2, conf = d[0], d[1], d[2], d[3], d[4]
        label = d[5] if len(d) > 5 else "?"
        log.debug(f"  [{i}] {label} conf={conf:.3f} box=({x1},{y1},{x2},{y2}) "
                  f"size={x2-x1}x{y2-y1}")


def draw_bbox_metadata(frame, detections):
    """Display bounding box metadata overlay on each detection."""
    if not DEBUG_MODE:
        return frame
    for d in detections[:15]:
        x1, y1, x2, y2 = int(d[0]), int(d[1]), int(d[2]), int(d[3])
        conf = d[4]
        label = d[5] if len(d) > 5 else "?"
        w, h = x2 - x1, y2 - y1
        area = w * h
        meta = f"{w}x{h} a={area} c={conf:.2f}"
        cv2.putText(frame, meta, (x1, y1 - 3), cv2.FONT_HERSHEY_SIMPLEX,
                    0.3, (200, 200, 200), 1)
    return frame


class DetectionHeatmap:
    """Accumulates detection positions to generate a heatmap."""

    def __init__(self, w=1920, h=1080):
        self._w, self._h = w, h
        self._heatmap = np.zeros((h, w), dtype=np.float32)
        self._count = 0

    def add_detection(self, x1, y1, x2, y2):
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(self._w, x2), min(self._h, y2)
        if x2 > x1 and y2 > y1:
            self._heatmap[y1:y2, x1:x2] += 1.0
            self._count += 1

    def get_overlay(self, frame, alpha=0.4):
        if self._count == 0:
            return frame
        norm = self._heatmap / (self._heatmap.max() + 1e-6)
        colored = cv2.applyColorMap((norm * 255).astype(np.uint8), cv2.COLORMAP_JET)
        h, w = frame.shape[:2]
        if colored.shape[:2] != (h, w):
            colored = cv2.resize(colored, (w, h))
        mask = norm > 0.01
        if mask.shape[:2] != (h, w):
            mask = cv2.resize(mask.astype(np.uint8), (w, h)).astype(bool)
        result = frame.copy()
        result[mask] = cv2.addWeighted(frame, 1 - alpha, colored, alpha, 0)[mask]
        return result

    def save(self, path=None):
        path = path or os.path.join(_DEBUG_DIR, "detection_heatmap.png")
        try:
            os.makedirs(os.path.dirname(path), exist_ok=True)
            norm = self._heatmap / (self._heatmap.max() + 1e-6)
            colored = cv2.applyColorMap((norm * 255).astype(np.uint8), cv2.COLORMAP_JET)
            cv2.imwrite(path, colored)
            log.info(f"Heatmap saved: {path} ({self._count} detections)")
        except Exception as e:
            log.error(f"Failed to save heatmap: {e}")

    def reset(self):
        self._heatmap[:] = 0
        self._count = 0


def draw_trajectories(frame, trajectories, max_points=30):
    """Draw track trajectory lines on frame."""
    colors = [(0, 255, 255), (255, 0, 255), (255, 255, 0), (0, 255, 0), (255, 128, 0)]
    for tid, pts in trajectories.items():
        if len(pts) < 2:
            continue
        color = colors[tid % len(colors)]
        pts_draw = pts[-max_points:]
        for i in range(1, len(pts_draw)):
            p1 = (int(pts_draw[i-1][0]), int(pts_draw[i-1][1]))
            p2 = (int(pts_draw[i][0]), int(pts_draw[i][1]))
            thick = max(1, int(i / len(pts_draw) * 3))
            cv2.line(frame, p1, p2, color, thick)
        if pts_draw:
            last = (int(pts_draw[-1][0]), int(pts_draw[-1][1]))
            cv2.circle(frame, last, 5, color, -1)
            cv2.putText(frame, f"T{tid}", (last[0]+8, last[1]-5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1)
    return frame


def draw_detection_stages(frame, raw_dets, filtered_dets, confirmed_dets, fw, fh):
    """Draw mini visualization of detection pipeline stages."""
    if not DEBUG_MODE:
        return frame
    panel_h = 80
    cv2.rectangle(frame, (0, fh - panel_h), (fw, fh), (0, 0, 0), -1)
    y = fh - panel_h + 15
    cv2.putText(frame, f"RAW: {len(raw_dets)}", (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (100, 100, 255), 1)
    cv2.putText(frame, f"FILTERED: {len(filtered_dets)}", (150, y), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (100, 255, 100), 1)
    cv2.putText(frame, f"CONFIRMED: {len(confirmed_dets)}", (320, y), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 100), 1)
    cv2.arrowedLine(frame, (130, y - 5), (145, y - 5), (180, 180, 180), 1)
    cv2.arrowedLine(frame, (300, y - 5), (315, y - 5), (180, 180, 180), 1)
    return frame


class TrafficSimulator:
    """Generate synthetic test scenarios for stress testing."""

    def __init__(self, width=1920, height=1080):
        self._w, self._h = width, height

    def generate_frame(self, num_vehicles=10, num_ambulances=0):
        frame = np.zeros((self._h, self._w, 3), dtype=np.uint8)
        frame[:] = (40, 40, 40)
        cv2.line(frame, (self._w//2, 0), (self._w//2, self._h), (60, 60, 60), 2)
        cv2.line(frame, (0, self._h//2), (self._w, self._h//2), (60, 60, 60), 2)
        detections = []
        for i in range(num_vehicles):
            w = np.random.randint(60, 120); h = np.random.randint(40, 80)
            x = np.random.randint(0, self._w - w); y = np.random.randint(0, self._h - h)
            color = (np.random.randint(100, 255), np.random.randint(100, 255), np.random.randint(100, 255))
            cv2.rectangle(frame, (x, y), (x + w, y + h), color, -1)
            detections.append((x, y, x + w, y + h, 0.7, "car"))
        for i in range(num_ambulances):
            w, h = 100, 60
            x = np.random.randint(0, self._w - w); y = np.random.randint(0, self._h - h)
            cv2.rectangle(frame, (x, y), (x + w, y + h), (255, 255, 255), -1)
            cx, cy = x + w // 2, y + h // 2
            cv2.line(frame, (cx - 10, cy), (cx + 10, cy), (0, 0, 255), 3)
            cv2.line(frame, (cx, cy - 10), (cx, cy + 10), (0, 0, 255), 3)
            detections.append((x, y, x + w, y + h, 0.85, "ambulance"))
        return frame, detections
