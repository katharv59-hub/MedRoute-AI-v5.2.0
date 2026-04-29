"""
MedRoute AI — Enhanced HUD and OpenCV Overlay Drawing  v5.1
==============================================================
Color-coded system states, debug overlays, per-stage latency bars,
lane status, watchlist + violation alerts with visual polish.
- Displays FPS, model version, GPU/CPU mode
- Detection counts and alert states
"""

import cv2
import time
from config import CONGESTION_LOW, CONGESTION_HIGH, GREEN_CORRIDOR_DURATION

_CLR = {
    "red": (0, 0, 255), "green": (0, 230, 118), "yellow": (0, 200, 255),
    "cyan": (255, 255, 0), "orange": (0, 165, 255), "white": (255, 255, 255),
    "gray": (140, 140, 140), "dark": (30, 30, 30), "bg_panel": (20, 20, 20),
    "healthy": (0, 230, 118), "degraded": (0, 200, 255), "error": (0, 0, 255),
    "magenta": (255, 0, 200),
}

def _system_color(state: str):
    return {"HEALTHY": _CLR["healthy"], "RUNNING": _CLR["healthy"],
            "DEGRADED": _CLR["degraded"], "WARNING": _CLR["yellow"],
            "ERROR": _CLR["error"], "STARTING": _CLR["cyan"]}.get(state, _CLR["gray"])

def _draw_panel(frame, x, y, w, h, alpha=0.7):
    overlay = frame.copy()
    cv2.rectangle(overlay, (x, y), (x + w, y + h), _CLR["bg_panel"], -1)
    cv2.addWeighted(overlay, alpha, frame, 1 - alpha, 0, frame)
    cv2.rectangle(frame, (x, y), (x + w, y + h), _CLR["gray"], 1)

def draw_non_ambulance_box(frame, x1, y1, x2, y2, label, conf, plate=None):
    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 200, 0), 2)
    cv2.putText(frame, f"{label} {conf:.2f}", (x1, y2 + 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 200, 0), 1)
    if plate:
        cv2.putText(frame, plate, (x1, y1 - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.6, _CLR["yellow"], 2)
    return frame

def draw_ambulance_box(frame, x1, y1, x2, y2, tid, conf, method, lane, atype, priority_rank, speed_kmh=0, weighted_score=0.0, streak=0):
    color = _CLR["red"] if priority_rank == 0 else _CLR["orange"]
    if priority_rank == 0:
        t = time.time()
        pulse = int(2 + abs(3 * (t % 1 - 0.5)))
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, pulse)
    else:
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 3)
    cv2.putText(frame, f"AMB T{tid} {conf:.2f} [{method}]", (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)
    cv2.putText(frame, f"{lane.upper()} | {atype} | P{priority_rank + 1}", (x1, y2 + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.45, _CLR["orange"], 1)
    if speed_kmh > 5:
        cv2.putText(frame, f"~{speed_kmh:.0f} km/h", (x1, y2 + 40), cv2.FONT_HERSHEY_SIMPLEX, 0.5, _CLR["cyan"], 2)
    if weighted_score > 0:
        cv2.putText(frame, f"Score: {weighted_score:.2f} | Streak: {streak}", (x1, y2 + 58), cv2.FONT_HERSHEY_SIMPLEX, 0.38, _CLR["gray"], 1)
    return frame

def draw_hud(frame, n_amb, n_veh, junction_id, performance_mode, fh, fw, system_state="RUNNING", latency_ms=0, green_corridor=False, model_version="", device_mode=""):
    """Draw main HUD with FPS, model version, GPU/CPU mode, detection counts, alert states."""
    if n_amb > 0:
        _draw_panel(frame, 5, 5, 350, 35, 0.8)
        cv2.putText(frame, f"AMBULANCE x{n_amb} CONFIRMED!", (15, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, _CLR["red"], 2)
    elif green_corridor:
        _draw_panel(frame, 5, 5, 300, 35, 0.8)
        cv2.putText(frame, "GREEN CORRIDOR ACTIVE", (15, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, _CLR["green"], 2)
    else:
        _draw_panel(frame, 5, 5, 200, 35, 0.6)
        cv2.putText(frame, "SCANNING...", (15, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, _CLR["green"], 2)
    # Vehicle count panel
    _draw_panel(frame, fw - 370, 85, 365, 50, 0.6)
    cv2.putText(frame, f"Vehicles: {n_veh}", (fw - 360, 107), cv2.FONT_HERSHEY_SIMPLEX, 0.5, _CLR["white"], 1)
    cv2.putText(frame, f"Ambulances: {n_amb}", (fw - 360, 127), cv2.FONT_HERSHEY_SIMPLEX, 0.5, _CLR["red"] if n_amb > 0 else _CLR["gray"], 1)
    # v5.1: Model version + device mode
    if model_version or device_mode:
        _draw_panel(frame, fw - 370, 140, 365, 22, 0.5)
        mc = _CLR["green"] if device_mode == "GPU" else _CLR["yellow"]
        txt = ""
        if model_version: txt += f"Model: {model_version}"
        if device_mode: txt += f" | {device_mode}" if txt else device_mode
        cv2.putText(frame, txt, (fw - 360, 157), cv2.FONT_HERSHEY_SIMPLEX, 0.38, mc, 1)
    # System badge
    sc = _system_color(system_state)
    bt = f"MedRoute AI | {junction_id} | {performance_mode}"
    _draw_panel(frame, 5, fh - 30, len(bt) * 9 + 20, 25, 0.7)
    cv2.circle(frame, (15, fh - 17), 5, sc, -1)
    cv2.putText(frame, bt, (25, fh - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.45, _CLR["gray"], 1)
    return frame

def draw_congestion(frame, total_vehicles, fh):
    if total_vehicles < CONGESTION_LOW: text, color = "LOW", _CLR["green"]
    elif total_vehicles <= CONGESTION_HIGH: text, color = "MEDIUM", _CLR["yellow"]
    else: text, color = "HIGH", _CLR["red"]
    _draw_panel(frame, 5, fh - 85, 160, 22, 0.6)
    cv2.putText(frame, f"Traffic: {text}", (12, fh - 68), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
    return frame

def draw_corridor_timer(frame, start_time, duration, fh):
    if start_time <= 0: return frame, False
    elapsed = time.time() - start_time
    remaining = max(0, duration - elapsed)
    progress = elapsed / max(duration, 1)
    fw = frame.shape[1]
    _draw_panel(frame, 5, fh - 60, 320, 25, 0.7)
    bar_w, bar_x = 100, 250
    cv2.rectangle(frame, (bar_x, fh - 55), (bar_x + bar_w, fh - 42), _CLR["gray"], 1)
    fill_w = int(bar_w * (1 - progress))
    if fill_w > 0: cv2.rectangle(frame, (bar_x, fh - 55), (bar_x + fill_w, fh - 42), _CLR["green"], -1)
    cv2.putText(frame, f"GREEN CORRIDOR: {int(remaining)}s", (12, fh - 42), cv2.FONT_HERSHEY_SIMPLEX, 0.55, _CLR["green"], 2)
    return frame, remaining <= 0

def draw_voting_log(frame, vote_log, fw):
    for vi, vline in enumerate(vote_log):
        vy = 170 + vi * 18
        cv2.putText(frame, vline, (fw - 340, vy), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (180, 180, 220), 1)
    return frame

def draw_watchlist_alert(frame, plate, fh):
    fw = frame.shape[1]
    _draw_panel(frame, fw // 2 - 150, fh - 110, 300, 25, 0.8)
    cv2.putText(frame, f"WATCHLIST: {plate}", (fw // 2 - 140, fh - 92), cv2.FONT_HERSHEY_SIMPLEX, 0.6, _CLR["red"], 2)
    return frame

def draw_violation_alert(frame, plate):
    _draw_panel(frame, 5, 45, 300, 25, 0.8)
    cv2.putText(frame, f"VIOLATION: {plate}", (12, 63), cv2.FONT_HERSHEY_SIMPLEX, 0.6, _CLR["red"], 2)
    return frame

def draw_lane_status(frame, signal_status, fh, fw):
    _draw_panel(frame, fw - 200, fh - 110, 195, 75, 0.6)
    for i, lane in enumerate(["north", "south", "east", "west"]):
        status = signal_status.get(lane, "RED")
        color = _CLR["green"] if status == "GREEN" else _CLR["red"]
        y = fh - 100 + i * 18
        cv2.circle(frame, (fw - 190, y), 5, color, -1)
        cv2.putText(frame, f"{lane.upper()}: {status}", (fw - 178, y + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.38, color, 1)
    return frame

def draw_latency_bars(frame, latency_data, fw):
    if not latency_data: return frame
    _draw_panel(frame, fw - 370, 165, 365, 80, 0.6)
    stages = [("YOLO", "yolo_ms"), ("OCR", "ocr_ms"), ("Firebase", "firebase_ms"), ("Capture", "frame_capture_ms")]
    for i, (label, key) in enumerate(stages):
        data = latency_data.get(key, {}); mean = data.get("mean", 0); y = 180 + i * 18
        cv2.putText(frame, f"{label:8s}", (fw - 360, y), cv2.FONT_HERSHEY_SIMPLEX, 0.35, _CLR["white"], 1)
        bar_w = min(int(mean / 100 * 200), 200)
        color = _CLR["green"] if mean < 30 else (_CLR["yellow"] if mean < 60 else _CLR["red"])
        cv2.rectangle(frame, (fw - 280, y - 10), (fw - 280 + bar_w, y - 2), color, -1)
        cv2.putText(frame, f"{mean:.0f}ms", (fw - 70, y), cv2.FONT_HERSHEY_SIMPLEX, 0.32, _CLR["gray"], 1)
    return frame

def draw_stabilizer_info(frame, track_info, fw):
    if not track_info: return frame
    y = 50
    for tid, info in list(track_info.items())[:5]:
        text = f"T{tid}: streak={info.get('streak', 0)} conf={info.get('smoothed_conf', 0):.2f} pass={info.get('pass_rate', 0):.0%}"
        color = _CLR["green"] if info.get("confirmed") else _CLR["yellow"]
        cv2.putText(frame, text, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.35, color, 1)
        y += 16
    return frame
