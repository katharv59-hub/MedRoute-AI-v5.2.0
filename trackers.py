"""
MedRoute AI — Object Tracking and Performance Monitoring  v5.0
================================================================
Re-exports from modular packages for backward compatibility.
"""

# Re-export from tracking package (enhanced SORT tracker)
from tracking.sort_tracker import (
    SORTTracker, SimpleTracker, create_tracker, TrackState,
)

# Re-export performance from utils (if available) or define locally
try:
    from utils.performance import PerfMonitor, StatsTracker, LatencyTracker
except ImportError:
    # Fallback — define inline for backward compat with detect.py
    import cv2, os, time, json, datetime
    from collections import deque
    from logger import get_logger
    from config import LOG_DIR, METRICS_SAVE_INTERVAL

    log = get_logger("trackers")

    class PerfMonitor:
        def __init__(self, window=30):
            self._times = deque(maxlen=window)
            self._frame_start = 0
            self.current_fps = 0.0
            self.avg_fps = 0.0
            self.frame_ms = 0.0
            self._all_fps = []

        def tick_start(self):
            self._frame_start = time.perf_counter()

        def tick_end(self):
            now = time.perf_counter()
            self.frame_ms = (now - self._frame_start) * 1000
            self._times.append(now)
            if len(self._times) >= 2:
                elapsed = self._times[-1] - self._times[0]
                self.current_fps = (len(self._times)-1)/elapsed if elapsed>0 else 0
            self._all_fps.append(self.current_fps)
            self.avg_fps = sum(self._all_fps[-200:])/min(len(self._all_fps),200)

        def overlay(self, frame):
            h,w = frame.shape[:2]
            cv2.rectangle(frame,(w-220,5),(w-5,75),(0,0,0),-1)
            cv2.rectangle(frame,(w-220,5),(w-5,75),(0,255,255),1)
            cv2.putText(frame,f"FPS: {self.current_fps:.1f}",(w-210,28),
                        cv2.FONT_HERSHEY_SIMPLEX,0.5,(0,255,255),1)
            cv2.putText(frame,f"Avg: {self.avg_fps:.1f}",(w-210,48),
                        cv2.FONT_HERSHEY_SIMPLEX,0.5,(0,200,200),1)
            cv2.putText(frame,f"{self.frame_ms:.1f}ms",(w-210,68),
                        cv2.FONT_HERSHEY_SIMPLEX,0.5,(0,180,180),1)

    class StatsTracker:
        def __init__(self):
            self.start_time = time.time()
            self.total_frames = 0
            self.frames_dropped = 0
            self.total_detections = 0
            self.confidences = []
            self._path = os.path.join(LOG_DIR,"system_metrics.json")
            os.makedirs(LOG_DIR, exist_ok=True)

        def record_detection(self, conf):
            self.total_detections += 1
            self.confidences.append(conf)
            if len(self.confidences) > 10000:
                self.confidences = self.confidences[-5000:]

        def record_drop(self):
            self.frames_dropped += 1

        @property
        def drop_rate(self):
            if self.total_frames == 0: return 0.0
            return self.frames_dropped / self.total_frames * 100

        def save(self):
            uptime = time.time()-self.start_time
            avg_conf = sum(self.confidences)/len(self.confidences) if self.confidences else 0
            drop_rate = self.frames_dropped/max(self.total_frames,1)*100
            data = {
                "uptime_seconds":round(uptime,1),"total_frames":self.total_frames,
                "frames_dropped":self.frames_dropped,"frame_drop_rate_pct":round(drop_rate,2),
                "total_detections":self.total_detections,
                "average_confidence":round(avg_conf,3),
                "last_updated":datetime.datetime.now().isoformat(),
            }
            try:
                tmp=self._path+".tmp"
                with open(tmp,"w") as f: json.dump(data,f,indent=2)
                os.replace(tmp,self._path)
            except Exception as e:
                log.error(f"Metrics save failed: {e}")


# Confirmation tracker
from config import CONFIRM_FRAMES

class ConfirmTracker:
    """Requires N consecutive positive frames before confirming a track."""
    def __init__(self, required=CONFIRM_FRAMES):
        self.required = required
        self._streaks = {}
        self._confirmed = set()

    def update(self, track_id, detected):
        if detected:
            self._streaks[track_id] = self._streaks.get(track_id,0)+1
            if self._streaks[track_id] >= self.required:
                self._confirmed.add(track_id)
                return True
        else:
            self._streaks[track_id] = 0
            self._confirmed.discard(track_id)
        return track_id in self._confirmed

    def is_confirmed(self, track_id):
        return track_id in self._confirmed

    def reset(self, track_id):
        self._streaks.pop(track_id, None)
        self._confirmed.discard(track_id)
