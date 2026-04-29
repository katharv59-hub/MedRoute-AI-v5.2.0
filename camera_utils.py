"""
MedRoute AI — Camera Connection and Reconnection Utilities  v5.1
==================================================================
- Thread-safe camera capture wrapper
- Auto-reconnect with exponential backoff
- Frame read failure detection
- Deadlock prevention via timeouts
- Stream health monitoring
"""

import cv2
import time
import threading
from typing import Optional, Tuple

from logger import get_logger
from config import CAMERA_RECONNECT_TRIES, CAMERA_RECONNECT_DELAY

log = get_logger("camera")


def open_camera(source) -> Optional[cv2.VideoCapture]:
    """Open a video capture source safely.

    Args:
        source: Video file path, camera index, or RTSP URL

    Returns:
        cv2.VideoCapture or None on failure
    """
    try:
        cap = cv2.VideoCapture(source)
        if not cap.isOpened():
            log.error(f"Cannot open video source: {source}")
            return None

        # Read a test frame to verify source is functional
        ret, frame = cap.read()
        if not ret or frame is None:
            log.error(f"Video source opened but cannot read frames: {source}")
            cap.release()
            return None

        # Reset to beginning for video files
        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)

        fw = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        fh = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = cap.get(cv2.CAP_PROP_FPS) or 30
        log.info(f"Camera connected ✓ — {fw}x{fh} @ {fps:.0f}fps | {source}")
        return cap

    except Exception as e:
        log.error(f"Camera open failed: {e}")
        return None


def reconnect_camera(source, max_retries: int = None) -> Optional[cv2.VideoCapture]:
    """Attempt to reconnect to a camera source with exponential backoff.

    Args:
        source: Video source to reconnect to
        max_retries: Override default retry count

    Returns:
        cv2.VideoCapture or None on failure
    """
    retries = max_retries or CAMERA_RECONNECT_TRIES
    delay = CAMERA_RECONNECT_DELAY

    for attempt in range(1, retries + 1):
        log.warning(f"Camera reconnect attempt {attempt}/{retries} "
                    f"(waiting {delay:.1f}s)...")
        time.sleep(delay)

        cap = open_camera(source)
        if cap:
            log.info(f"Camera reconnected ✓ (attempt {attempt})")
            return cap

        # Exponential backoff: 2s → 4s → 8s (capped at 10s)
        delay = min(delay * 2, 10.0)

    log.error("Camera reconnect failed — all attempts exhausted.")
    return None


def read_frame_safe(cap: cv2.VideoCapture, timeout_ms: int = 5000) -> Tuple[bool, any]:
    """Read a frame with timeout protection against deadlocks.

    For most use cases the standard cap.read() is fine, but this
    provides a safety net for RTSP/network streams that may hang.

    Args:
        cap: OpenCV VideoCapture object
        timeout_ms: Maximum time to wait for a frame

    Returns:
        (success, frame) tuple
    """
    result = [False, None]
    error = [None]

    def _read():
        try:
            result[0], result[1] = cap.read()
        except Exception as e:
            error[0] = e

    reader = threading.Thread(target=_read, daemon=True)
    reader.start()
    reader.join(timeout=timeout_ms / 1000.0)

    if reader.is_alive():
        log.warning("Frame read timed out — possible deadlock")
        return False, None

    if error[0]:
        log.warning(f"Frame read error: {error[0]}")
        return False, None

    return result[0], result[1]


class SafeVideoCapture:
    """Thread-safe wrapper around cv2.VideoCapture with health monitoring.

    Usage:
        cap = SafeVideoCapture(source)
        if cap.is_opened():
            ret, frame = cap.read()
            ...
        cap.release()
    """

    def __init__(self, source):
        self._source = source
        self._cap = None
        self._lock = threading.Lock()
        self._read_count = 0
        self._fail_count = 0
        self._last_read_time = 0.0
        self._open()

    def _open(self):
        """Internal open with lock."""
        with self._lock:
            if self._cap is not None:
                try:
                    self._cap.release()
                except Exception:
                    pass
            self._cap = cv2.VideoCapture(self._source)
            if not self._cap.isOpened():
                log.error(f"SafeVideoCapture: cannot open {self._source}")
                self._cap = None

    def is_opened(self) -> bool:
        with self._lock:
            return self._cap is not None and self._cap.isOpened()

    def read(self) -> Tuple[bool, any]:
        """Thread-safe frame read."""
        with self._lock:
            if self._cap is None:
                return False, None
            try:
                ret, frame = self._cap.read()
                if ret:
                    self._read_count += 1
                    self._fail_count = 0
                    self._last_read_time = time.time()
                else:
                    self._fail_count += 1
                return ret, frame
            except Exception as e:
                self._fail_count += 1
                log.warning(f"SafeVideoCapture read error: {e}")
                return False, None

    def get(self, prop_id: int) -> float:
        with self._lock:
            if self._cap is None:
                return 0.0
            try:
                return self._cap.get(prop_id)
            except Exception:
                return 0.0

    def set(self, prop_id: int, value: float) -> bool:
        with self._lock:
            if self._cap is None:
                return False
            try:
                return self._cap.set(prop_id, value)
            except Exception:
                return False

    def release(self):
        with self._lock:
            if self._cap is not None:
                try:
                    self._cap.release()
                except Exception:
                    pass
                self._cap = None

    def reconnect(self) -> bool:
        """Attempt to reconnect."""
        log.info("SafeVideoCapture: attempting reconnect...")
        self._open()
        return self.is_opened()

    @property
    def health(self) -> dict:
        """Return capture health statistics."""
        return {
            "source": str(self._source),
            "is_opened": self.is_opened(),
            "frames_read": self._read_count,
            "consecutive_fails": self._fail_count,
            "last_read_age_s": round(time.time() - self._last_read_time, 1)
            if self._last_read_time > 0 else -1,
        }
