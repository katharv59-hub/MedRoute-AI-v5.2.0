"""
MedRoute AI — Multi-Camera Manager  v5.0
============================================
Supports multiple camera inputs with:
- Per-camera configuration overrides
- Junction-level coordination
- Cross-camera vehicle tracking (by plate)
- Camera health monitoring
"""

import threading
import time
from typing import Dict, Optional, List

from logger import get_logger
from config import JUNCTIONS, CAMERA_CONFIGS

log = get_logger("multi_camera")


class CameraConfig:
    """Per-camera configuration with optional overrides."""

    def __init__(self, junction_id: str, source, overrides: dict = None):
        self.junction_id = junction_id
        self.source = source
        self.overrides = overrides or {}
        self.enabled = True
        self.status = "IDLE"
        self.last_frame_time = 0
        self.frame_count = 0
        self.error_count = 0

    def get(self, key: str, default=None):
        """Get config value with per-camera override."""
        return self.overrides.get(key, default)


class MultiCameraManager:
    """Manages multiple camera inputs for junction-level coordination.

    Usage:
        mcm = MultiCameraManager()
        mcm.add_camera("J1", "video.mp4")
        mcm.add_camera("J2", "rtsp://cam2/stream")
        cameras = mcm.get_active_cameras()
    """

    def __init__(self):
        self._cameras: Dict[str, CameraConfig] = {}
        self._lock = threading.Lock()
        self._shared_plates: Dict[str, dict] = {}  # plate -> {junction, time, ...}

    def add_camera(self, junction_id: str, source, overrides: dict = None):
        """Register a camera source for a junction."""
        with self._lock:
            self._cameras[junction_id] = CameraConfig(
                junction_id, source, overrides
            )
        log.info(f"Camera registered: {junction_id} → {source}")

    def remove_camera(self, junction_id: str):
        with self._lock:
            self._cameras.pop(junction_id, None)

    def get_camera(self, junction_id: str) -> Optional[CameraConfig]:
        with self._lock:
            return self._cameras.get(junction_id)

    def get_active_cameras(self) -> List[CameraConfig]:
        with self._lock:
            return [c for c in self._cameras.values() if c.enabled]

    def update_status(self, junction_id: str, status: str):
        with self._lock:
            cam = self._cameras.get(junction_id)
            if cam:
                cam.status = status
                cam.last_frame_time = time.time()

    def report_error(self, junction_id: str):
        with self._lock:
            cam = self._cameras.get(junction_id)
            if cam:
                cam.error_count += 1
                cam.status = "ERROR"

    # ── Cross-camera vehicle tracking ──────────────────────────

    def register_plate(self, plate: str, junction_id: str, vehicle_type: str = ""):
        """Register a plate sighting for cross-camera tracking."""
        with self._lock:
            self._shared_plates[plate] = {
                "last_junction": junction_id,
                "last_seen": time.time(),
                "vehicle_type": vehicle_type,
                "junctions_visited": list(set(
                    self._shared_plates.get(plate, {}).get("junctions_visited", [])
                    + [junction_id]
                )),
            }

    def get_plate_history(self, plate: str) -> dict:
        with self._lock:
            return self._shared_plates.get(plate, {})

    def get_cross_camera_plates(self) -> Dict[str, dict]:
        """Get plates seen at multiple junctions."""
        with self._lock:
            return {
                plate: info for plate, info in self._shared_plates.items()
                if len(info.get("junctions_visited", [])) > 1
            }

    # ── Status ─────────────────────────────────────────────────

    def get_status(self) -> dict:
        with self._lock:
            return {
                "cameras": {
                    jid: {
                        "source": str(cam.source),
                        "status": cam.status,
                        "frames": cam.frame_count,
                        "errors": cam.error_count,
                        "enabled": cam.enabled,
                    }
                    for jid, cam in self._cameras.items()
                },
                "tracked_plates": len(self._shared_plates),
                "cross_camera_plates": len(self.get_cross_camera_plates()),
            }


# Global instance
_manager = None
_init_lock = threading.Lock()


def get_camera_manager() -> MultiCameraManager:
    """Get or create the global camera manager."""
    global _manager
    if _manager is None:
        with _init_lock:
            if _manager is None:
                _manager = MultiCameraManager()
                # Auto-register configured junctions
                for jid, source in JUNCTIONS.items():
                    overrides = CAMERA_CONFIGS.get(jid, {})
                    _manager.add_camera(jid, source, overrides)
    return _manager
