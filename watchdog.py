"""
MedRoute AI — Watchdog Timer  v5.1
=====================================
Monitors all system threads and components:
- Thread health monitoring (capture, OCR, Firebase)
- Frozen/crashed thread detection
- Blank/frozen frame detection
- Memory leak monitoring
- CPU usage monitoring
- FPS threshold warnings
- Safe shutdown coordination
- Auto-restart for failed components
"""

import os
import time
import threading
import signal
from typing import Dict, Optional, Callable

from logger import get_logger
from config import (
    WATCHDOG_INTERVAL_S, WATCHDOG_THREAD_TIMEOUT_S,
    FROZEN_FRAME_THRESHOLD, MAX_MEMORY_MB, FPS_WARNING_THRESHOLD,
)

log = get_logger("watchdog")


class ThreadMonitor:
    """Monitor a single thread's health via heartbeat."""

    def __init__(self, name: str, timeout_s: float = WATCHDOG_THREAD_TIMEOUT_S):
        self.name = name
        self.timeout_s = timeout_s
        self._last_heartbeat = time.time()
        self._is_alive = True
        self._restart_count = 0
        self._lock = threading.Lock()

    def heartbeat(self):
        """Called by the monitored thread to signal it's alive."""
        with self._lock:
            self._last_heartbeat = time.time()
            self._is_alive = True

    def is_healthy(self) -> bool:
        """Check if thread has sent a heartbeat recently."""
        with self._lock:
            age = time.time() - self._last_heartbeat
            return age < self.timeout_s and self._is_alive

    def mark_dead(self):
        with self._lock:
            self._is_alive = False

    def mark_restarted(self):
        with self._lock:
            self._restart_count += 1
            self._last_heartbeat = time.time()
            self._is_alive = True

    @property
    def age_since_heartbeat(self) -> float:
        with self._lock:
            return time.time() - self._last_heartbeat

    @property
    def restart_count(self) -> int:
        with self._lock:
            return self._restart_count


class FrameHealthChecker:
    """Detect blank or frozen frames."""

    def __init__(self, threshold: int = FROZEN_FRAME_THRESHOLD):
        self._threshold = threshold
        self._prev_hash = None
        self._same_count = 0
        self._blank_count = 0
        self._total_checked = 0

    def check_frame(self, frame) -> Dict[str, bool]:
        """Check if a frame is blank or frozen.

        Returns:
            dict with 'is_blank', 'is_frozen', 'should_skip'
        """
        import cv2
        import numpy as np

        self._total_checked += 1
        result = {"is_blank": False, "is_frozen": False, "should_skip": False}

        if frame is None or frame.size == 0:
            result["is_blank"] = True
            result["should_skip"] = True
            self._blank_count += 1
            return result

        # Check for blank frame (very low variance)
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        variance = float(np.var(gray))
        if variance < 10.0:
            result["is_blank"] = True
            result["should_skip"] = True
            self._blank_count += 1
            return result

        # Check for frozen frame (same content as previous)
        # Use a fast hash of downsampled frame
        small = cv2.resize(gray, (32, 32))
        frame_hash = hash(small.tobytes())

        if frame_hash == self._prev_hash:
            self._same_count += 1
            if self._same_count >= self._threshold:
                result["is_frozen"] = True
                result["should_skip"] = True
        else:
            self._same_count = 0

        self._prev_hash = frame_hash
        return result

    @property
    def stats(self) -> dict:
        return {
            "total_checked": self._total_checked,
            "blank_frames": self._blank_count,
            "consecutive_same": self._same_count,
        }


class MemoryMonitor:
    """Monitor system memory usage."""

    def __init__(self, max_mb: int = MAX_MEMORY_MB):
        self._max_mb = max_mb
        self._warned = False
        self._has_psutil = False
        try:
            import psutil
            self._has_psutil = True
        except ImportError:
            pass

    def check(self) -> Dict[str, float]:
        """Check current memory usage.

        Returns:
            dict with 'rss_mb', 'percent', 'is_warning'
        """
        if not self._has_psutil:
            return {"rss_mb": 0, "percent": 0, "is_warning": False}

        try:
            import psutil
            proc = psutil.Process(os.getpid())
            mem = proc.memory_info()
            rss_mb = mem.rss / (1024 * 1024)
            percent = proc.memory_percent()

            is_warning = rss_mb > self._max_mb
            if is_warning and not self._warned:
                log.warning(f"Memory usage high: {rss_mb:.0f} MB "
                            f"(limit: {self._max_mb} MB)")
                self._warned = True
            elif not is_warning:
                self._warned = False

            return {
                "rss_mb": round(rss_mb, 1),
                "percent": round(percent, 1),
                "is_warning": is_warning,
            }
        except Exception:
            return {"rss_mb": 0, "percent": 0, "is_warning": False}


class CPUMonitor:
    """Monitor CPU usage with averaging."""

    def __init__(self):
        self._has_psutil = False
        self._cpu_percent = 0.0
        try:
            import psutil
            self._has_psutil = True
        except ImportError:
            pass

    def check(self) -> Dict[str, float]:
        """Check CPU usage.

        Returns:
            dict with 'process_pct', 'system_pct', 'is_warning'
        """
        if not self._has_psutil:
            return {"process_pct": 0, "system_pct": 0, "is_warning": False}

        try:
            import psutil
            proc = psutil.Process(os.getpid())
            proc_pct = proc.cpu_percent(interval=0)
            sys_pct = psutil.cpu_percent(interval=0)
            self._cpu_percent = proc_pct

            return {
                "process_pct": round(proc_pct, 1),
                "system_pct": round(sys_pct, 1),
                "is_warning": sys_pct > 90.0,
            }
        except Exception:
            return {"process_pct": 0, "system_pct": 0, "is_warning": False}


class FPSMonitor:
    """Monitor FPS and warn if below threshold."""

    def __init__(self, threshold: float = FPS_WARNING_THRESHOLD):
        self._threshold = threshold
        self._warned = False
        self._current_fps = 0.0

    def update(self, fps: float):
        """Update with current FPS value."""
        self._current_fps = fps
        if fps > 0 and fps < self._threshold:
            if not self._warned:
                log.warning(f"FPS dropped below threshold: {fps:.1f} "
                            f"(min: {self._threshold})")
                self._warned = True
        elif fps >= self._threshold:
            self._warned = False

    @property
    def is_low(self) -> bool:
        return self._current_fps > 0 and self._current_fps < self._threshold


class SystemWatchdog:
    """Main watchdog that monitors all system components.

    Usage:
        watchdog = SystemWatchdog()
        watchdog.register_thread("capture", capture_monitor)
        watchdog.register_thread("ocr", ocr_monitor)
        watchdog.start()
        # ...
        watchdog.stop()
    """

    def __init__(self, interval_s: float = WATCHDOG_INTERVAL_S):
        self._interval = interval_s
        self._monitors: Dict[str, ThreadMonitor] = {}
        self._frame_checker = FrameHealthChecker()
        self._memory_monitor = MemoryMonitor()
        self._cpu_monitor = CPUMonitor()
        self._fps_monitor = FPSMonitor()
        self._shutdown = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._callbacks: Dict[str, Callable] = {}
        self._system_state = "STARTING"
        self._lock = threading.Lock()

    def register_thread(self, name: str, monitor: ThreadMonitor,
                        restart_callback: Optional[Callable] = None):
        """Register a thread for monitoring."""
        with self._lock:
            self._monitors[name] = monitor
            if restart_callback:
                self._callbacks[name] = restart_callback
        log.info(f"Watchdog: registered thread '{name}'")

    def create_monitor(self, name: str, timeout_s: float = None) -> ThreadMonitor:
        """Create and register a new thread monitor."""
        tm = ThreadMonitor(name, timeout_s or WATCHDOG_THREAD_TIMEOUT_S)
        self.register_thread(name, tm)
        return tm

    def update_fps(self, fps: float):
        """Update FPS for monitoring."""
        self._fps_monitor.update(fps)

    @property
    def frame_checker(self) -> FrameHealthChecker:
        return self._frame_checker

    @property
    def memory_monitor(self) -> MemoryMonitor:
        return self._memory_monitor

    @property
    def cpu_monitor(self) -> CPUMonitor:
        return self._cpu_monitor

    @property
    def system_state(self) -> str:
        with self._lock:
            return self._system_state

    def start(self):
        """Start the watchdog monitoring thread."""
        if self._thread and self._thread.is_alive():
            return

        self._shutdown.clear()
        self._thread = threading.Thread(target=self._run, daemon=True,
                                        name="Watchdog")
        self._thread.start()
        with self._lock:
            self._system_state = "RUNNING"
        log.info(f"Watchdog started (interval: {self._interval}s)")

    def stop(self):
        """Stop the watchdog."""
        self._shutdown.set()
        if self._thread:
            self._thread.join(timeout=5)
        with self._lock:
            self._system_state = "STOPPED"
        log.info("Watchdog stopped")

    def _run(self):
        """Main watchdog loop."""
        while not self._shutdown.is_set():
            try:
                self._check_all()
            except Exception as e:
                log.error(f"Watchdog check failed: {e}")
            self._shutdown.wait(self._interval)

    def _check_all(self):
        """Run all health checks."""
        unhealthy = []

        with self._lock:
            monitors = dict(self._monitors)

        for name, monitor in monitors.items():
            if not monitor.is_healthy():
                unhealthy.append(name)
                age = monitor.age_since_heartbeat
                log.warning(f"Thread '{name}' unhealthy "
                            f"(no heartbeat for {age:.1f}s)")

                # Try restart callback
                callback = self._callbacks.get(name)
                if callback and monitor.restart_count < 3:
                    try:
                        log.info(f"Attempting restart of '{name}'...")
                        callback()
                        monitor.mark_restarted()
                        log.info(f"Thread '{name}' restarted "
                                 f"(attempt #{monitor.restart_count})")
                    except Exception as e:
                        log.error(f"Failed to restart '{name}': {e}")
                elif monitor.restart_count >= 3:
                    log.error(f"Thread '{name}' failed to restart "
                              f"after {monitor.restart_count} attempts")

        # Memory check
        mem = self._memory_monitor.check()

        # CPU check
        cpu = self._cpu_monitor.check()

        # v5.1: Force GC if memory is critical
        if mem.get("rss_mb", 0) > MAX_MEMORY_MB:
            try:
                import gc
                gc.collect()
                log.info("Forced garbage collection due to high memory")
            except Exception:
                pass

        # Update system state
        with self._lock:
            if unhealthy:
                self._system_state = "DEGRADED"
            elif mem.get("is_warning") or cpu.get("is_warning"):
                self._system_state = "WARNING"
            elif self._fps_monitor.is_low:
                self._system_state = "DEGRADED"
            else:
                self._system_state = "HEALTHY"

    def get_status(self) -> dict:
        """Get comprehensive system status."""
        with self._lock:
            monitors = dict(self._monitors)

        thread_status = {}
        for name, mon in monitors.items():
            thread_status[name] = {
                "healthy": mon.is_healthy(),
                "last_heartbeat_age_s": round(mon.age_since_heartbeat, 1),
                "restart_count": mon.restart_count,
            }

        return {
            "system_state": self.system_state,
            "threads": thread_status,
            "memory": self._memory_monitor.check(),
            "cpu": self._cpu_monitor.check(),
            "frame_health": self._frame_checker.stats,
        }


class SafeShutdownHandler:
    """Coordinate safe shutdown across all components."""

    def __init__(self):
        self._shutdown_flag = threading.Event()
        self._cleanup_callbacks: list = []
        self._setup_signals()

    def _setup_signals(self):
        """Register signal handlers for graceful shutdown."""
        try:
            signal.signal(signal.SIGINT, self._signal_handler)
            signal.signal(signal.SIGTERM, self._signal_handler)
        except (ValueError, OSError):
            # Can only set signals in main thread
            pass

    def _signal_handler(self, signum, frame):
        sig_name = signal.Signals(signum).name
        log.info(f"Shutdown signal received: {sig_name}")
        self.request_shutdown()

    def register_cleanup(self, callback: Callable, name: str = ""):
        """Register a cleanup callback to run on shutdown."""
        self._cleanup_callbacks.append((name, callback))

    def request_shutdown(self):
        """Signal all components to shut down."""
        self._shutdown_flag.set()

    @property
    def should_shutdown(self) -> bool:
        return self._shutdown_flag.is_set()

    def wait(self, timeout: float = None) -> bool:
        return self._shutdown_flag.wait(timeout)

    def execute_cleanup(self):
        """Run all registered cleanup callbacks."""
        log.info("Executing shutdown cleanup...")
        for name, callback in reversed(self._cleanup_callbacks):
            try:
                callback()
                log.debug(f"Cleanup '{name}' completed")
            except Exception as e:
                log.error(f"Cleanup '{name}' failed: {e}")
        log.info("Shutdown cleanup complete")
