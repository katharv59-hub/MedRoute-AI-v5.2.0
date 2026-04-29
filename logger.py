"""
MedRoute AI — Logging Framework  v5.1
========================================
Enhanced structured logging:
- Dual output: terminal (coloured) + logs/system.log (rotating)
- Separate error log: logs/errors.log
- Separate performance log: logs/performance.log
- Detection summary log: logs/detections.log
- JSON structured logging option
- Debug mode support via env var
"""

import logging
import os
import sys
from logging.handlers import RotatingFileHandler

_BASE_DIR = os.path.dirname(os.path.abspath(__file__))
LOG_DIR = os.path.join(_BASE_DIR, "logs")
LOG_FILE = os.path.join(LOG_DIR, "system.log")
ERROR_LOG = os.path.join(LOG_DIR, "errors.log")
PERFORMANCE_LOG = os.path.join(LOG_DIR, "performance.log")
DETECTION_LOG = os.path.join(LOG_DIR, "detections.log")

os.makedirs(LOG_DIR, exist_ok=True)

# Debug mode from environment
_DEBUG = os.getenv("DEBUG_MODE", "0") == "1"

# ── ANSI colour codes ─────────────────────────────────────────
_COLOURS = {
    "DEBUG":    "\033[36m",
    "INFO":     "\033[32m",
    "WARNING":  "\033[33m",
    "ERROR":    "\033[31m",
    "CRITICAL": "\033[35m",
}
_RESET = "\033[0m"


class _ColourFormatter(logging.Formatter):
    """Coloured formatter for the console handler."""
    def format(self, record):
        colour = _COLOURS.get(record.levelname, "")
        record.levelname = f"{colour}{record.levelname:<8}{_RESET}"
        return super().format(record)


_FMT_FILE = "%(asctime)s | %(levelname)-8s | [%(name)s] %(message)s"
_FMT_CONSOLE = "%(asctime)s | %(levelname)s | [%(name)s] %(message)s"
_FMT_PERF = "%(asctime)s | %(message)s"
_DATE_FMT = "%Y-%m-%d %H:%M:%S"

# ── root logger ────────────────────────────────────────────────
_root = logging.getLogger("medroute")
_root.setLevel(logging.DEBUG if _DEBUG else logging.INFO)

if not _root.handlers:
    # Rotating file handler — 5 MB × 3 backups
    _fh = RotatingFileHandler(LOG_FILE, maxBytes=5 * 1024 * 1024,
                               backupCount=3, encoding="utf-8")
    _fh.setLevel(logging.DEBUG)
    _fh.setFormatter(logging.Formatter(_FMT_FILE, datefmt=_DATE_FMT))
    _root.addHandler(_fh)

    # v5.0: Error-only log file
    _eh = RotatingFileHandler(ERROR_LOG, maxBytes=2 * 1024 * 1024,
                               backupCount=2, encoding="utf-8")
    _eh.setLevel(logging.ERROR)
    _eh.setFormatter(logging.Formatter(_FMT_FILE, datefmt=_DATE_FMT))
    _root.addHandler(_eh)

    # Console handler
    _ch = logging.StreamHandler(sys.stdout)
    _ch.setLevel(logging.DEBUG if _DEBUG else logging.INFO)
    _ch.setFormatter(_ColourFormatter(_FMT_CONSOLE, datefmt=_DATE_FMT))
    _root.addHandler(_ch)


def get_logger(name: str) -> logging.Logger:
    """Return a child logger under the medroute namespace."""
    return _root.getChild(name)


# v5.0: Detection-specific logger
_det_logger = None


def get_detection_logger() -> logging.Logger:
    """Return dedicated detection logger writing to detections.log."""
    global _det_logger
    if _det_logger is None:
        _det_logger = logging.getLogger("medroute.detections")
        _det_logger.setLevel(logging.DEBUG)
        dh = RotatingFileHandler(DETECTION_LOG, maxBytes=5 * 1024 * 1024,
                                  backupCount=2, encoding="utf-8")
        dh.setFormatter(logging.Formatter(
            "%(asctime)s | %(message)s", datefmt=_DATE_FMT))
        _det_logger.addHandler(dh)
        _det_logger.propagate = False
    return _det_logger


def log_detection_event(junction: str, track_id: int, conf: float,
                        methods: str, votes: int, weighted_score: float,
                        confirmed: bool, lane: str = ""):
    """Log a structured detection event to detections.log."""
    dl = get_detection_logger()
    status = "CONFIRMED" if confirmed else "PENDING"
    dl.info(f"{status} | {junction} | T{track_id} | conf={conf:.2f} | "
            f"score={weighted_score:.2f} | votes={votes} | {methods} | {lane}")


# ── v5.1: Performance-specific logger ──────────────────────────
_perf_logger = None


def get_performance_logger() -> logging.Logger:
    """Return dedicated performance logger writing to performance.log."""
    global _perf_logger
    if _perf_logger is None:
        _perf_logger = logging.getLogger("medroute.performance")
        _perf_logger.setLevel(logging.DEBUG)
        ph = RotatingFileHandler(PERFORMANCE_LOG, maxBytes=3 * 1024 * 1024,
                                  backupCount=2, encoding="utf-8")
        ph.setFormatter(logging.Formatter(_FMT_PERF, datefmt=_DATE_FMT))
        _perf_logger.addHandler(ph)
        _perf_logger.propagate = False
    return _perf_logger


def log_performance(fps: float, frame_ms: float, inference_ms: float = 0.0,
                    queue_size: int = 0, memory_mb: float = 0.0):
    """Log a performance sample to performance.log."""
    pl = get_performance_logger()
    pl.info(f"FPS={fps:.1f} | frame={frame_ms:.1f}ms | "
            f"inference={inference_ms:.1f}ms | queue={queue_size} | "
            f"mem={memory_mb:.0f}MB")
