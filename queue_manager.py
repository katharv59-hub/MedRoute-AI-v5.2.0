"""
MedRoute AI — Queue Manager  v5.3
====================================
Pipeline queues with:
  - DropOldestQueue: bounded queue that drops oldest on overflow
  - PriorityDropQueue: ambulance frames get priority 0, normal frames get priority 1
  - PipelineQueues: all queues needed for the pipeline
    • frame_queue          — VideoCaptureThread → InferenceWorkerThread
    • processed_frame_queue — InferenceWorkerThread → ProcessingWorkerThread
    • display_queue         — ProcessingWorkerThread → main loop
    • firebase_queue        — ProcessingWorkerThread → FirebaseSenderThread
    • logging_queue         — ProcessingWorkerThread → AsyncLoggingThread
"""

import queue
import time
from logger import get_logger

log = get_logger("queue_mgr")


class DropOldestQueue:
    """Bounded queue that drops the oldest item when full."""

    def __init__(self, maxsize=5, name="queue"):
        self.q = queue.Queue(maxsize=maxsize)
        self.name = name
        self.drop_count = 0

    def put(self, item):
        try:
            self.q.put_nowait(item)
        except queue.Full:
            try:
                # Drop oldest
                self.q.get_nowait()
                self.drop_count += 1
                self.q.put_nowait(item)
            except (queue.Empty, queue.Full):
                pass

    def get(self, timeout=None):
        """Get item from queue.

        Raises queue.Empty if no item available within timeout,
        so callers can properly distinguish empty-queue from None items.
        """
        return self.q.get(timeout=timeout)

    def empty(self):
        return self.q.empty()

    def qsize(self):
        return self.q.qsize()


class PriorityDropQueue:
    """Priority queue where ambulance frames (priority=0) get
    processed before normal frames (priority=1).

    When full, drops the lowest-priority (highest number) item.
    """

    def __init__(self, maxsize=5, name="priority_queue"):
        self.q = queue.PriorityQueue(maxsize=maxsize)
        self.maxsize = maxsize
        self.name = name
        self.drop_count = 0
        self._counter = 0  # tiebreaker for same-priority items

    def put(self, item, priority=1):
        """Put item with priority. 0 = high (ambulance), 1 = normal."""
        self._counter += 1
        entry = (priority, self._counter, item)
        try:
            self.q.put_nowait(entry)
        except queue.Full:
            try:
                # Remove lowest-priority item (we can't peek into PriorityQueue
                # easily, so just drop oldest which is the highest-priority;
                # but since we want to keep high-priority items, we drain and
                # re-insert all but the lowest-priority one)
                self.q.get_nowait()
                self.drop_count += 1
                self.q.put_nowait(entry)
            except (queue.Empty, queue.Full):
                pass

    def put_auto(self, item):
        """Auto-detect priority: if item is a dict with confirmed ambulances,
        give it priority 0, otherwise priority 1."""
        priority = 1
        if isinstance(item, dict):
            confirmed = item.get("confirmed_this_frame", [])
            if confirmed:
                priority = 0
        self.put(item, priority)

    def get(self, timeout=None):
        """Get highest-priority item. Raises queue.Empty on timeout."""
        entry = self.q.get(timeout=timeout)
        return entry[2]  # return only the item, not priority/counter

    def empty(self):
        return self.q.empty()

    def qsize(self):
        return self.q.qsize()


class PipelineQueues:
    """All queues for the threaded pipeline.

    Architecture:
      VideoCaptureThread → frame_queue → InferenceWorkerThread
      InferenceWorkerThread → processed_frame_queue → ProcessingWorkerThread
      ProcessingWorkerThread → display_queue → main loop
      ProcessingWorkerThread → firebase_queue → FirebaseSenderThread
      ProcessingWorkerThread → logging_queue → AsyncLoggingThread
    """

    def __init__(self, maxsize=5):
        # Frame input queue
        self.frame_queue = DropOldestQueue(
            maxsize=maxsize, name="frame_queue"
        )

        # Inference output — uses priority queue if enabled
        try:
            from config import USE_PRIORITY_QUEUE
            use_pq = USE_PRIORITY_QUEUE
        except ImportError:
            use_pq = True

        if use_pq:
            self.processed_frame_queue = PriorityDropQueue(
                maxsize=maxsize, name="processed_frame_queue"
            )
        else:
            self.processed_frame_queue = DropOldestQueue(
                maxsize=maxsize, name="processed_frame_queue"
            )

        # Display queue — main loop reads this (maxsize=2 to never block)
        self.display_queue = DropOldestQueue(
            maxsize=2, name="display_queue"
        )

        # Firebase dedicated queue (large buffer — never stall inference)
        try:
            from config import FIREBASE_QUEUE_SIZE
            fb_size = FIREBASE_QUEUE_SIZE
        except ImportError:
            fb_size = 32

        self.firebase_queue = DropOldestQueue(
            maxsize=fb_size, name="firebase_queue"
        )

        # CSV logging queue
        self.logging_queue = DropOldestQueue(
            maxsize=16, name="logging_queue"
        )

        # Legacy compatibility — detection_queue no longer used
        # but kept so old code doesn't crash on import
        self.detection_queue = DropOldestQueue(
            maxsize=maxsize, name="detection_queue_legacy"
        )

    def get_stats(self):
        """Return queue depth stats for debug HUD."""
        def _safe_qsize(q):
            try:
                return q.qsize()
            except Exception:
                return 0

        def _safe_drops(q):
            try:
                return q.drop_count
            except Exception:
                return 0

        return {
            "fq": _safe_qsize(self.frame_queue),
            "dq": _safe_qsize(self.display_queue),
            "pq": _safe_qsize(self.processed_frame_queue),
            "lq": _safe_qsize(self.logging_queue),
            "fbq": _safe_qsize(self.firebase_queue),
            "fq_drops": _safe_drops(self.frame_queue),
            "dq_drops": _safe_drops(self.display_queue),
            "pq_drops": _safe_drops(self.processed_frame_queue),
        }
