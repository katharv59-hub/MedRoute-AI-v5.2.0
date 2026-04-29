import queue
import time
from logger import get_logger

log = get_logger("queue_mgr")

class DropOldestQueue:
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

class PipelineQueues:
    def __init__(self, maxsize=5):
        self.frame_queue = DropOldestQueue(maxsize=maxsize, name="frame_queue")
        self.detection_queue = DropOldestQueue(maxsize=maxsize, name="detection_queue")
        self.processed_frame_queue = DropOldestQueue(maxsize=maxsize, name="processed_frame_queue")
        self.logging_queue = DropOldestQueue(maxsize=5, name="logging_queue")

    def get_stats(self):
        return {
            "fq": self.frame_queue.qsize(),
            "dq": self.detection_queue.qsize(),
            "pq": self.processed_frame_queue.qsize(),
            "lq": self.logging_queue.qsize(),
            "fq_drops": self.frame_queue.drop_count,
            "dq_drops": self.detection_queue.drop_count,
            "pq_drops": self.processed_frame_queue.drop_count,
        }
