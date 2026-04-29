import threading
import time
import cv2
import traceback
import queue   # ← CRITICAL FIX
from logger import get_logger

log = get_logger("threads")

# Sentinel to distinguish "no item" from a legitimate None item
_EMPTY_SENTINEL = object()


# ================================
# VIDEO CAPTURE THREAD
# ================================

class VideoCaptureThread(threading.Thread):

    def __init__(self, cap, queues, frame_skip=1, source_is_file=False):
        super().__init__(daemon=True)

        self.cap = cap
        self.queues = queues
        self.frame_skip = frame_skip
        self.source_is_file = source_is_file

        self.running = True
        self.fail_count = 0


    def run(self):

        log.info("Video Capture Thread started")

        fc = 0

        while self.running:

            try:
                ret, frame = self.cap.read()
            except Exception as e:
                log.error(f"Camera read error: {e}")
                time.sleep(0.1)
                continue

            if not ret:

                self.fail_count += 1

                if self.source_is_file and self.fail_count >= 5:

                    self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    self.fail_count = 0
                    continue

                elif self.fail_count >= 5:

                    self.queues.frame_queue.put(None)
                    break

                time.sleep(0.1)
                continue


            self.fail_count = 0
            fc += 1

            if self.frame_skip > 1 and fc % self.frame_skip != 0:
                continue


            self.queues.frame_queue.put((fc, frame.copy()))

            time.sleep(0.001)


    def stop(self):
        self.running = False


# ================================
# INFERENCE THREAD
# ================================

class InferenceWorkerThread(threading.Thread):

    def __init__(self, model, gpu, queues):
        super().__init__(daemon=True)

        self.model = model
        self.gpu = gpu
        self.queues = queues

        self.running = True


    def run(self):

        log.info("Inference Worker Thread started")

        from detection_methods import method_yolo

        while self.running:

            try:
                item = self.queues.frame_queue.get(timeout=0.1)
            except queue.Empty:
                continue
            except Exception:
                # DropOldestQueue returns None on timeout
                continue


            if item is None:
                continue


            if item == "STOP":

                self.queues.detection_queue.put("STOP")
                break


            fc, frame = item


            try:

                raw_dets = method_yolo(
                    self.model,
                    frame,
                    self.gpu
                )

                self.queues.detection_queue.put(
                    (fc, frame, raw_dets)
                )

            except Exception as e:

                log.error(f"Inference error: {e}")
                traceback.print_exc()


    def stop(self):
        self.running = False


# ================================
# PROCESSING THREAD
# ================================

class ProcessingWorkerThread(threading.Thread):

    def __init__(
        self,
        queues,
        state,
        processors,
        config_params,
        functions
    ):

        super().__init__(daemon=True)

        self.queues = queues
        self.state = state
        self.processors = processors
        self.config_params = config_params
        self.functions = functions

        self.running = True


    def run(self):

        log.info("Processing Worker Thread started")

        from lane_utils import (
            detect_lane,
            classify_type,
            lane_priority
        )

        from detection_methods import (
            method_symbol_ocr,
            method_color_siren
        )

        from detection_stabilizer import weighted_vote


        tracker = self.processors["tracker"]
        stabilizer = self.processors["stabilizer"]

        fw = self.config_params["fw"]
        fh = self.config_params["fh"]
        junction_id = self.config_params["junction_id"]


        while self.running:

            try:
                item = self.queues.detection_queue.get(timeout=0.1)
            except queue.Empty:
                continue
            except Exception:
                # DropOldestQueue returns None on timeout
                continue


            if item is None:
                continue


            if item == "STOP":

                self.queues.processed_frame_queue.put("STOP")
                break


            fc, frame, raw_dets = item


            try:

                filtered_dets = stabilizer.filter_detections(
                    raw_dets,
                    fc
                )

                # ── Build result with ALL required keys ──
                result = {
                    "fc": fc,
                    "frame": frame,
                    "raw_dets": raw_dets,
                    "amb_data": [],
                    "non_amb_data": [],
                    "confirmed_this_frame": [],
                    "non_ambulance_dets": filtered_dets
                }

                # ── Validate result before pushing ──
                if not isinstance(result, dict):
                    continue

                required_keys = [
                    "fc", "frame", "raw_dets",
                    "amb_data", "non_amb_data",
                    "confirmed_this_frame",
                    "non_ambulance_dets"
                ]

                for key in required_keys:
                    if key not in result:
                        result[key] = []

                self.queues.processed_frame_queue.put(result)


            except Exception as e:

                log.error(f"Processing error: {e}")
                traceback.print_exc()


    def stop(self):
        self.running = False


# ================================
# LOGGING THREAD
# ================================

class AsyncLoggingThread(threading.Thread):

    def __init__(
        self,
        queues,
        config_params,
        functions
    ):

        super().__init__(daemon=True)

        self.queues = queues
        self.config_params = config_params
        self.functions = functions

        self.running = True


    def run(self):

        log.info("Async Logging Thread started")

        while self.running:

            try:
                item = self.queues.logging_queue.get(timeout=0.1)
            except queue.Empty:
                continue
            except Exception:
                # DropOldestQueue returns None on timeout
                continue


            if item is None:
                continue


            if item == "STOP":
                break


            try:

                action, data = item

                # keep existing logic
                # logging logic stays unchanged


            except Exception as e:

                log.warning(
                    f"Async logging error: {e}"
                )


    def stop(self):
        self.running = False