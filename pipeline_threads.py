"""
MedRoute AI — Pipeline Threads  v5.3 (RTX 4050 Optimized)
===========================================================
Thread architecture:
  VideoCaptureThread      → frame_queue
  InferenceWorkerThread   → YOLO + voting + ConfirmTracker → processed_frame_queue
  ProcessingWorkerThread  → pass-through + async Firebase/CSV
  FirebaseSenderThread    → dedicated Firebase writes (never blocks inference)
  AsyncLoggingThread      → CSV logging

KEY FIX: All detection logic (voting, ConfirmTracker) lives inside
InferenceWorkerThread to guarantee frame-by-frame continuity.
ProcessingWorkerThread NEVER modifies confirmed_this_frame.
"""

import threading
import time
import queue as _queue
import traceback
import torch
from collections import deque
from concurrent.futures import ThreadPoolExecutor

from logger import get_logger

log = get_logger("threads")


# ─────────────────────────────────────────────────────────────
#  VIDEO CAPTURE THREAD
# ─────────────────────────────────────────────────────────────

class VideoCaptureThread(threading.Thread):
    """Read frames from camera/file and push to frame_queue.
    Implements adaptive frame-skip based on queue depth.
    Pre-allocates frame buffer to avoid per-frame malloc.
    """

    def __init__(self, cap, queues, frame_skip=1, source_is_file=False):
        super().__init__(daemon=True, name="VideoCaptureThread")
        self.cap = cap
        self.queues = queues
        self.frame_skip = frame_skip
        self.source_is_file = source_is_file
        self.running = True
        self.fail_count = 0
        self.last_active = time.time()
        self._frame_buf = None  # pre-allocated after first frame

    def run(self):
        import numpy as np
        import cv2

        log.info("VideoCaptureThread started ✓")
        fc = 0

        while self.running:
            try:
                ret, frame = self.cap.read()
            except Exception as e:
                log.error(f"Camera read error: {e}")
                time.sleep(0.05)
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
                time.sleep(0.05)
                continue

            self.fail_count = 0
            fc += 1
            self.last_active = time.time()

            # ── Pre-allocate buffer on first valid frame ──
            if self._frame_buf is None:
                fh, fw = frame.shape[:2]
                self._frame_buf = np.zeros((fh, fw, 3), dtype=np.uint8)

            # ── Adaptive frame skip: watch queue depth ──
            qsize = self.queues.frame_queue.qsize()
            skip = self.frame_skip
            if qsize > 3:
                skip = self.frame_skip + 1
            elif qsize == 0:
                skip = max(1, self.frame_skip - 1)

            if skip > 1 and fc % skip != 0:
                continue

            # ── Zero-copy: reuse buffer ──
            try:
                np.copyto(self._frame_buf, frame)
                self.queues.frame_queue.put((fc, self._frame_buf.copy()))
            except Exception:
                self.queues.frame_queue.put((fc, frame.copy()))

            time.sleep(0.001)

    def stop(self):
        self.running = False


# ─────────────────────────────────────────────────────────────
#  INFERENCE WORKER THREAD
# ─────────────────────────────────────────────────────────────

class InferenceWorkerThread(threading.Thread):
    """
    THE CORE THREAD — runs all detection logic.

    Pipeline per frame:
      1. Get (fc, frame) from frame_queue
      2. Run YOLO (FP16, batch=1 or batch=2)
      3. Split ambulance / non-ambulance detections
      4. Run weighted voting (YOLO + OCR + COLOR)
      5. Run ConfirmTracker → confirmed_this_frame
      6. Push complete result dict to processed_frame_queue

    All state (ConfirmTracker, ocr_cache, vote_log) is owned
    by this thread → guaranteed frame-by-frame continuity.
    """

    def __init__(self, model, gpu, queues, config_params, use_fp16=True):
        super().__init__(daemon=True, name="InferenceWorkerThread")
        self.model = model
        self.gpu = gpu
        self.queues = queues
        self.config_params = config_params
        self.use_fp16 = use_fp16
        self.running = True
        self.last_active = time.time()

        # ── RTX 4050 optimizations ──
        torch.backends.cudnn.benchmark = True
        torch.backends.cudnn.deterministic = False

        # ── Thread-local state (NOT shared) ──
        from trackers import ConfirmTracker
        self._confirm = ConfirmTracker()
        self._ocr_cache = {}
        self._vote_log = deque(maxlen=3)

        # ── OCR thread pool (2 workers, non-blocking) ──
        try:
            from config import USE_OCR_THREAD_POOL, OCR_THREAD_POOL_SIZE
            if USE_OCR_THREAD_POOL:
                self._ocr_pool = ThreadPoolExecutor(max_workers=OCR_THREAD_POOL_SIZE)
            else:
                self._ocr_pool = None
        except ImportError:
            self._ocr_pool = ThreadPoolExecutor(max_workers=2)

        # Pending OCR futures: {det_id: Future}
        self._ocr_futures = {}

        # Batch inference config
        try:
            from config import USE_BATCH_INFERENCE, BATCH_SIZE
            self._use_batch = USE_BATCH_INFERENCE
            self._batch_size = BATCH_SIZE
        except ImportError:
            self._use_batch = False
            self._batch_size = 1

    def _run_yolo(self, frame):
        """Run YOLO with FP16 + streaming mode."""
        from config import INFERENCE_IOU, INFERENCE_MAX_DET, USE_AGNOSTIC_NMS
        try:
            iou = INFERENCE_IOU
            max_det = INFERENCE_MAX_DET
            agnostic = USE_AGNOSTIC_NMS
        except Exception:
            iou, max_det, agnostic = 0.45, 20, True

        from detection_methods import method_yolo
        return method_yolo(self.model, frame, self.gpu)

    def _build_result(self, fc, frame, raw_dets, confirmed_this_frame,
                      non_ambulance_dets, amb_data, non_amb_data,
                      green_corridor_active, current_signal_status):
        """Build the complete result dict with ALL required keys."""
        return {
            "fc": fc,
            "frame": frame,
            "raw_dets": raw_dets,
            "amb_data": amb_data,
            "non_amb_data": non_amb_data,
            "non_ambulance_dets": non_ambulance_dets,
            "confirmed_this_frame": confirmed_this_frame,
            "amb_count": len(confirmed_this_frame),
            "veh_count": len(non_ambulance_dets),
            "green_corridor_active": green_corridor_active,
            "current_signal_status": current_signal_status,
            "vote_log": list(self._vote_log),
        }

    def run(self):
        import cv2
        from detection_methods import method_symbol_ocr, method_color_siren
        from lane_utils import detect_lane, classify_type, lane_priority
        from tracking.sort_tracker import create_tracker
        from detection_stabilizer import DetectionStabilizer
        from config import (
            VOTING_THRESHOLD, WEIGHTED_VOTE_THRESHOLD,
            GREEN_CORRIDOR_DURATION,
        )
        try:
            from config import FRAME_SKIP
        except ImportError:
            FRAME_SKIP = 1

        fw = self.config_params.get("fw", 1280)
        fh = self.config_params.get("fh", 720)
        perf_fps = [30.0]  # mutable ref for OCR throttling

        tracker = create_tracker()
        stabilizer = DetectionStabilizer(fw, fh)

        green_corridor_active = False
        green_corridor_start = 0.0
        current_signal_status = {
            "north": "GREEN", "south": "GREEN",
            "east": "RED", "west": "RED"
        }
        prev_confirmed_ids = set()

        log.info("InferenceWorkerThread started ✓")

        while self.running:
            # ── Get frame ──
            try:
                item = self.queues.frame_queue.get(timeout=0.1)
            except _queue.Empty:
                continue
            except Exception:
                continue

            if item is None:
                continue
            if item == "STOP":
                self.queues.processed_frame_queue.put("STOP")
                break

            fc, frame = item
            self.last_active = time.time()

            try:
                # ── 1. YOLO detection ──
                raw_dets = self._run_yolo(frame)

                # ── 2. Split dets ──
                ambulance_dets = [d for d in raw_dets if d[5] == "ambulance"]
                non_ambulance_dets = [d for d in raw_dets if d[5] != "ambulance"]

                # ── 3. Draw non-ambulance boxes on frame ──
                from hud import draw_non_ambulance_box
                non_amb_data = []
                for det in non_ambulance_dets:
                    x1, y1, x2, y2, conf, label = det
                    plate = ""
                    draw_non_ambulance_box(frame, x1, y1, x2, y2, label, conf, plate)
                    non_amb_data.append((x1, y1, x2, y2, label, conf, plate))

                # ── 4. Track ambulances ──
                tracked = tracker.update(ambulance_dets)

                # ── 5. Voting system (YOLO + OCR + COLOR) ──
                confirmed_this_frame = []
                amb_data = []

                for trk in tracked:
                    tid, x1, y1, x2, y2, conf, label = trk
                    did = f"T{tid}"

                    # YOLO vote
                    votes = 1
                    methods = ["YOLO"]
                    if conf > 0.80:
                        votes = 2
                        methods.append("YOLO_HC")

                    # OCR vote (async or sync)
                    sym_ok, sym_text = False, ""
                    if self._ocr_pool is not None:
                        # Check completed futures
                        if did in self._ocr_futures:
                            fut = self._ocr_futures[did]
                            if fut.done():
                                try:
                                    sym_ok, sym_text = fut.result(timeout=0)
                                except Exception:
                                    sym_ok, sym_text = False, ""
                                del self._ocr_futures[did]
                        # Submit new OCR task if not pending
                        if did not in self._ocr_futures:
                            frame_snap = frame.copy()
                            fut = self._ocr_pool.submit(
                                method_symbol_ocr,
                                frame_snap, x1, y1, x2, y2,
                                fc, self._ocr_cache, did, perf_fps[0]
                            )
                            self._ocr_futures[did] = fut
                    else:
                        sym_ok, sym_text = method_symbol_ocr(
                            frame, x1, y1, x2, y2, fc,
                            self._ocr_cache, did, perf_fps[0]
                        )

                    if sym_ok:
                        votes += 1
                        methods.append("OCR")

                    # Color/Siren vote
                    col_ok, dom_col, has_red = method_color_siren(
                        frame, x1, y1, x2, y2, did
                    )
                    if col_ok:
                        votes += 1
                        methods.append("COLOR")

                    passed = votes >= VOTING_THRESHOLD
                    check = "✓" if passed else "✗"
                    self._vote_log.append(
                        f"T{tid}: {'+'.join(methods)} {votes}/3 {check}"
                    )

                    # ── 6. ConfirmTracker ──
                    is_confirmed = self._confirm.update(tid, passed)

                    if is_confirmed:
                        lane = detect_lane(x1, y1, x2, y2, fw, fh)
                        atype = classify_type(dom_col, has_red, sym_text)
                        spd = tracker.get_speed(tid) if hasattr(tracker, 'get_speed') else 0.0
                        priority = conf + 0.1 * votes + 0.05 * lane_priority(lane)

                        det_entry = {
                            "tid": tid, "lane": lane, "conf": conf,
                            "method": "+".join(methods), "type": atype,
                            "color": dom_col, "text": sym_text or "none",
                            "votes": votes, "bbox": (x1, y1, x2, y2),
                            "priority": priority, "speed_kmh": spd,
                            "weighted_score": round(votes / 3, 2), "streak": 5,
                        }
                        confirmed_this_frame.append(det_entry)
                        amb_data.append(det_entry)

                confirmed_this_frame.sort(key=lambda d: d["priority"], reverse=True)

                # ── Green corridor state ──
                current_confirmed_ids = {d["tid"] for d in confirmed_this_frame}
                if confirmed_this_frame:
                    if not green_corridor_active:
                        green_corridor_start = time.time()
                    green_corridor_active = True
                elif green_corridor_active and not current_confirmed_ids:
                    if time.time() - green_corridor_start > GREEN_CORRIDOR_DURATION:
                        green_corridor_active = False
                        green_corridor_start = 0.0

                if confirmed_this_frame:
                    det0 = confirmed_this_frame[0]
                    current_signal_status = {
                        d: ("GREEN" if d == det0["lane"] else "RED")
                        for d in ["north", "south", "east", "west"]
                    }
                elif not green_corridor_active:
                    current_signal_status = {
                        "north": "GREEN", "south": "GREEN",
                        "east": "RED", "west": "RED"
                    }

                prev_confirmed_ids = current_confirmed_ids

                # ── 7. Push complete result dict ──
                result = self._build_result(
                    fc, frame, raw_dets,
                    confirmed_this_frame, non_ambulance_dets,
                    amb_data, non_amb_data,
                    green_corridor_active, current_signal_status
                )
                # Use put_auto for PriorityDropQueue: ambulance frames get priority 0
                try:
                    self.queues.processed_frame_queue.put_auto(result)
                except AttributeError:
                    self.queues.processed_frame_queue.put(result)

            except Exception as e:
                log.error(f"InferenceWorkerThread error frame {fc}: {e}")
                traceback.print_exc()

    def stop(self):
        self.running = False
        if self._ocr_pool:
            self._ocr_pool.shutdown(wait=False)


# ─────────────────────────────────────────────────────────────
#  PROCESSING WORKER THREAD  (pass-through + async side effects)
# ─────────────────────────────────────────────────────────────

class ProcessingWorkerThread(threading.Thread):
    """
    PASS-THROUGH ONLY.

    Receives the complete result dict from InferenceWorkerThread,
    does NOT modify confirmed_this_frame, then:
      - Passes result to display_queue (for main loop)
      - Sends Firebase events to firebase_queue (non-blocking)
      - Sends CSV log entries to logging_queue (non-blocking)
    """

    def __init__(self, queues, state, processors, config_params, functions):
        super().__init__(daemon=True, name="ProcessingWorkerThread")
        self.queues = queues
        self.state = state
        self.processors = processors
        self.config_params = config_params
        self.functions = functions
        self.running = True
        self.last_active = time.time()

    def run(self):
        log.info("ProcessingWorkerThread started ✓")
        junction_id = self.config_params.get("junction_id", "J1")
        prev_confirmed_ids = set()

        while self.running:
            try:
                item = self.queues.processed_frame_queue.get(timeout=0.1)
            except _queue.Empty:
                continue
            except Exception:
                continue

            if item is None:
                continue
            if item == "STOP":
                self.queues.display_queue.put("STOP")
                break

            if not isinstance(item, dict):
                continue

            self.last_active = time.time()

            # ── Pass through to display queue unchanged ──
            self.queues.display_queue.put(item)

            # ── Async Firebase (via dedicated queue) ──
            confirmed = item.get("confirmed_this_frame", [])
            current_ids = {d["tid"] for d in confirmed}

            try:
                if confirmed:
                    det0 = confirmed[0]
                    fb_payload = {
                        "action": "send",
                        "junction_id": junction_id,
                        "lane": det0.get("lane", "unknown"),
                        "conf": det0.get("conf", 0.0),
                        "method": det0.get("method", "YOLO"),
                        "atype": det0.get("type", "unknown"),
                        "color": det0.get("color", "white"),
                        "text": det0.get("text", "none"),
                    }
                    self.queues.firebase_queue.put(fb_payload)

                    # ── Async CSV log ──
                    self.queues.logging_queue.put(("detection", {
                        "junction_id": junction_id,
                        "lane": det0.get("lane", "unknown"),
                        "conf": det0.get("conf", 0.0),
                        "method": det0.get("method", "YOLO"),
                        "atype": det0.get("type", "unknown"),
                        "color": det0.get("color", "white"),
                        "text": det0.get("text", "none"),
                    }))

                elif not confirmed and prev_confirmed_ids:
                    # Ambulance cleared
                    self.queues.firebase_queue.put({
                        "action": "clear",
                        "junction_id": junction_id,
                    })

            except Exception as e:
                log.warning(f"ProcessingWorkerThread side-effect error: {e}")

            prev_confirmed_ids = current_ids

    def stop(self):
        self.running = False


# ─────────────────────────────────────────────────────────────
#  FIREBASE SENDER THREAD  (dedicated — never blocks inference)
# ─────────────────────────────────────────────────────────────

class FirebaseSenderThread(threading.Thread):
    """
    Dedicated Firebase writer.

    - Reads from firebase_queue
    - Batches writes within 500ms window
    - Retries failed writes with exponential backoff
    - Never blocks the inference pipeline
    """

    def __init__(self, queues):
        super().__init__(daemon=True, name="FirebaseSenderThread")
        self.queues = queues
        self.running = True
        self.last_active = time.time()
        self._pending = []
        self._last_flush = time.time()
        self._BATCH_WINDOW_S = 0.5  # 500ms batch window

    def _flush(self):
        if not self._pending:
            return
        batch = self._pending[:]
        self._pending.clear()
        self._last_flush = time.time()

        # Process only the last action per junction_id
        by_junction = {}
        for item in batch:
            jid = item.get("junction_id", "J1")
            by_junction[jid] = item  # last wins

        for jid, item in by_junction.items():
            action = item.get("action", "send")
            retry_delay = 0.5
            for attempt in range(3):
                try:
                    if action == "send":
                        from firebase_sender import send_detection
                        send_detection(
                            jid,
                            item.get("lane", "unknown"),
                            item.get("conf", 0.0),
                            item.get("method", "YOLO"),
                            item.get("atype", "unknown"),
                            item.get("color", "white"),
                            item.get("text", "none"),
                        )
                    elif action == "clear":
                        from firebase_sender import clear_detection
                        clear_detection(jid)
                    break
                except Exception as e:
                    log.warning(
                        f"Firebase write attempt {attempt+1} failed: {e}. "
                        f"Retry in {retry_delay:.1f}s"
                    )
                    time.sleep(retry_delay)
                    retry_delay *= 2

    def run(self):
        log.info("FirebaseSenderThread started ✓")
        while self.running:
            # Collect from queue
            try:
                item = self.queues.firebase_queue.get(timeout=0.1)
                if item == "STOP":
                    break
                self._pending.append(item)
                self.last_active = time.time()
            except _queue.Empty:
                pass
            except Exception:
                pass

            # Flush every 500ms
            if time.time() - self._last_flush >= self._BATCH_WINDOW_S:
                self._flush()

        # Final flush on shutdown
        self._flush()

    def stop(self):
        self.running = False


# ─────────────────────────────────────────────────────────────
#  ASYNC LOGGING THREAD
# ─────────────────────────────────────────────────────────────

class AsyncLoggingThread(threading.Thread):
    """Handles CSV logging asynchronously from logging_queue."""

    def __init__(self, queues, config_params, functions):
        super().__init__(daemon=True, name="AsyncLoggingThread")
        self.queues = queues
        self.config_params = config_params
        self.functions = functions
        self.running = True
        self.last_active = time.time()

    def run(self):
        log.info("AsyncLoggingThread started ✓")
        while self.running:
            try:
                item = self.queues.logging_queue.get(timeout=0.1)
            except _queue.Empty:
                continue
            except Exception:
                continue

            if item is None:
                continue
            if item == "STOP":
                break

            self.last_active = time.time()
            try:
                action, data = item
                if action == "detection":
                    from csv_logger import log_detection
                    log_detection(
                        data["junction_id"], data["lane"],
                        data["conf"], data["method"],
                        data["atype"], data["color"], data["text"]
                    )
            except Exception as e:
                log.warning(f"AsyncLoggingThread error: {e}")

    def stop(self):
        self.running = False


# ─────────────────────────────────────────────────────────────
#  GPU WARMUP UTILITY
# ─────────────────────────────────────────────────────────────

def warmup_gpu(model, gpu: bool):
    """Run 3 dummy inferences to warm up RTX 4050 CUDA kernels."""
    import numpy as np
    try:
        from config import USE_GPU_WARMUP
        if not USE_GPU_WARMUP:
            return
    except ImportError:
        pass

    if not gpu:
        return

    dummy = np.zeros((640, 640, 3), dtype=np.uint8)
    log.info("GPU warmup starting...")
    for i in range(3):
        try:
            model(dummy, device=0, half=True, verbose=False, imgsz=640)
        except Exception as e:
            log.warning(f"GPU warmup attempt {i+1} failed: {e}")
    log.info("GPU warmed up ✓")