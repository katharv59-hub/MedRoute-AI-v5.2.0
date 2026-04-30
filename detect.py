"""
MedRoute AI — Detection Engine v5.1 (Production)
===================================================
Orchestrator integrating all v5.1 modules:
  - Detection stabilization (temporal smoothing, confidence decay)
  - Weighted voting system
  - Enhanced SORT tracking with trajectory history
  - False positive logging
  - System watchdog with CPU/FPS monitoring
  - Model management with auto-discovery and fallback
  - Enhanced HUD with model version, GPU/CPU mode
  - Error safety layer on all runtime functions
  - Performance safety limits
  - Config validation at startup
"""

import cv2
import os
import sys
import time
import glob
import gc
import queue
import threading
import http.server
import socketserver
import signal as sig_module
from collections import deque, defaultdict

from logger import get_logger, log_detection_event
from config import (
    CONFIDENCE_THRESHOLD, MODEL_PATH, VIDEO_SOURCE,
    VOTING_THRESHOLD, USE_GPU, DISPLAY_WINDOW, FRAME_RESIZE,
    JUNCTIONS, FRAME_SKIP, INFERENCE_RESOLUTION,
    FPS_LOG_INTERVAL, PERFORMANCE_MODE,
    CAMERA_FAIL_THRESHOLD, METRICS_SAVE_INTERVAL,
    USE_VIOLATION_DETECTION, USE_VEHICLE_DATABASE, USE_AMBULANCE_HISTORY,
    USE_TRAFFIC_ANALYTICS, USE_WATCHLIST, USE_SMART_CONGESTION,
    USE_DAILY_REPORTS, GREEN_CORRIDOR_DURATION,
    PIXELS_PER_METER, CONGESTION_LOW, CONGESTION_HIGH,
    SPEED_SMOOTHING_FRAMES, SPEED_MIN_DISPLAY_KMH,
    CONFIRM_FRAMES, DEBUG_MODE, SAVE_FALSE_POSITIVES,
    WEIGHTED_VOTE_THRESHOLD, VERSION, MAX_FRAME_DROP_RATE,
    MEMORY_CRITICAL_MB, validate_config,
)

# ── TEST MODE flags ──
try:
    from config import TEST_MODE, TEST_SIMULATE_AMBULANCE, TEST_INJECT_EVERY_N_FRAMES
except ImportError:
    TEST_MODE = False
    TEST_SIMULATE_AMBULANCE = False
    TEST_INJECT_EVERY_N_FRAMES = 150

# ── VIDEO PLAYBACK SPEED flags ──
try:
    from config import VIDEO_PLAYBACK_SPEED, VIDEO_FRAME_DELAY_MS
except ImportError:
    VIDEO_PLAYBACK_SPEED = 0.3
    VIDEO_FRAME_DELAY_MS = 30

# ── SIMPLE MODE flag ──
try:
    from config import SIMPLE_MODE
except ImportError:
    SIMPLE_MODE = False

# ── v5.1 Modules ──
from gpu_utils import validate_gpu, print_device_summary, should_use_fp16, get_device_mode
from model_manager import (
    find_best_model, load_model, print_model_summary, get_active_model_version,
)
from detection_stabilizer import (
    DetectionStabilizer, weighted_vote,
)
from tracking.sort_tracker import create_tracker
from trackers import PerfMonitor, StatsTracker, ConfirmTracker
from detection_methods import method_yolo, method_symbol_ocr, method_color_siren
from lane_utils import detect_lane, classify_type, lane_priority
from camera_utils import open_camera, reconnect_camera
from hud import (
    draw_non_ambulance_box, draw_ambulance_box, draw_hud,
    draw_congestion, draw_corridor_timer, draw_voting_log,
    draw_watchlist_alert, draw_violation_alert, draw_lane_status,
)

log = get_logger("detect")


# ── Safe no-op for disabled features ──
def _noop(*a, **kw): return None, 0.0
def _noop_none(*a, **kw): return None


# ── Dashboard HTTP server ──
def start_dashboard_server(dashboard_dir, port=8080):
    class DashboardHandler(http.server.SimpleHTTPRequestHandler):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, directory=dashboard_dir, **kwargs)
        def log_message(self, fmt, *args): pass

    try:
        httpd = socketserver.TCPServer(("", port), DashboardHandler)
        thread = threading.Thread(target=httpd.serve_forever)
        thread.daemon = True
        thread.start()
        log.info(f"Dashboard server started at http://localhost:{port}")
        return True
    except OSError:
        log.info("Dashboard server already running on port 8080")
        return False


# ── MAIN DETECTION LOOP ──
def run_detection(junction_id, video_source):
    from firebase_sender import send_detection, clear_detection, get_db_ref
    from csv_logger import log_detection

    fb_db = get_db_ref()

    # ── Conditional module loading ──
    _analytics = None
    _congestion = None
    _watchlist_loaded = False

    if USE_TRAFFIC_ANALYTICS:
        from traffic_analytics import get_analytics
        _analytics = get_analytics(junction_id)
    if USE_SMART_CONGESTION:
        from congestion_manager import get_congestion_manager, count_vehicles_per_lane
        _congestion = get_congestion_manager(junction_id)

    if USE_VIOLATION_DETECTION:
        from violation_detector import check_violation as _check_viol_fn
        from violation_detector import read_plate_from_crop as _read_plate_fn
    else:
        _check_viol_fn = _noop_none
        _read_plate_fn = _noop

    if USE_VEHICLE_DATABASE:
        from vehicle_tracker import update_vehicle as _update_veh_fn
        from vehicle_tracker import record_violation as _record_viol_fn
        from vehicle_tracker import classify_vehicle_type as _classify_fn
    else:
        _update_veh_fn = _noop_none
        _record_viol_fn = _noop_none
        _classify_fn = lambda l: "unknown"

    if USE_WATCHLIST and fb_db:
        from watchlist_manager import load_watchlist, check_and_alert as _watchlist_chk_fn
        load_watchlist(fb_db)
        _watchlist_loaded = True
    else:
        _watchlist_chk_fn = _noop_none

    if USE_AMBULANCE_HISTORY:
        from ambulance_logger import log_ambulance_detection as _log_amb_fn
    else:
        _log_amb_fn = _noop_none

    # v5.0: FP logger
    if SAVE_FALSE_POSITIVES:
        from fp_logger import log_false_positive as _log_fp_fn
    else:
        _log_fp_fn = _noop_none

    # ── Load model with fallback ──
    model_path = find_best_model()
    if not model_path:
        log.error("No valid model found!")
        return

    model = load_model(model_path)
    if not model:
        log.error("Model loading failed!")
        return

    log.info(f"Model path: {model_path}")

    gpu = validate_gpu() and USE_GPU
    use_fp16 = should_use_fp16() and gpu
    device_mode = get_device_mode()
    model_ver = get_active_model_version()
    log.info(f"Model loaded ✓ — {os.path.basename(model_path)}")
    log.info(f"[{junction_id}] Model: {os.path.basename(model_path)} | "
             f"Mode: {PERFORMANCE_MODE} | {device_mode} | FP16: {use_fp16}")

    try:
        from config import DEBUG_PERFORMANCE
    except ImportError:
        DEBUG_PERFORMANCE = False
        
    cap = open_camera(video_source)
    if not cap:
        log.error("Camera connection failed!")
        return
    log.info("Camera connected ✓")

    fw = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    fh = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    src_fps = cap.get(cv2.CAP_PROP_FPS) or 30
    log.info(f"[{junction_id}] {fw}x{fh} @ {src_fps:.0f}fps | "
             f"Skip: 1/{FRAME_SKIP} | Res: {INFERENCE_RESOLUTION}")
    log.info("Pipeline running ✓")

    # ── State initialization ──
    ocr_cache = {}
    tracker = create_tracker()
    stabilizer = DetectionStabilizer(fw, fh)
    perf = PerfMonitor()
    stats = StatsTracker()
    
    _shutdown = [False]

    def _sighandler(s, f):
        _shutdown[0] = True
        log.info("Shutdown signal received.")
    sig_module.signal(sig_module.SIGINT, _sighandler)

    # ══════════════════════════════════════════════════════════
    #  SIMPLE MODE — Direct main-loop detection (no threads)
    # ══════════════════════════════════════════════════════════
    if SIMPLE_MODE:
        log.info("SIMPLE_MODE enabled — running direct detection loop (no threads)")

        confirm = ConfirmTracker()
        green_corridor_active = False
        green_corridor_start = 0
        current_signal_status = {
            "north": "GREEN", "south": "GREEN",
            "east": "RED", "west": "RED"
        }
        vote_log = deque(maxlen=3)
        prev_confirmed_ids = set()
        _playback_speed = VIDEO_PLAYBACK_SPEED
        _paused = False
        fc = 0
        fail_count = 0

        if DISPLAY_WINDOW:
            cv2.namedWindow(f"ASEP - {junction_id}", cv2.WINDOW_NORMAL)
            cv2.resizeWindow(f"ASEP - {junction_id}", 960, 540)
            cv2.moveWindow(f"ASEP - {junction_id}", 100, 100)

        while not _shutdown[0]:
            perf.tick_start()
            ret, frame = cap.read()

            if not ret:
                fail_count += 1
                if fail_count >= CAMERA_FAIL_THRESHOLD:
                    if isinstance(video_source, str) and os.path.isfile(video_source):
                        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                        fail_count = 0
                        continue
                    break
                continue

            fail_count = 0
            fc += 1
            stats.total_frames = fc

            if FRAME_SKIP > 1 and fc % FRAME_SKIP != 0:
                if DISPLAY_WINDOW:
                    cv2.imshow(f"ASEP - {junction_id}", frame)
                    if cv2.waitKey(1) & 0xFF == ord('q'):
                        break
                perf.tick_end()
                continue

            # ── DIRECT YOLO DETECTION ──
            raw_dets = method_yolo(model, frame, gpu)
            ambulance_dets = [d for d in raw_dets if d[5] == "ambulance"]
            non_ambulance_dets = [d for d in raw_dets if d[5] != "ambulance"]

            # ── TEST MODE injection ──
            if TEST_MODE and TEST_SIMULATE_AMBULANCE:
                if fc % TEST_INJECT_EVERY_N_FRAMES == 0 and fc > 0:
                    ambulance_dets.append(
                        (fw // 4, fh // 2, fw // 2, fh * 3 // 4, 0.92, "ambulance")
                    )
                    log.info(f"[TEST] Injected fake ambulance at frame {fc}")

            # ── Draw non-ambulance vehicles ──
            for det in non_ambulance_dets:
                x1, y1, x2, y2, conf, label = det
                draw_non_ambulance_box(frame, x1, y1, x2, y2, label, conf)

            # ── Track ambulances ──
            tracked = tracker.update(ambulance_dets)

            # ── Voting system ──
            confirmed_this_frame = []
            for trk in tracked:
                tid, x1, y1, x2, y2, conf, label = trk
                did = f"T{tid}"
                votes = 1
                methods = ["YOLO"]

                if conf > 0.80:
                    votes = 2
                    methods.append("YOLO_HC")

                sym_ok, sym_text = method_symbol_ocr(
                    frame, x1, y1, x2, y2, fc, ocr_cache, did, perf.current_fps)
                if sym_ok:
                    votes += 1
                    methods.append("OCR")

                col_ok, dom_col, has_red = method_color_siren(
                    frame, x1, y1, x2, y2, did)
                if col_ok:
                    votes += 1
                    methods.append("COLOR")

                passed = votes >= VOTING_THRESHOLD
                check = "\u2713" if passed else "\u2717"
                vote_log.append(f"T{tid}: {'+'.join(methods)} {votes}/3 {check}")

                is_confirmed = confirm.update(tid, passed)

                if is_confirmed:
                    lane = detect_lane(x1, y1, x2, y2, fw, fh)
                    atype = classify_type(dom_col, has_red, sym_text)
                    spd = tracker.get_speed(tid) if hasattr(tracker, 'get_speed') else 0.0
                    priority = conf + 0.1 * votes + 0.05 * lane_priority(lane)
                    confirmed_this_frame.append({
                        "tid": tid, "lane": lane, "conf": conf,
                        "method": "+".join(methods), "type": atype,
                        "color": dom_col, "text": sym_text or "none",
                        "votes": votes, "bbox": (x1, y1, x2, y2),
                        "priority": priority, "speed_kmh": spd,
                        "weighted_score": round(votes / 3, 2), "streak": 5,
                    })

            confirmed_this_frame.sort(key=lambda d: d["priority"], reverse=True)
            current_confirmed_ids = {d["tid"] for d in confirmed_this_frame}

            # ── Green corridor state ──
            if confirmed_this_frame:
                if not green_corridor_active:
                    green_corridor_start = time.time()
                green_corridor_active = True
            elif green_corridor_active and not current_confirmed_ids:
                green_corridor_active = False
                green_corridor_start = 0

            # ── Draw ambulances and send to Firebase ──
            for i, det in enumerate(confirmed_this_frame):
                x1, y1, x2, y2 = det["bbox"]
                stats.record_detection(det["conf"])
                draw_ambulance_box(
                    frame, x1, y1, x2, y2, det["tid"], det["conf"],
                    det["method"], det["lane"], det["type"], i,
                    speed_kmh=det["speed_kmh"],
                    weighted_score=det["weighted_score"],
                    streak=det["streak"],
                )
                if i == 0:
                    try:
                        send_detection(
                            junction_id, det["lane"], det["conf"],
                            det["method"], det["type"],
                            det.get("color", "unknown"),
                            det.get("text", "none")
                        )
                        current_signal_status = {
                            d: ("GREEN" if d == det["lane"] else "RED")
                            for d in ["north", "south", "east", "west"]
                        }
                    except Exception as e:
                        log.warning(f"Firebase send failed: {e}")
                    log_detection(
                        junction_id, det["lane"], det["conf"],
                        det["method"], det["type"],
                        det.get("color", "unknown"),
                        det.get("text", "none")
                    )

            # ── Clear lost detections ──
            lost_ids = prev_confirmed_ids - current_confirmed_ids
            if lost_ids and not current_confirmed_ids:
                try:
                    clear_detection(junction_id)
                except Exception:
                    pass
            prev_confirmed_ids = current_confirmed_ids

            # ── HUD ──
            n_amb = len(confirmed_this_frame)
            n_veh = len(non_ambulance_dets)
            draw_hud(frame, n_amb, n_veh, junction_id, PERFORMANCE_MODE,
                     fh, fw, system_state="RUNNING",
                     green_corridor=green_corridor_active,
                     model_version=model_ver, device_mode=device_mode)
            draw_congestion(frame, n_veh + n_amb, fh)
            draw_lane_status(frame, current_signal_status, fh, fw)

            if green_corridor_active and green_corridor_start > 0:
                frame, expired = draw_corridor_timer(
                    frame, green_corridor_start, GREEN_CORRIDOR_DURATION, fh)
                if expired:
                    green_corridor_active = False
                    green_corridor_start = 0

            perf.tick_end()
            perf.overlay(frame)
            draw_voting_log(frame, vote_log, fw)

            # Speed HUD
            speed_color = (0, 255, 255) if _playback_speed >= 0.5 else (0, 200, 255)
            cv2.putText(frame, f"Speed: {_playback_speed:.2f}x",
                (10, 55), cv2.FONT_HERSHEY_SIMPLEX, 0.5, speed_color, 1)
            cv2.putText(frame,
                "[SPACE] Pause  [+/-] Speed  [T] Test  [Q] Quit",
                (10, fh - 15), cv2.FONT_HERSHEY_SIMPLEX,
                0.4, (180, 180, 180), 1)

            if fc % FPS_LOG_INTERVAL == 0:
                log.info(f"[{junction_id}] Frame {fc} | "
                         f"FPS: {perf.current_fps:.1f} | "
                         f"raw: {len(raw_dets)} | "
                         f"amb: {len(ambulance_dets)} | "
                         f"confirmed: {n_amb}")
            if fc % METRICS_SAVE_INTERVAL == 0:
                stats.save()

            if DISPLAY_WINDOW and frame is not None:
                cv2.imshow(f"ASEP - {junction_id}", frame)
                frame_delay = max(
                    VIDEO_FRAME_DELAY_MS,
                    int((1000 / src_fps) / _playback_speed)
                )
                key = cv2.waitKey(frame_delay) & 0xFF
                if key == ord('q'):
                    break
                elif key == ord(' '):
                    _paused = not _paused
                    log.info("Playback PAUSED" if _paused else "Playback RESUMED")
                    while _paused and not _shutdown[0]:
                        cv2.putText(frame, "PAUSED",
                            (fw // 2 - 60, fh // 2),
                            cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 255), 3)
                        cv2.imshow(f"ASEP - {junction_id}", frame)
                        key2 = cv2.waitKey(100) & 0xFF
                        if key2 == ord(' '):
                            _paused = False
                            log.info("Playback RESUMED")
                        elif key2 == ord('q'):
                            _shutdown[0] = True
                            _paused = False
                elif key == ord('+') or key == ord('='):
                    _playback_speed = min(2.0, round(_playback_speed + 0.1, 2))
                    log.info(f"Speed: {_playback_speed}x")
                elif key == ord('-') or key == ord('_'):
                    _playback_speed = max(0.1, round(_playback_speed - 0.1, 2))
                    log.info(f"Speed: {_playback_speed}x")
                elif key == ord('t'):
                    ambulance_dets.append(
                        (fw // 4, fh // 2, fw // 2, fh * 3 // 4, 0.92, "ambulance"))
                    log.info("[TEST] Manual ambulance injection")

        # ── Simple mode cleanup ──
        stats.save()
        cap.release()
        cv2.destroyAllWindows()
        log.info(f"[{junction_id}] Session complete | "
                 f"Detections: {stats.total_detections}")
        return  # ← exit here, never enter threaded pipeline

    # ══════════════════════════════════════════════════════════
    #  THREADED PIPELINE MODE (SIMPLE_MODE = False)
    # ══════════════════════════════════════════════════════════
    from queue_manager import PipelineQueues
    from pipeline_threads import (
        VideoCaptureThread, InferenceWorkerThread,
        ProcessingWorkerThread, AsyncLoggingThread,
        FirebaseSenderThread, warmup_gpu
    )

    # Setup queues
    queues = PipelineQueues(maxsize=5)

    # v5.0: Watchdog (optional)
    watchdog = None
    system_state = "RUNNING"
    try:
        from watchdog import SystemWatchdog
        watchdog = SystemWatchdog()
        watchdog.start()
        system_state = watchdog.system_state
    except Exception:
        pass

    # v5.0: Debug heatmap
    heatmap = None
    if DEBUG_MODE:
        try:
            from tools.debug_tools import DetectionHeatmap, draw_trajectories
            heatmap = DetectionHeatmap(fw, fh)
        except ImportError:
            pass

    if DISPLAY_WINDOW:
        cv2.namedWindow(f"ASEP - {junction_id}", cv2.WINDOW_NORMAL)
        cv2.resizeWindow(f"ASEP - {junction_id}", 960, 540)
        cv2.moveWindow(f"ASEP - {junction_id}", 100, 100)

    # Thread Setup
    source_is_file = isinstance(video_source, str) and os.path.isfile(video_source)
    video_thread = VideoCaptureThread(cap, queues, FRAME_SKIP, source_is_file)
    inference_thread = InferenceWorkerThread(
        model, gpu, queues, {"fw": fw, "fh": fh}, use_fp16
    )

    state_dict = {
        "green_corridor_active": False,
        "green_corridor_start": 0,
        "current_signal_status": {"north":"GREEN","south":"GREEN","east":"RED","west":"RED"},
        "plate_cache": {},
        "ocr_cache": ocr_cache,
        "vote_log": deque(maxlen=3),
        "prev_confirmed_ids": set(),
        "violation_alerts": [],
        "watchlist_alerts": [],
        "current_fps": 0.0
    }

    processors = {
        "tracker": tracker,
        "stabilizer": stabilizer,
        "analytics": _analytics,
        "congestion": _congestion,
        "heatmap": heatmap
    }

    config_params = {
        "fw": fw, "fh": fh, "junction_id": junction_id,
        "fb_db": fb_db, "save_fps": SAVE_FALSE_POSITIVES,
        "watchlist_loaded": _watchlist_loaded,
        "analytics": _analytics, "congestion": _congestion
    }

    functions = {
        "check_viol_fn": _check_viol_fn,
        "read_plate_fn": _read_plate_fn,
        "classify_fn": _classify_fn,
        "update_veh_fn": _update_veh_fn,
        "watchlist_chk_fn": _watchlist_chk_fn,
        "record_viol_fn": _record_viol_fn,
        "log_fp_fn": _log_fp_fn,
        "send_detection": send_detection,
        "clear_detection": clear_detection,
        "log_detection_event": log_detection_event,
        "log_ambulance_detection": _log_amb_fn
    }

    processing_thread = ProcessingWorkerThread(queues, state_dict, processors, config_params, functions)
    logging_thread = AsyncLoggingThread(queues, config_params, functions)
    firebase_thread = FirebaseSenderThread(queues)

    # ── GPU warmup (RTX 4050 CUDA kernel init) ──
    warmup_gpu(model, gpu)

    video_thread.start()
    inference_thread.start()
    processing_thread.start()
    firebase_thread.start()
    logging_thread.start()

    # ── Validate thread startup ──
    time.sleep(0.3)
    for tname, tobj in [("video", video_thread), ("inference", inference_thread),
                         ("processing", processing_thread), ("firebase", firebase_thread),
                         ("logging", logging_thread)]:
        if not tobj.is_alive():
            log.error(f"Thread '{tname}' failed to start!")
            raise RuntimeError(f"Thread '{tname}' failed to start")

    log.info("All 5 threads started successfully ✓")

    # ── FPS protection state ──
    _dynamic_frame_skip = FRAME_SKIP
    _last_queue_item_time = time.time()
    _processing_restart_count = 0

    # ── Playback speed state ──
    _playback_speed = VIDEO_PLAYBACK_SPEED
    _paused = False

    # ══════════════════════════════════════════════════════════
    #  MAIN LOOP
    # ══════════════════════════════════════════════════════════
    while not _shutdown[0]:
        perf.tick_start()

        # Minimal keep-alive for window responsiveness during queue waits
        if DISPLAY_WINDOW:
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

        # ── Safe queue get with queue.Empty handling ──
        try:
            item = queues.display_queue.get(timeout=0.05)
        except queue.Empty:
            # Check for end-of-stream
            if not video_thread.is_alive() and queues.frame_queue.empty() \
                    and queues.display_queue.empty():
                log.info("Video stream ended.")
                break

            # ── Thread health monitoring + auto-restart ──
            if time.time() - _last_queue_item_time > 5.0:
                if not inference_thread.is_alive() and _processing_restart_count < 3:
                    log.warning("Inference thread stalled — restarting...")
                    inference_thread = InferenceWorkerThread(
                        model, gpu, queues, {"fw": fw, "fh": fh}, use_fp16
                    )
                    inference_thread.start()
                    _processing_restart_count += 1
                    _last_queue_item_time = time.time()
                elif not processing_thread.is_alive() and _processing_restart_count < 3:
                    log.warning("Processing thread stalled — restarting...")
                    processing_thread = ProcessingWorkerThread(
                        queues, state_dict, processors, config_params, functions
                    )
                    processing_thread.start()
                    _processing_restart_count += 1
                    _last_queue_item_time = time.time()
            continue
        except Exception:
            continue

        if item is None:
            continue

        if item == "STOP":
            break

        _last_queue_item_time = time.time()

        # ── Validate result dict ──
        if not isinstance(item, dict):
            continue

        # Safe .get() for all keys — never KeyError
        fc = item.get("fc", 0)
        frame = item.get("frame", None)
        raw_dets = item.get("raw_dets", [])
        amb_data = item.get("amb_data", [])
        non_amb_data = item.get("non_amb_data", [])
        confirmed_this_frame = item.get("confirmed_this_frame", [])
        non_ambulance_dets = item.get("non_ambulance_dets", [])

        # ── Frame safety check ──
        if frame is None:
            continue

        # ── TEST MODE: inject fake ambulance every N frames ──
        if TEST_MODE and TEST_SIMULATE_AMBULANCE:
            if fc % TEST_INJECT_EVERY_N_FRAMES == 0 and fc > 0:
                fake_x1 = fw // 4
                fake_y1 = fh // 2
                fake_x2 = fw // 2
                fake_y2 = fh * 3 // 4

                fake_det = {
                    "bbox": (fake_x1, fake_y1, fake_x2, fake_y2),
                    "conf": 0.92,
                    "tid": 999,
                    "method": "TEST_INJECT",
                    "lane": "west",
                    "type": "government",
                    "speed_kmh": 45.0,
                    "weighted_score": 0.92,
                    "streak": 5,
                }
                confirmed_this_frame.append(fake_det)
                log.info(f"[TEST] Injected fake ambulance at frame {fc}")

                # Activate green corridor
                state_dict["green_corridor_active"] = True
                state_dict["green_corridor_start"] = time.time()

                # Update signal status for west lane
                state_dict["current_signal_status"] = {
                    "north": "RED", "south": "RED",
                    "east": "RED", "west": "GREEN"
                }

                # Send to Firebase
                try:
                    functions["send_detection"](
                        junction_id, "west", 0.92,
                        "TEST_INJECT", "government", "white", "TEST_MODE"
                    )
                except Exception as e:
                    log.warning(f"[TEST] Firebase send failed: {e}")

        stats.total_frames = fc
        
        state_dict["current_fps"] = perf.current_fps

        # ── HUD & Drawings ──
        for x1, y1, x2, y2, label, conf, plate in non_amb_data:
            draw_non_ambulance_box(frame, x1, y1, x2, y2, label, conf, plate)

        for plate, t in state_dict["watchlist_alerts"][:]:
            if time.time() - t > 3: state_dict["watchlist_alerts"].remove((plate, t))
            else: draw_watchlist_alert(frame, plate, fh)
            
        for plate, t in state_dict["violation_alerts"][:]:
            if time.time() - t > 3: state_dict["violation_alerts"].remove((plate, t))
            else: draw_violation_alert(frame, plate)

        for i, det in enumerate(confirmed_this_frame):
            x1, y1, x2, y2 = det["bbox"]
            stats.record_detection(det["conf"])
            spd = det["speed_kmh"]

            draw_ambulance_box(
                frame, x1, y1, x2, y2, det["tid"], det["conf"],
                det["method"], det["lane"], det["type"], i,
                speed_kmh=spd if spd >= SPEED_MIN_DISPLAY_KMH else 0,
                weighted_score=det["weighted_score"],
                streak=det["streak"],
            )

        n_amb = len(confirmed_this_frame)
        n_veh = len(non_ambulance_dets)
        ws = watchdog.system_state if watchdog else system_state
        draw_hud(frame, n_amb, n_veh, junction_id, PERFORMANCE_MODE, fh, fw,
                 system_state=ws, green_corridor=state_dict["green_corridor_active"],
                 model_version=model_ver, device_mode=device_mode)
        draw_congestion(frame, n_veh + n_amb, fh)
        draw_lane_status(frame, state_dict["current_signal_status"], fh, fw)

        if watchdog:
            try: watchdog.update_fps(perf.current_fps)
            except Exception: pass

        # ── Memory safety guard ──
        if fc % 500 == 0:
            try:
                import psutil
                mem = psutil.virtual_memory()
                proc_mb = psutil.Process(os.getpid()).memory_info().rss / (1024*1024)
                free_ram_gb = mem.available / (1024**3)

                if free_ram_gb < 1.0:
                    log.warning(f"Low RAM: {free_ram_gb:.1f} GB free — reducing load")
                    if _dynamic_frame_skip < 6:
                        _dynamic_frame_skip += 1
                        video_thread.frame_skip = _dynamic_frame_skip
                    gc.collect()

                if proc_mb > MEMORY_CRITICAL_MB:
                    gc.collect()
            except ImportError:
                pass
            except Exception:
                pass

        # ── FPS protection: auto-increase frame skip if FPS < 1 ──
        if perf.current_fps > 0 and perf.current_fps < 1.0:
            if _dynamic_frame_skip < 6:
                _dynamic_frame_skip += 1
                video_thread.frame_skip = _dynamic_frame_skip
                log.warning(f"FPS too low ({perf.current_fps:.1f}) — FRAME_SKIP → {_dynamic_frame_skip}")

        if state_dict["green_corridor_active"] and state_dict["green_corridor_start"] > 0:
            frame, expired = draw_corridor_timer(
                frame, state_dict["green_corridor_start"], GREEN_CORRIDOR_DURATION, fh)
            if expired:
                state_dict["green_corridor_active"] = False
                state_dict["green_corridor_start"] = 0
                if _congestion: _congestion.resume()

        # Debug HUD
        if DEBUG_PERFORMANCE:
            try:
                stats_info = queues.get_stats()
                y_pos = 150
                cv2.putText(frame, f"FPS: {perf.current_fps:.1f}", (10, y_pos), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
                cv2.putText(frame, f"FQ: {stats_info['fq']}/5 (Dr:{stats_info['fq_drops']})", (10, y_pos+25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
                cv2.putText(frame, f"DQ: {stats_info['dq']}/5 (Dr:{stats_info['dq_drops']})", (10, y_pos+50), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
                cv2.putText(frame, f"PQ: {stats_info['pq']}/5 (Dr:{stats_info['pq_drops']})", (10, y_pos+75), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
                cv2.putText(frame, f"LQ: {stats_info['lq']}/32", (10, y_pos+100), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
            except Exception:
                pass

        perf.tick_end()
        perf.overlay(frame)
        draw_voting_log(frame, state_dict["vote_log"], fw)

        if DEBUG_MODE and heatmap:
            try:
                trajectories = tracker.get_all_trajectories()
                if trajectories: draw_trajectories(frame, trajectories)
            except Exception: pass

        if fc % FPS_LOG_INTERVAL == 0:
            log.info(f"[{junction_id}] Frame {fc} | FPS: {perf.current_fps:.1f} "
                     f"(avg {perf.avg_fps:.1f}) | {perf.frame_ms:.0f}ms | "
                     f"Detections: {stats.total_detections}")
        if fc % METRICS_SAVE_INTERVAL == 0:
            stats.save()

        # ── Speed HUD overlay ──
        speed_color = (0, 255, 255) if _playback_speed >= 0.5 else (0, 200, 255)
        cv2.putText(frame, f"Speed: {_playback_speed:.2f}x",
            (10, 55), cv2.FONT_HERSHEY_SIMPLEX, 0.5, speed_color, 1)
        if _paused:
            cv2.putText(frame, "PAUSED",
                (fw // 2 - 60, fh // 2), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 255), 3)
        cv2.putText(frame, "[SPACE] Pause  [+/-] Speed  [T] Test  [Q] Quit",
            (10, fh - 15), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (180, 180, 180), 1)

        if DISPLAY_WINDOW and frame is not None:
            cv2.imshow(f"ASEP - {junction_id}", frame)

            # ── Speed-controlled delay + keyboard controls ──
            frame_delay = max(VIDEO_FRAME_DELAY_MS, int((1000 / src_fps) / _playback_speed))
            key = cv2.waitKey(frame_delay) & 0xFF

            if key == ord('q'):
                break
            elif key == ord(' '):
                _paused = not _paused
                log.info("Playback PAUSED" if _paused else "Playback RESUMED")
                while _paused and not _shutdown[0]:
                    cv2.putText(frame, "PAUSED",
                        (fw // 2 - 60, fh // 2), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 255), 3)
                    cv2.imshow(f"ASEP - {junction_id}", frame)
                    key2 = cv2.waitKey(100) & 0xFF
                    if key2 == ord(' '):
                        _paused = False
                        log.info("Playback RESUMED")
                    elif key2 == ord('q'):
                        _shutdown[0] = True
                        _paused = False
            elif key == ord('+') or key == ord('='):
                _playback_speed = min(2.0, round(_playback_speed + 0.1, 2))
                log.info(f"Speed: {_playback_speed}x")
            elif key == ord('-') or key == ord('_'):
                _playback_speed = max(0.1, round(_playback_speed - 0.1, 2))
                log.info(f"Speed: {_playback_speed}x")
            elif key == ord('t'):
                # Manual test ambulance injection
                fake_det = {
                    "bbox": (fw // 4, fh // 2, fw // 2, fh * 3 // 4),
                    "conf": 0.92, "tid": 999,
                    "method": "MANUAL_TEST", "lane": "west",
                    "type": "government", "speed_kmh": 45.0,
                    "weighted_score": 0.92, "streak": 5,
                }
                confirmed_this_frame.append(fake_det)
                state_dict["green_corridor_active"] = True
                state_dict["green_corridor_start"] = time.time()
                state_dict["current_signal_status"] = {
                    "north": "RED", "south": "RED",
                    "east": "RED", "west": "GREEN"
                }
                try:
                    functions["send_detection"](
                        junction_id, "west", 0.92,
                        "MANUAL_TEST", "government", "white", "MANUAL"
                    )
                except Exception:
                    pass
                log.info("[TEST] Manual ambulance injection")

    # ── Cleanup all threads ──
    video_thread.stop()
    queues.frame_queue.put("STOP")
    inference_thread.stop()
    processing_thread.stop()
    firebase_thread.stop()
    logging_thread.stop()

    stats.save()
    if heatmap: heatmap.save()
    if watchdog: watchdog.stop()
    cv2.destroyAllWindows()
    log.info(f"[{junction_id}] Session complete | "
             f"Detections: {stats.total_detections}")


# ── ENTRY POINT ──
if __name__ == '__main__':
    import webbrowser
    from config import SYSTEM_NAME, BASE_DIR, SERVICE_ACCOUNT_KEY
    from csv_logger import get_csv_path

    log.info("=" * 55)
    log.info(f"  {SYSTEM_NAME} v{VERSION}")
    log.info("  System started ✓")
    log.info("=" * 55)

    # v5.1: Validate configuration at startup
    config_issues = validate_config()
    if config_issues:
        for issue in config_issues:
            log.warning(f"Config: {issue}")

    # v5.1: Print device and model summary
    print_device_summary()
    print_model_summary()

    missing = []
    if not SERVICE_ACCOUNT_KEY or not os.path.exists(str(SERVICE_ACCOUNT_KEY)):
        log.warning("Firebase key not found. Set FIREBASE_KEY_PATH in .env")

    model_path = find_best_model()
    if not model_path:
        missing.append("No valid model found in any path")

    if str(VIDEO_SOURCE) != "0" and not os.path.exists(VIDEO_SOURCE):
        mp4_files = glob.glob(os.path.join(BASE_DIR, "*.mp4"))
        if mp4_files:
            log.warning(f"VIDEO_SOURCE not found, using: {mp4_files[0]}")
            import config
            config.VIDEO_SOURCE = mp4_files[0]
            jid = list(JUNCTIONS.keys())[0]
            JUNCTIONS[jid] = mp4_files[0]
        else:
            missing.append(f"No video found. Put a .mp4 file in {BASE_DIR}")

    if missing:
        for e in missing:
            log.error(e)
        sys.exit(1)

    log.info(f"  Mode: {PERFORMANCE_MODE} | Skip: 1/{FRAME_SKIP}")
    log.info(f"  Res: {INFERENCE_RESOLUTION} | Confirm: {CONFIRM_FRAMES} frames")
    log.info(f"  Weighted Vote Threshold: {WEIGHTED_VOTE_THRESHOLD}")
    log.info(f"  Debug: {DEBUG_MODE} | FP Save: {SAVE_FALSE_POSITIVES}")
    log.info(f"  CSV: {get_csv_path()}")
    log.info(f"  Modules: Violations={USE_VIOLATION_DETECTION} "
             f"VehicleDB={USE_VEHICLE_DATABASE} "
             f"Watchlist={USE_WATCHLIST} Congestion={USE_SMART_CONGESTION}")
    log.info("=" * 55)

    try:
        from firebase_sender import initialize_junctions
        initialize_junctions()
    except Exception as e:
        log.warning(f"Firebase init failed: {e} — CSV-only mode.")

    if USE_DAILY_REPORTS:
        try:
            import schedule
            from firebase_sender import get_db_ref
            from report_generator import start_report_scheduler
            start_report_scheduler(db_ref=get_db_ref())
            log.info("Report scheduler started.")
        except ImportError:
            log.warning("schedule not installed — run: pip install schedule")
        except Exception as e:
            log.warning(f"Report scheduler failed: {e}")

    dashboard_dir = os.path.join(BASE_DIR, "dashboard")
    if os.path.exists(dashboard_dir):
        start_dashboard_server(dashboard_dir)
        time.sleep(0.5)
        log.info("Opening dashboard at http://localhost:8080")
        webbrowser.open("http://localhost:8080")

    log.info("System ready ✓")

    jid = list(JUNCTIONS.keys())[0]
    try:
        run_detection(jid, JUNCTIONS[jid])
    except KeyboardInterrupt:
        log.info("Shutdown requested by user.")
    except Exception as e:
        log.error(f"Fatal error in detection loop: {e}")
        import traceback
        log.error(traceback.format_exc())
    finally:
        log.info("System shutdown complete.")
