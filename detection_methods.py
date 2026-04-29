"""
MedRoute AI — Three Voting System Detection Methods
=====================================================
YOLO, OCR/Symbol, Color/Siren detection methods.
Each returns a vote for the ambulance voting system.
"""

import cv2
from collections import deque

from logger import get_logger
from config import (
    CONFIDENCE_THRESHOLD, INFERENCE_RESOLUTION,
    MIN_BOX_AREA_RATIO, MAX_BOX_AREA_RATIO, MIN_ASPECT_RATIO,
    MIN_BOX_PX, MAX_BOX_PX,
    RED_CROSS_MIN_SOLIDITY, RED_CROSS_MAX_SOLIDITY, RED_CROSS_MIN_AREA,
    OCR_EVERY_N_FRAMES, AMBULANCE_KEYWORDS, USE_GPU,
)

log = get_logger("methods")

_ocr_reader = None


def _get_ocr():
    """Lazy-load EasyOCR reader."""
    global _ocr_reader
    if _ocr_reader is None:
        import easyocr
        log.info("Loading EasyOCR...")
        _ocr_reader = easyocr.Reader(['en'], gpu=USE_GPU)
        log.info("EasyOCR ready.")
    return _ocr_reader


# ── METHOD 1: YOLO ─────────────────────────────────────────
def method_yolo(model, frame, gpu):
    """Run YOLOv8 inference, return filtered detections."""
    fh, fw = frame.shape[:2]
    frame_area = fw * fh
    results = model(frame, verbose=False, half=gpu, imgsz=INFERENCE_RESOLUTION)
    dets = []
    for r in results:
        for box in r.boxes:
            conf = float(box.conf[0])
            if conf < CONFIDENCE_THRESHOLD:
                continue
            lid = int(box.cls[0])
            label = model.names[lid]
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            bw, bh = x2 - x1, y2 - y1
            ar = bw * bh / frame_area
            if ar < MIN_BOX_AREA_RATIO or ar > MAX_BOX_AREA_RATIO:
                continue
            # v5.0: Reject extremely small or large boxes by pixel size
            if bw < MIN_BOX_PX or bh < MIN_BOX_PX:
                continue
            if bw > MAX_BOX_PX or bh > MAX_BOX_PX:
                continue
            if bh > 0 and bw / bh < MIN_ASPECT_RATIO and label == "ambulance":
                continue
            dets.append((x1, y1, x2, y2, conf, label))
    return dets


# ── METHOD 2: SYMBOL / OCR ─────────────────────────────────
def _detect_red_cross_strict(crop):
    """Detect red cross symbol on a vehicle crop."""
    if crop.size == 0 or crop.shape[0] < 20 or crop.shape[1] < 20:
        return False
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    ch, cw = crop.shape[:2]; crop_area = ch * cw
    white_mask = cv2.inRange(hsv, (0, 0, 180), (180, 40, 255))
    if cv2.countNonZero(white_mask) / crop_area < 0.25:
        return False
    m1 = cv2.inRange(hsv, (0, 130, 120), (8, 255, 255))
    m2 = cv2.inRange(hsv, (165, 130, 120), (180, 255, 255))
    mask = cv2.bitwise_or(m1, m2)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k, iterations=2)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, k, iterations=2)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for cnt in contours:
        a = cv2.contourArea(cnt)
        if a < crop_area * RED_CROSS_MIN_AREA or a > crop_area * 0.10:
            continue
        x, y, w, h = cv2.boundingRect(cnt)
        if w < 8 or h < 8:
            continue
        ar2 = float(w) / float(h)
        if ar2 < 0.6 or ar2 > 1.7:
            continue
        hull_a = cv2.contourArea(cv2.convexHull(cnt))
        if hull_a == 0:
            continue
        sol = a / hull_a
        if sol < RED_CROSS_MIN_SOLIDITY or sol > RED_CROSS_MAX_SOLIDITY:
            continue
        roi = white_mask[y:y+h, x:x+w]
        if roi.size > 0 and cv2.countNonZero(roi) / roi.size < 0.15:
            continue
        return True
    return False


def method_symbol_ocr(frame, x1, y1, x2, y2, frame_count, cache, det_id, fps):
    """Check for red cross symbol and ambulance text via OCR."""
    h, w = frame.shape[:2]
    crop = frame[max(0, y1):min(h, y2), max(0, x1):min(w, x2)]
    if crop.size == 0:
        return False, ""
    if _detect_red_cross_strict(crop):
        cache[det_id] = (True, "RED_CROSS")
        return True, "RED_CROSS"
    # Smart OCR: skip if already cached for this track ID
    if det_id in cache:
        cached = cache[det_id]
        if cached[0]:
            return cached
    # Dynamic OCR interval: slow down if FPS drops
    ocr_interval = OCR_EVERY_N_FRAMES
    if fps > 0 and fps < 10:
        ocr_interval = OCR_EVERY_N_FRAMES * 2
    if frame_count % ocr_interval == 0:
        ocr = _get_ocr()
        pad = 10
        padded = frame[max(0, y1-pad):min(h, y2+pad), max(0, x1-pad):min(w, x2+pad)]
        try:
            results = ocr.readtext(padded)
            for (_, text, prob) in results:
                if prob < 0.4:
                    continue
                tu = text.upper().strip()
                for kw in AMBULANCE_KEYWORDS:
                    if kw in tu or tu in kw or kw in tu[::-1]:
                        cache[det_id] = (True, tu)
                        return True, tu
        except Exception:
            pass
        cache[det_id] = (False, "")
        return False, ""
    return cache.get(det_id, (False, ""))


# ── METHOD 3: COLOR / SIREN ────────────────────────────────
_siren_buf = {}


def method_color_siren(frame, x1, y1, x2, y2, det_id):
    """Detect ambulance by body color and siren light blinking."""
    h, w = frame.shape[:2]
    crop = frame[max(0, y1):min(h, y2), max(0, x1):min(w, x2)]
    if crop.size == 0:
        return False, "unknown", False
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    px = crop.shape[0] * crop.shape[1]
    if px == 0:
        return False, "unknown", False
    white_r = cv2.countNonZero(cv2.inRange(hsv, (0, 0, 180), (180, 40, 255))) / px
    yellow_r = cv2.countNonZero(cv2.inRange(hsv, (15, 80, 150), (35, 255, 255))) / px
    color = "white" if white_r > 0.35 else ("yellow" if yellow_r > 0.25 else "other")
    rm1 = cv2.inRange(hsv, (0, 100, 100), (10, 255, 255))
    rm2 = cv2.inRange(hsv, (160, 100, 100), (180, 255, 255))
    has_red = cv2.countNonZero(cv2.bitwise_or(rm1, rm2)) / px > 0.04
    sh = max(1, int(crop.shape[0] * 0.2))
    siren = crop[0:sh, :]
    if siren.size > 0:
        sv = cv2.cvtColor(siren, cv2.COLOR_BGR2HSV)
        rs = cv2.countNonZero(cv2.inRange(sv, (0, 150, 150), (10, 255, 255)))
        bs = cv2.countNonZero(cv2.inRange(sv, (100, 150, 150), (130, 255, 255)))
        if det_id not in _siren_buf:
            _siren_buf[det_id] = deque(maxlen=15)
        _siren_buf[det_id].append(rs + bs)
    has_blink = False
    if det_id in _siren_buf and len(_siren_buf[det_id]) >= 8:
        vals = list(_siren_buf[det_id])
        mean = sum(vals) / len(vals)
        if mean > 0:
            var = sum((v - mean) ** 2 for v in vals) / len(vals)
            has_blink = var > 1000
    return (color in ("white", "yellow")) and (has_red or has_blink), color, has_red
