"""
MedRoute AI — Model Evaluator  v5.0
=======================================
Evaluation utilities for ambulance detection model:
- Precision, Recall, mAP calculation
- False positive / missed detection counting
- Per-frame detection statistics
- Confusion summary, CSV export, performance graphs
"""

import os, sys, csv, json, time
from datetime import datetime
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from logger import get_logger
from config import (MODEL_PATH, CONFIDENCE_THRESHOLD, INFERENCE_RESOLUTION,
                    REPORTS_FOLDER, BASE_DIR, USE_GPU)

log = get_logger("evaluator")


def evaluate_model(model_path: str = None, data_yaml: str = None,
                   conf_threshold: float = None, iou_threshold: float = 0.5,
                   save_results: bool = True) -> dict:
    """Run model evaluation using ultralytics built-in validation.

    Returns:
        dict with precision, recall, mAP50, mAP50-95, and per-class metrics
    """
    from ultralytics import YOLO

    mp = model_path or MODEL_PATH
    ct = conf_threshold or CONFIDENCE_THRESHOLD

    if not os.path.exists(mp):
        log.error(f"Model not found: {mp}")
        return {}

    log.info(f"Evaluating model: {os.path.basename(mp)}")
    log.info(f"Conf threshold: {ct} | IoU threshold: {iou_threshold}")

    model = YOLO(mp)
    t0 = time.time()

    try:
        metrics = model.val(
            data=data_yaml,
            conf=ct,
            iou=iou_threshold,
            imgsz=INFERENCE_RESOLUTION,
            verbose=False,
        )

        elapsed = time.time() - t0
        results = {
            "model": os.path.basename(mp),
            "timestamp": datetime.now().isoformat(),
            "eval_time_s": round(elapsed, 1),
            "conf_threshold": ct,
            "iou_threshold": iou_threshold,
            "precision": round(float(metrics.box.mp), 4),
            "recall": round(float(metrics.box.mr), 4),
            "mAP50": round(float(metrics.box.map50), 4),
            "mAP50_95": round(float(metrics.box.map), 4),
            "f1_score": 0.0,
        }
        p, r = results["precision"], results["recall"]
        if p + r > 0:
            results["f1_score"] = round(2 * p * r / (p + r), 4)

        log.info(f"Precision: {results['precision']:.4f}")
        log.info(f"Recall: {results['recall']:.4f}")
        log.info(f"mAP@50: {results['mAP50']:.4f}")
        log.info(f"mAP@50-95: {results['mAP50_95']:.4f}")
        log.info(f"F1: {results['f1_score']:.4f}")

        if save_results:
            _save_evaluation(results)

        return results

    except Exception as e:
        log.error(f"Evaluation failed: {e}")
        return {"error": str(e)}


def evaluate_on_video(model_path: str = None, video_path: str = None,
                      max_frames: int = 500) -> dict:
    """Evaluate model on a video file, collecting per-frame stats."""
    import cv2
    from ultralytics import YOLO

    mp = model_path or MODEL_PATH
    if not os.path.exists(mp):
        log.error(f"Model not found: {mp}")
        return {}

    model = YOLO(mp)
    cap = cv2.VideoCapture(video_path or 0)
    if not cap.isOpened():
        log.error("Cannot open video source")
        return {}

    stats = {"frames": 0, "total_detections": 0, "ambulance_detections": 0,
             "non_ambulance_detections": 0, "confidences": [],
             "per_frame": [], "detection_frames": 0, "empty_frames": 0}

    fc = 0
    while fc < max_frames:
        ret, frame = cap.read()
        if not ret: break
        fc += 1

        results = model(frame, verbose=False, imgsz=INFERENCE_RESOLUTION,
                        conf=CONFIDENCE_THRESHOLD)
        frame_dets = 0; frame_amb = 0
        for r in results:
            for box in r.boxes:
                conf = float(box.conf[0]); lid = int(box.cls[0])
                label = model.names[lid]
                stats["confidences"].append(conf)
                stats["total_detections"] += 1
                frame_dets += 1
                if label == "ambulance":
                    stats["ambulance_detections"] += 1; frame_amb += 1
                else:
                    stats["non_ambulance_detections"] += 1

        stats["per_frame"].append({"frame":fc,"detections":frame_dets,"ambulances":frame_amb})
        if frame_dets > 0: stats["detection_frames"] += 1
        else: stats["empty_frames"] += 1

        if fc % 100 == 0:
            log.info(f"Evaluated {fc}/{max_frames} frames...")

    cap.release()
    stats["frames"] = fc
    confs = stats["confidences"]
    stats["avg_confidence"] = round(sum(confs)/len(confs),3) if confs else 0
    stats["min_confidence"] = round(min(confs),3) if confs else 0
    stats["max_confidence"] = round(max(confs),3) if confs else 0
    stats["detection_rate"] = round(stats["detection_frames"]/max(fc,1)*100,1)

    log.info(f"Evaluation complete: {fc} frames, {stats['total_detections']} detections")
    return stats


def _save_evaluation(results: dict):
    """Save evaluation results to JSON and CSV."""
    os.makedirs(REPORTS_FOLDER, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")

    # JSON
    jp = os.path.join(REPORTS_FOLDER, f"model_eval_{ts}.json")
    with open(jp, "w") as f:
        json.dump(results, f, indent=2)

    # CSV (append)
    cp = os.path.join(REPORTS_FOLDER, "model_evaluations.csv")
    exists = os.path.exists(cp)
    with open(cp, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["timestamp","model","precision","recall",
                                           "mAP50","mAP50_95","f1_score","eval_time_s"])
        if not exists: w.writeheader()
        w.writerow({k: results.get(k,"") for k in w.fieldnames})

    log.info(f"Evaluation saved: {jp}")


def generate_performance_graphs(eval_csv: str = None):
    """Generate performance trend graphs from evaluation CSV."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        log.warning("matplotlib not installed — skipping graphs")
        return

    cp = eval_csv or os.path.join(REPORTS_FOLDER, "model_evaluations.csv")
    if not os.path.exists(cp):
        log.warning("No evaluation data found"); return

    rows = []
    with open(cp, "r") as f:
        for r in csv.DictReader(f): rows.append(r)
    if not rows: return

    metrics = ["precision","recall","mAP50","f1_score"]
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    fig.suptitle("MedRoute AI — Model Performance Trends", fontsize=14)

    for ax, m in zip(axes.flatten(), metrics):
        vals = [float(r.get(m, 0)) for r in rows]
        ax.plot(vals, "o-", linewidth=2)
        ax.set_title(m.upper()); ax.set_ylabel("Score"); ax.set_xlabel("Evaluation #")
        ax.set_ylim(0, 1); ax.grid(True, alpha=0.3)

    plt.tight_layout()
    out = os.path.join(REPORTS_FOLDER, "performance_trends.png")
    plt.savefig(out, dpi=150); plt.close()
    log.info(f"Performance graph saved: {out}")


if __name__ == "__main__":
    print("=" * 55)
    print("  MedRoute AI — Model Evaluator v5.0")
    print("=" * 55)
    r = evaluate_model()
    if r and "error" not in r:
        generate_performance_graphs()
        print(f"\nPrecision: {r['precision']:.4f} | Recall: {r['recall']:.4f}")
        print(f"mAP@50: {r['mAP50']:.4f} | F1: {r['f1_score']:.4f}")
