"""
ASEP — YOLOv8 Training Script
================================
Trains ambulance detection model optimized for RTX 4050.
Updated version with safer memory use and better validation.
"""

from ultralytics import YOLO
import os, sys

from config import (
    BASE_MODEL,
    DATASET_YAML,
    TRAIN_EPOCHS,
    TRAIN_BATCH,
    TRAIN_PATIENCE,
    TRAIN_WORKERS,
    TRAIN_AMP,
    FRAME_RESIZE,
    AUGMENTATION,
)


def train():

    # ---- Check dataset exists ----
    if not os.path.exists(DATASET_YAML):
        print(f"[ERROR] Dataset not found: {DATASET_YAML}")
        sys.exit(1)

    print("=" * 50)
    print("  ASEP — Model Training (GPU Expected)")
    print("=" * 50)

    # ---- Load model ----
    model = YOLO(BASE_MODEL)

    print(f"[TRAIN] Base Model: {BASE_MODEL}")
    print(f"[TRAIN] Epochs: {TRAIN_EPOCHS}")
    print(f"[TRAIN] Batch Size: {TRAIN_BATCH}")

    # ---- Train model ----
    model.train(
        data=DATASET_YAML,
        epochs=TRAIN_EPOCHS,
        imgsz=FRAME_RESIZE,
        batch=TRAIN_BATCH,

        name="ambulance_model_v3",
        project="runs/detect",

        patience=TRAIN_PATIENCE,

        device=0,              # Use GPU
        amp=TRAIN_AMP,

        workers=TRAIN_WORKERS,

        cache=False,           # IMPORTANT: safer for large datasets

        **AUGMENTATION,
    )

    print("\n[TRAIN] Training complete.")

    # ---- Load best model ----
    best_model_path = "runs/detect/ambulance_model_v3/weights/best.pt"

    if not os.path.exists(best_model_path):
        print("[ERROR] Best model not found.")
        return

    best = YOLO(best_model_path)

    print("\n[VALIDATION] Running final validation...")

    metrics = best.val(
        data=DATASET_YAML,
        device=0
    )

    # ---- Print results ----
    print("\n[RESULTS]")

    print(f"mAP50:     {metrics.box.map50:.4f}")
    print(f"mAP50-95:  {metrics.box.map:.4f}")
    print(f"Precision: {metrics.box.mp:.4f}")
    print(f"Recall:    {metrics.box.mr:.4f}")

    if metrics.box.map50 >= 0.90:
        print("\n✓ PASS — Strong model")
    elif metrics.box.map50 >= 0.80:
        print("\n✓ GOOD — Usable model")
    else:
        print("\n✗ Weak model — Needs more data or tuning")


if __name__ == "__main__":
    train()