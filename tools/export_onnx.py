"""
MedRoute AI — ONNX Export Tool  v5.1
========================================
Export YOLOv8 model to ONNX format for deployment.
- Saves inside exports/ directory
- Validates output file
- Logs export success/failure
"""

import os, sys, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from logger import get_logger
from config import MODEL_PATH, INFERENCE_RESOLUTION, BASE_DIR, EXPORTS_FOLDER

log = get_logger("onnx_export")


def export_to_onnx(model_path=None, output_dir=None, imgsz=None, half=False):
    """Export YOLO model to ONNX format.

    Args:
        model_path: Path to .pt model file
        output_dir: Directory to save ONNX file (default: exports/)
        imgsz: Inference resolution
        half: Use FP16

    Returns:
        Path to exported ONNX file, or empty string on failure
    """
    from ultralytics import YOLO

    mp = model_path or MODEL_PATH
    imgsz = imgsz or INFERENCE_RESOLUTION
    out = output_dir or EXPORTS_FOLDER
    os.makedirs(out, exist_ok=True)

    if not os.path.exists(mp):
        # Try auto-discovery
        from model_manager import find_best_model
        mp = find_best_model()
        if not mp:
            log.error("No model found for export")
            return ""

    log.info(f"Exporting {os.path.basename(mp)} to ONNX (imgsz={imgsz})...")

    try:
        model = YOLO(mp)
        t0 = time.time()
        result = model.export(format="onnx", imgsz=imgsz, half=half, simplify=True)
        elapsed = time.time() - t0

        if result and os.path.exists(str(result)):
            # Move to exports/ directory
            onnx_name = os.path.basename(str(result))
            dest = os.path.join(out, onnx_name)
            if str(result) != dest:
                try:
                    import shutil
                    shutil.move(str(result), dest)
                    result = dest
                except Exception:
                    pass

            # Validate output
            size_mb = os.path.getsize(str(result)) / (1024 * 1024)
            if size_mb < 0.5:
                log.warning(f"ONNX file suspiciously small: {size_mb:.1f} MB")
            else:
                log.info(f"Export SUCCESS in {elapsed:.1f}s: {result} ({size_mb:.1f} MB)")
            return str(result)
        else:
            log.error("Export returned no valid path")
            return ""

    except Exception as e:
        log.error(f"ONNX export failed: {e}")
        return ""


if __name__ == "__main__":
    print("=" * 50)
    print("  MedRoute AI — ONNX Export Tool v5.1")
    print("=" * 50)
    path = export_to_onnx()
    if path:
        print(f"\nExported: {path}")
        sz = os.path.getsize(path) / (1024 * 1024)
        print(f"Size: {sz:.1f} MB")
    else:
        print("\nExport failed!")
