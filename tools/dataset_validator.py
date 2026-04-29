"""
MedRoute AI — Dataset Validator  v5.1
========================================
Validates YOLOv8 dataset quality with streaming validation:
- Detect missing labels / mismatched image-label pairs
- Verify bounding box validity safely
- Report corrupted labels
- Generate detailed JSON report
- Streaming validation (no bulk image loading)
- Class distribution report
"""

import os, sys, json, csv
from pathlib import Path
from datetime import datetime
from collections import Counter

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from logger import get_logger
from config import DATASET_YAML, BASE_DIR, REPORTS_FOLDER

log = get_logger("dataset_validator")
IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


def _find_dataset_dirs(yaml_path):
    dirs = {"train": None, "val": None, "test": None}
    if not os.path.exists(yaml_path):
        log.error(f"data.yaml not found: {yaml_path}")
        return dirs
    base = os.path.dirname(yaml_path)
    try:
        with open(yaml_path, "r") as f:
            for line in f:
                for split in ["train", "val", "test"]:
                    if line.strip().startswith(f"{split}:"):
                        p = line.split(":", 1)[1].strip().strip("'\"")
                        full = os.path.join(base, p) if not os.path.isabs(p) else p
                        if os.path.exists(full):
                            dirs[split] = full
    except Exception as e:
        log.error(f"Failed to parse data.yaml: {e}")
    return dirs


def validate_dataset(yaml_path=None, fix=False):
    """Run full streaming dataset validation."""
    yaml_path = yaml_path or DATASET_YAML
    report = {"timestamp": datetime.now().isoformat(), "yaml": yaml_path, "splits": {}, "issues": [], "summary": {}}
    dirs = _find_dataset_dirs(yaml_path)
    total_imgs = total_labels = total_issues = 0

    for split, img_dir in dirs.items():
        if not img_dir:
            report["issues"].append(f"{split}: directory not found")
            continue
        lbl_dir = img_dir.replace("images", "labels")
        if not os.path.exists(lbl_dir):
            report["issues"].append(f"{split}: labels directory missing: {lbl_dir}")
            continue
        try:
            sr = _validate_split_streaming(img_dir, lbl_dir, split, fix)
            report["splits"][split] = sr
            total_imgs += sr["total_images"]
            total_labels += sr["total_labels"]
            total_issues += len(sr["issues"])
        except Exception as e:
            report["issues"].append(f"{split}: validation error: {e}")

    report["summary"] = {"total_images": total_imgs, "total_labels": total_labels, "total_issues": total_issues, "is_valid": total_issues == 0}
    return report


def _validate_split_streaming(img_dir, lbl_dir, split, fix):
    """Validate a dataset split using streaming (one image at a time)."""
    result = {"total_images": 0, "total_labels": 0, "matched": 0, "missing_labels": [], "missing_images": [], "invalid_boxes": [], "corrupted_images": [], "corrupted_labels": [], "class_distribution": {}, "issues": []}

    # List files without loading images
    images = {}
    try:
        for f in os.listdir(img_dir):
            if Path(f).suffix.lower() in IMG_EXTS:
                images[Path(f).stem] = os.path.join(img_dir, f)
    except Exception as e:
        result["issues"].append(f"Cannot list image dir: {e}")
        return result

    labels = {}
    try:
        for f in os.listdir(lbl_dir):
            if f.endswith(".txt"):
                labels[Path(f).stem] = os.path.join(lbl_dir, f)
    except Exception as e:
        result["issues"].append(f"Cannot list label dir: {e}")
        return result

    result["total_images"] = len(images)
    result["total_labels"] = len(labels)

    # v5.1: Streaming image validation (check one at a time, don't hold in memory)
    try:
        import cv2
        for stem, path in images.items():
            img = cv2.imread(path)
            if img is None:
                result["corrupted_images"].append(path)
                result["issues"].append(f"Corrupted image: {os.path.basename(path)}")
                if fix:
                    try:
                        os.remove(path)
                        log.info(f"Removed corrupted: {path}")
                    except Exception:
                        pass
            del img  # Release memory immediately
    except ImportError:
        pass

    # Missing labels
    for stem in images:
        if stem not in labels and stem not in [Path(c).stem for c in result["corrupted_images"]]:
            result["missing_labels"].append(stem)

    # Missing images (orphan labels)
    for stem in labels:
        if stem not in images:
            result["missing_images"].append(stem)

    # Validate bounding boxes safely and count classes
    cls_count = Counter()
    for stem, lbl_path in labels.items():
        if stem not in images:
            continue
        result["matched"] += 1
        try:
            with open(lbl_path, "r") as f:
                for li, line in enumerate(f):
                    line = line.strip()
                    if not line:
                        continue
                    parts = line.split()
                    if len(parts) < 5:
                        result["invalid_boxes"].append(f"{stem}:L{li+1} insufficient fields ({len(parts)})")
                        continue
                    try:
                        cls_id = int(parts[0])
                        cls_count[cls_id] += 1
                        vals = [float(v) for v in parts[1:5]]
                        for v in vals:
                            if v < 0 or v > 1:
                                result["invalid_boxes"].append(f"{stem}:L{li+1} value {v} out of [0,1]")
                                break
                        if vals[2] <= 0 or vals[3] <= 0:
                            result["invalid_boxes"].append(f"{stem}:L{li+1} zero-area box")
                    except ValueError as ve:
                        result["corrupted_labels"].append(f"{stem}:L{li+1} parse error: {ve}")
        except Exception as e:
            result["corrupted_labels"].append(f"{stem}: read error: {e}")

    result["class_distribution"] = dict(cls_count)
    result["issues"].extend([f"Missing label: {s}" for s in result["missing_labels"][:10]])
    result["issues"].extend([f"Orphan label: {s}" for s in result["missing_images"][:10]])
    result["issues"].extend(result["corrupted_labels"][:10])

    log.info(f"[{split}] {result['matched']}/{result['total_images']} matched | "
             f"{len(result['missing_labels'])} missing labels | "
             f"{len(result['invalid_boxes'])} invalid boxes | "
             f"{len(result['corrupted_labels'])} corrupted labels | "
             f"Classes: {dict(cls_count)}")
    return result


def generate_report(report, output_dir=None):
    """Save validation report as JSON and CSV."""
    out = output_dir or REPORTS_FOLDER
    os.makedirs(out, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    jp = os.path.join(out, f"dataset_validation_{ts}.json")
    try:
        with open(jp, "w") as f:
            json.dump(report, f, indent=2)
        log.info(f"Report saved: {jp}")
    except Exception as e:
        log.error(f"Failed to save JSON report: {e}")
    cp = os.path.join(out, f"dataset_validation_{ts}.csv")
    try:
        with open(cp, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["split", "images", "labels", "matched", "missing_labels", "missing_images", "invalid_boxes", "corrupted_images", "corrupted_labels"])
            for split, sr in report.get("splits", {}).items():
                w.writerow([split, sr["total_images"], sr["total_labels"], sr["matched"], len(sr["missing_labels"]), len(sr["missing_images"]), len(sr["invalid_boxes"]), len(sr["corrupted_images"]), len(sr.get("corrupted_labels", []))])
        log.info(f"CSV saved: {cp}")
    except Exception as e:
        log.error(f"Failed to save CSV report: {e}")


if __name__ == "__main__":
    print("=" * 55)
    print("  MedRoute AI — Dataset Validator v5.1")
    print("=" * 55)
    report = validate_dataset(fix="--fix" in sys.argv)
    generate_report(report)
    s = report["summary"]
    status = "PASS ✓" if s["is_valid"] else f"FAIL ✗ ({s['total_issues']} issues)"
    print(f"\nResult: {status}")
    print(f"Images: {s['total_images']} | Labels: {s['total_labels']}")
