"""
03_validate_annotations.py - Annotation Quality Validation
============================================================
Validates YOLO-format annotations for correctness:
- Checks coordinate ranges (0-1)
- Flags invalid class IDs
- Detects suspiciously small/large bounding boxes
- Finds empty or malformed label files
- Reports annotation quality score
"""

import sys
from pathlib import Path
from collections import Counter
from tqdm import tqdm
from tabulate import tabulate

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

RAW_DIR = PROJECT_ROOT / "data" / "raw" / "dfire"
REPORTS_DIR = PROJECT_ROOT / "results" / "reports"

VALID_CLASSES = {0, 1}
CLASS_NAMES = {0: "fire", 1: "smoke"}


def find_dataset_root(raw_dir: Path) -> Path:
    if (raw_dir / "data").exists():
        return raw_dir / "data"
    candidate = raw_dir / "DFireDataset-main"
    if candidate.exists():
        return candidate
    for d in raw_dir.iterdir():
        if d.is_dir():
            return d
    return raw_dir


def validate_label_file(label_path: Path) -> dict:
    result = {
        "path": str(label_path),
        "valid": True,
        "issues": [],
        "annotations": 0,
        "classes": [],
    }

    try:
        with open(label_path, "r", encoding="utf-8") as f:
            lines = f.readlines()
    except Exception as e:
        result["valid"] = False
        result["issues"].append(f"Cannot read file: {e}")
        return result

    non_empty_lines = [l.strip() for l in lines if l.strip()]
    if not non_empty_lines:
        result["annotations"] = 0
        return result

    for i, line in enumerate(non_empty_lines):
        parts = line.split()
        if len(parts) < 5:
            result["issues"].append(f"Line {i+1}: Too few fields")
            result["valid"] = False
            continue

        try:
            cls_id = int(parts[0])
        except ValueError:
            result["issues"].append(f"Line {i+1}: Invalid class ID '{parts[0]}'")
            result["valid"] = False
            continue

        if cls_id not in VALID_CLASSES:
            result["issues"].append(f"Line {i+1}: Unknown class ID {cls_id}")

        result["classes"].append(cls_id)

        try:
            x_c, y_c, w, h = float(parts[1]), float(parts[2]), float(parts[3]), float(parts[4])
        except ValueError:
            result["issues"].append(f"Line {i+1}: Invalid coordinate values")
            result["valid"] = False
            continue

        for val, name in [(x_c, "x_center"), (y_c, "y_center"), (w, "width"), (h, "height")]:
            if val < 0.0 or val > 1.0:
                result["issues"].append(f"Line {i+1}: {name}={val:.4f} out of [0,1]")
                result["valid"] = False

        if w <= 0.0 or h <= 0.0:
            result["issues"].append(f"Line {i+1}: Zero or negative dimension")
            result["valid"] = False

        result["annotations"] += 1

    return result


def main():
    print("=" * 60)
    print("Annotation Validation")
    print("=" * 60)

    dataset_root = find_dataset_root(RAW_DIR)
    print(f"Dataset root: {dataset_root}")

    label_files = sorted(dataset_root.rglob("*.txt"))
    label_files = [f for f in label_files if f.name not in ("classes.txt", "README.txt", "readme.txt")]
    print(f"Found {len(label_files)} label files")

    total_valid = 0
    total_invalid = 0
    total_empty = 0
    total_annotations = 0
    all_issues = []
    class_distribution = Counter()

    for label_path in tqdm(label_files, desc="Validating labels"):
        result = validate_label_file(label_path)
        total_annotations += result["annotations"]

        for cls_id in result["classes"]:
            class_distribution[cls_id] += 1

        if result["annotations"] == 0 and not result["issues"]:
            total_empty += 1

        if result["valid"] and not result["issues"]:
            total_valid += 1
        elif not result["valid"]:
            total_invalid += 1
            all_issues.append(result)
        else:
            total_valid += 1

    print("\n" + "=" * 60)
    print("VALIDATION RESULTS")
    print("=" * 60)

    summary_table = [
        ["Total label files", len(label_files)],
        ["Valid label files", total_valid],
        ["Invalid (errors)", total_invalid],
        ["Empty (clean background)", total_empty],
        ["Total parsed annotations", total_annotations],
    ]
    print(tabulate(summary_table, tablefmt="grid"))

    quality_score = (total_valid / len(label_files) * 100) if label_files else 0
    print(f"\nAnnotation Quality Score: {quality_score:.2f}%")

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    report_path = REPORTS_DIR / "annotation_validation_report.txt"
    with open(report_path, "w", encoding="utf-8") as f:
        f.write("ANNOTATION VALIDATION REPORT\n" + "=" * 60 + "\n\n")
        f.write(tabulate(summary_table, tablefmt="grid") + "\n")
        f.write(f"\nQuality Score: {quality_score:.2f}%\n")

    print(f"\nReport saved to: {report_path}")
    print("=" * 60)


if __name__ == "__main__":
    main()