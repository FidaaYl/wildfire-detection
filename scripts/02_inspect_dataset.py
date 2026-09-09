"""
02_inspect_dataset.py - Dataset Inspection & Statistics
========================================================
Inspects the D-Fire dataset structure, class distribution,
bounding box statistics, and image properties.
Generates visualizations saved to results/plots/.
"""

import os
import sys
from pathlib import Path
from collections import Counter, defaultdict

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from PIL import Image
from tqdm import tqdm
from tabulate import tabulate

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

RAW_DIR = PROJECT_ROOT / "data" / "raw" / "dfire"
PLOTS_DIR = PROJECT_ROOT / "results" / "plots"
REPORTS_DIR = PROJECT_ROOT / "results" / "reports"

CLASS_NAMES = {0: "fire", 1: "smoke"}


def find_dataset_root(raw_dir: Path) -> Path:
    if (raw_dir / "data").exists():
        return raw_dir / "data"
    candidate = raw_dir / "DFireDataset-main"
    if candidate.exists():
        return candidate
    for d in raw_dir.iterdir():
        if d.is_dir() and any((d / sub).exists() for sub in ["train", "test"]):
            return d
    return raw_dir


def parse_yolo_label(label_path: Path) -> list:
    annotations = []
    try:
        with open(label_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                parts = line.split()
                if len(parts) >= 5:
                    cls_id = int(parts[0])
                    x_c, y_c, w, h = float(parts[1]), float(parts[2]), float(parts[3]), float(parts[4])
                    annotations.append((cls_id, x_c, y_c, w, h))
    except Exception as e:
        pass
    return annotations


def inspect_split(split_dir: Path, split_name: str) -> dict:
    images_dir = split_dir / "images"
    labels_dir = split_dir / "labels"

    if not images_dir.exists():
        images_dir = split_dir
        labels_dir = split_dir

    image_extensions = {".jpg", ".jpeg", ".png", ".bmp"}
    image_files = sorted(
        f for f in images_dir.rglob("*") if f.suffix.lower() in image_extensions
    )

    if not image_files:
        return {}

    class_counts = Counter()
    bbox_widths = []
    bbox_heights = []
    bbox_areas = []
    bbox_aspect_ratios = []
    bbox_centers_x = []
    bbox_centers_y = []
    bboxes_per_image = []
    image_widths = []
    image_heights = []
    images_with_fire = 0
    images_with_smoke = 0
    images_with_both = 0
    images_with_none = 0
    empty_label_count = 0
    missing_label_count = 0
    corrupt_images = 0

    for img_path in tqdm(image_files, desc=f"  Inspecting {split_name}", leave=False):
        try:
            with Image.open(img_path) as img:
                w, h = img.size
                image_widths.append(w)
                image_heights.append(h)
        except Exception:
            corrupt_images += 1
            continue

        label_path = labels_dir / f"{img_path.stem}.txt"
        if not label_path.exists():
            label_path = img_path.with_suffix(".txt")

        if not label_path.exists():
            missing_label_count += 1
            bboxes_per_image.append(0)
            images_with_none += 1
            continue

        annotations = parse_yolo_label(label_path)

        if len(annotations) == 0:
            empty_label_count += 1
            bboxes_per_image.append(0)
            images_with_none += 1
            continue

        bboxes_per_image.append(len(annotations))

        classes_in_image = set()
        for cls_id, x_c, y_c, bw, bh in annotations:
            class_counts[cls_id] += 1
            classes_in_image.add(cls_id)
            bbox_widths.append(bw)
            bbox_heights.append(bh)
            bbox_areas.append(bw * bh)
            if bh > 0:
                bbox_aspect_ratios.append(bw / bh)
            bbox_centers_x.append(x_c)
            bbox_centers_y.append(y_c)

        has_fire = 0 in classes_in_image
        has_smoke = 1 in classes_in_image
        if has_fire and has_smoke:
            images_with_both += 1
        elif has_fire:
            images_with_fire += 1
        elif has_smoke:
            images_with_smoke += 1
        else:
            images_with_none += 1

    return {
        "split": split_name,
        "total_images": len(image_files),
        "corrupt_images": corrupt_images,
        "missing_labels": missing_label_count,
        "empty_labels": empty_label_count,
        "class_counts": dict(class_counts),
        "total_bboxes": sum(class_counts.values()),
        "images_fire_only": images_with_fire,
        "images_smoke_only": images_with_smoke,
        "images_both": images_with_both,
        "images_none": images_with_none,
        "bboxes_per_image": bboxes_per_image,
        "bbox_widths": bbox_widths,
        "bbox_heights": bbox_heights,
        "bbox_areas": bbox_areas,
        "bbox_aspect_ratios": bbox_aspect_ratios,
        "bbox_centers_x": bbox_centers_x,
        "bbox_centers_y": bbox_centers_y,
        "image_widths": image_widths,
        "image_heights": image_heights,
    }


def generate_plots(all_stats: list, output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid", palette="muted")

    fig, axes = plt.subplots(1, len(all_stats), figsize=(5 * len(all_stats), 5))
    if len(all_stats) == 1:
        axes = [axes]
    for ax, stats in zip(axes, all_stats):
        classes = sorted(stats["class_counts"].keys())
        counts = [stats["class_counts"].get(c, 0) for c in classes]
        names = [CLASS_NAMES.get(c, f"cls_{c}") for c in classes]
        bars = ax.bar(names, counts, color=["#e74c3c", "#95a5a6"])
        ax.set_title(f"{stats['split'].upper()} — Class BBoxes")
        ax.set_ylabel("Bounding Box Count")
        for bar, count in zip(bars, counts):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 50,
                    str(count), ha="center", va="bottom", fontsize=10)
    plt.tight_layout()
    plt.savefig(output_dir / "class_distribution.png", dpi=150)
    plt.close()


def save_report(all_stats: list, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)

    lines = []
    lines.append("=" * 60)
    lines.append("D-FIRE DATASET INSPECTION REPORT")
    lines.append("=" * 60)

    headers = ["Split", "Images", "Bboxes", "Fire", "Smoke", "Fire Only", "Smoke Only", "Both", "None"]
    rows = []
    total_images = 0
    total_bboxes = 0
    for stats in all_stats:
        row = [
            stats["split"].upper(),
            stats["total_images"],
            stats["total_bboxes"],
            stats["class_counts"].get(0, 0),
            stats["class_counts"].get(1, 0),
            stats["images_fire_only"],
            stats["images_smoke_only"],
            stats["images_both"],
            stats["images_none"],
        ]
        rows.append(row)
        total_images += stats["total_images"]
        total_bboxes += stats["total_bboxes"]

    lines.append("\n" + tabulate(rows, headers=headers, tablefmt="grid"))
    lines.append(f"\nTotal images: {total_images}")
    lines.append(f"Total bounding boxes: {total_bboxes}")

    report_text = "\n".join(lines)
    with open(output_path, "w", encoding="utf-8") as f:
        f.write(report_text)

    print(f"\nReport saved to: {output_path}")
    print(report_text)


def main():
    print("=" * 60)
    print("D-Fire Dataset Inspection")
    print("=" * 60)

    dataset_root = find_dataset_root(RAW_DIR)
    print(f"Dataset root: {dataset_root}")

    all_stats = []
    possible_splits = ["train", "val", "test"]

    for split_name in possible_splits:
        split_dir = dataset_root / split_name
        if split_dir.exists():
            stats = inspect_split(split_dir, split_name)
            if stats:
                all_stats.append(stats)

    if not all_stats:
        print("ERROR: No data found to inspect!")
        return

    generate_plots(all_stats, PLOTS_DIR)
    save_report(all_stats, REPORTS_DIR / "dataset_inspection_report.txt")

    print("\n" + "=" * 60)
    print("Inspection complete!")
    print("=" * 60)


if __name__ == "__main__":
    main()