"""
07_dataset_report.py - Final Dataset Statistics & Academic Report
==================================================================
Compiles detailed statistical metrics and publication-ready charts
from the prepared dataset (train/val/test).
"""

import sys
from pathlib import Path
from collections import Counter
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

PREPARED_DIR = PROJECT_ROOT / "data" / "prepared"
PLOTS_DIR = PROJECT_ROOT / "results" / "plots"
REPORTS_DIR = PROJECT_ROOT / "results" / "reports"

CLASS_NAMES = {0: "fire", 1: "smoke"}


def analyze_prepared_dataset():
    stats = {}
    
    for split in ["train", "val", "test"]:
        img_dir = PREPARED_DIR / "images" / split
        lbl_dir = PREPARED_DIR / "labels" / split

        img_files = list(img_dir.glob("*.*"))
        
        class_counts = Counter()
        bbox_widths = []
        bbox_heights = []
        bbox_areas = []
        empty_images = 0

        for img_p in img_files:
            lbl_p = lbl_dir / f"{img_p.stem}.txt"
            if not lbl_p.exists() or lbl_p.stat().st_size == 0:
                empty_images += 1
                continue
            
            with open(lbl_p, "r") as f:
                lines = [l.strip() for l in f if l.strip()]
                if not lines:
                    empty_images += 1
                    continue
                
                for line in lines:
                    parts = line.split()
                    if len(parts) >= 5:
                        cls_id = int(parts[0])
                        class_counts[cls_id] += 1
                        w, h = float(parts[3]), float(parts[4])
                        bbox_widths.append(w)
                        bbox_heights.append(h)
                        bbox_areas.append(w * h)

        stats[split] = {
            "total_images": len(img_files),
            "annotated_images": len(img_files) - empty_images,
            "negative_images": empty_images,
            "class_counts": class_counts,
            "total_bboxes": sum(class_counts.values()),
            "bbox_widths": bbox_widths,
            "bbox_heights": bbox_heights,
            "bbox_areas": bbox_areas,
        }
        
    return stats


def generate_visualizations(stats):
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid")

    # 1. Split distribution bar plot
    fig, ax = plt.subplots(figsize=(8, 5))
    splits = ["train", "val", "test"]
    pos = [stats[s]["annotated_images"] for s in splits]
    neg = [stats[s]["negative_images"] for s in splits]

    p1 = ax.bar(splits, pos, label="Positive (Fire/Smoke)", color="#e74c3c")
    p2 = ax.bar(splits, neg, bottom=pos, label="Negative (Hard Negatives / Background)", color="#3498db")

    ax.set_title("Prepared Dataset Split Composition", fontsize=14, fontweight="bold")
    ax.set_ylabel("Image Count", fontsize=12)
    ax.legend()
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "dataset_split_composition.png", dpi=200)
    plt.close()

    # 2. Per-class box count across splits
    fig, ax = plt.subplots(figsize=(8, 5))
    x = np.arange(len(splits))
    width = 0.35
    fire_counts = [stats[s]["class_counts"].get(0, 0) for s in splits]
    smoke_counts = [stats[s]["class_counts"].get(1, 0) for s in splits]

    ax.bar(x - width/2, fire_counts, width, label="Fire (Class 0)", color="#d35400")
    ax.bar(x + width/2, smoke_counts, width, label="Smoke (Class 1)", color="#7f8c8d")

    ax.set_xticks(x)
    ax.set_xticklabels([s.upper() for s in splits])
    ax.set_title("Bounding Box Annotations by Class & Split", fontsize=14, fontweight="bold")
    ax.set_ylabel("Number of Bounding Boxes", fontsize=12)
    ax.legend()
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "class_distribution_by_split.png", dpi=200)
    plt.close()


def save_markdown_report(stats):
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    md_path = REPORTS_DIR / "final_dataset_report.md"

    rows = []
    tot_imgs = 0
    tot_fire = 0
    tot_smoke = 0
    tot_neg = 0

    for s, data in stats.items():
        fc = data["class_counts"].get(0, 0)
        sc = data["class_counts"].get(1, 0)
        rows.append([
            s.upper(),
            data["total_images"],
            data["annotated_images"],
            data["negative_images"],
            fc,
            sc,
            data["total_bboxes"]
        ])
        tot_imgs += data["total_images"]
        tot_fire += fc
        tot_smoke += sc
        tot_neg += data["negative_images"]

    headers = ["Split", "Total Images", "Positive Imgs", "Negative Imgs", "Fire BBoxes", "Smoke BBoxes", "Total BBoxes"]
    table_str = tabulate(rows, headers=headers, tablefmt="github")

    report_content = f"""# Prepared Wildfire & Smoke Dataset Statistics

## Dataset Overview
- **Total Images**: {tot_imgs:,}
- **Hard Negatives / Background Images**: {tot_neg:,}
- **Total Fire Annotations**: {tot_fire:,}
- **Total Smoke Annotations**: {tot_smoke:,}
- **Class Labels**: `0: fire`, `1: smoke`

## Split Distribution
{table_str}

## Class Balance Ratio
- **Fire to Smoke Bounding Box Ratio**: {tot_fire / max(1, tot_smoke):.2f} : 1
- **Negative-to-Positive Image Ratio**: {tot_neg / max(1, (tot_imgs - tot_neg)):.2f} : 1

*Generated automatically by 07_dataset_report.py*
"""
    with open(md_path, "w", encoding="utf-8") as f:
        f.write(report_content)

    print(f"\nReport written to: {md_path}")
    print(table_str)


def main():
    print("=" * 60)
    print("Prepared Dataset Report Generation")
    print("=" * 60)

    if not (PREPARED_DIR / "images" / "train").exists():
        print("ERROR: Prepared dataset not found. Run 06_assemble_dataset.py first.")
        return

    stats = analyze_prepared_dataset()
    generate_visualizations(stats)
    save_markdown_report(stats)

    print("\nVisualizations saved to results/plots/")
    print("=" * 60)


if __name__ == "__main__":
    main()