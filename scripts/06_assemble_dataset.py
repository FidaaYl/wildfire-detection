"""
06_assemble_dataset.py - Dataset Assembly & Train/Val/Test Split
================================================================
Merges D-Fire dataset, hard-negative collections, and user custom images
into a unified, validated YOLO-format dataset split into Train (80%), Val (10%), Test (10%).
Generates config/wildfire.yaml for YOLO training.
"""

import os
import sys
import shutil
import random
import yaml
from pathlib import Path
from collections import defaultdict
from tqdm import tqdm
from tabulate import tabulate

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

RAW_DFIRE_DIR = PROJECT_ROOT / "data" / "raw" / "dfire"
HARD_NEG_DIR = PROJECT_ROOT / "data" / "hard_negatives"
CUSTOM_DIR = PROJECT_ROOT / "data" / "custom"
PREPARED_DIR = PROJECT_ROOT / "data" / "prepared"
CONFIG_DIR = PROJECT_ROOT / "config"

SPLIT_RATIOS = {"train": 0.80, "val": 0.10, "test": 0.10}
RANDOM_SEED = 42


def find_dfire_root(raw_dir: Path) -> Path:
    if (raw_dir / "data").exists():
        return raw_dir / "data"
    candidate = raw_dir / "DFireDataset-main"
    if candidate.exists():
        return candidate
    for d in raw_dir.iterdir():
        if d.is_dir():
            return d
    return raw_dir


def collect_samples() -> list:
    samples = []
    image_exts = {".jpg", ".jpeg", ".png", ".bmp"}

    # 1. D-Fire Raw Data
    dfire_root = find_dfire_root(RAW_DFIRE_DIR)
    if dfire_root.exists():
        print(f"Scanning D-Fire directory: {dfire_root}")
        raw_images = [f for f in dfire_root.rglob("*") if f.suffix.lower() in image_exts]
        for img_p in raw_images:
            # Find label
            lbl_p = img_p.parent.parent / "labels" / f"{img_p.stem}.txt"
            if not lbl_p.exists():
                lbl_p = img_p.with_suffix(".txt")

            category = "background"
            if lbl_p.exists():
                with open(lbl_p, "r", encoding="utf-8") as f:
                    content = f.read().strip()
                    if content:
                        classes = [line.split()[0] for line in content.splitlines() if line.strip()]
                        if "0" in classes and "1" in classes:
                            category = "both"
                        elif "0" in classes:
                            category = "fire"
                        elif "1" in classes:
                            category = "smoke"

            samples.append({
                "source": "dfire",
                "image_path": img_p,
                "label_path": lbl_p if lbl_p.exists() else None,
                "category": category,
                "filename": f"dfire_{img_p.stem}{img_p.suffix}"
            })

    # 2. Hard Negatives
    if HARD_NEG_DIR.exists():
        print(f"Scanning Hard Negatives directory: {HARD_NEG_DIR}")
        for cat_dir in HARD_NEG_DIR.iterdir():
            if cat_dir.is_dir():
                for img_p in cat_dir.glob("*.*"):
                    if img_p.suffix.lower() in image_exts:
                        lbl_p = img_p.with_suffix(".txt")
                        samples.append({
                            "source": f"hard_neg_{cat_dir.name}",
                            "image_path": img_p,
                            "label_path": lbl_p if lbl_p.exists() else None,
                            "category": "hard_negative",
                            "filename": f"hneg_{cat_dir.name}_{img_p.stem}{img_p.suffix}"
                        })

    # 3. Custom User Data
    custom_img_dir = CUSTOM_DIR / "images"
    custom_lbl_dir = CUSTOM_DIR / "labels"
    if custom_img_dir.exists():
        for img_p in custom_img_dir.glob("*.*"):
            if img_p.suffix.lower() in image_exts:
                lbl_p = custom_lbl_dir / f"{img_p.stem}.txt"
                samples.append({
                    "source": "custom",
                    "image_path": img_p,
                    "label_path": lbl_p if lbl_p.exists() else None,
                    "category": "custom",
                    "filename": f"custom_{img_p.stem}{img_p.suffix}"
                })

    return samples


def split_and_copy(samples: list):
    random.seed(RANDOM_SEED)

    for split in ["train", "val", "test"]:
        img_target = PREPARED_DIR / "images" / split
        lbl_target = PREPARED_DIR / "labels" / split
        img_target.mkdir(parents=True, exist_ok=True)
        lbl_target.mkdir(parents=True, exist_ok=True)

    grouped = defaultdict(list)
    for s in samples:
        grouped[s["category"]].append(s)

    split_counts = defaultdict(lambda: defaultdict(int))

    print(f"\nDistributing {len(samples)} samples across train/val/test splits...")
    for category, cat_samples in grouped.items():
        random.shuffle(cat_samples)
        n = len(cat_samples)
        n_train = int(n * SPLIT_RATIOS["train"])
        n_val = int(n * SPLIT_RATIOS["val"])
        
        train_set = cat_samples[:n_train]
        val_set = cat_samples[n_train:n_train + n_val]
        test_set = cat_samples[n_train + n_val:]

        for split, subset in [("train", train_set), ("val", val_set), ("test", test_set)]:
            for item in tqdm(subset, desc=f"  Copying {split} ({category})", leave=False):
                img_dst = PREPARED_DIR / "images" / split / item["filename"]
                lbl_dst = PREPARED_DIR / "labels" / split / f"{Path(item['filename']).stem}.txt"

                shutil.copy2(item["image_path"], img_dst)

                if item["label_path"] and item["label_path"].exists():
                    shutil.copy2(item["label_path"], lbl_dst)
                else:
                    with open(lbl_dst, "w", encoding="utf-8") as f:
                        f.write("")

                split_counts[split][category] += 1

    return split_counts


def write_yolo_yaml():
    CONFIG_DIR.mkdir(parents=True, exist_ok=True)
    yaml_path = CONFIG_DIR / "wildfire.yaml"

    config_data = {
        "path": str(PREPARED_DIR).replace("\\", "/"),
        "train": "images/train",
        "val": "images/val",
        "test": "images/test",
        "names": {
            0: "fire",
            1: "smoke"
        }
    }

    with open(yaml_path, "w", encoding="utf-8") as f:
        yaml.dump(config_data, f, default_flow_style=False, sort_keys=False)

    print(f"\nYOLO configuration generated at: {yaml_path}")
    return yaml_path


def main():
    print("=" * 60)
    print("Dataset Assembly & Pipeline Preparation")
    print("=" * 60)

    samples = collect_samples()
    if not samples:
        print("ERROR: No samples found.")
        return

    print(f"Total collected samples: {len(samples)}")
    split_counts = split_and_copy(samples)
    write_yolo_yaml()

    print("\n" + "=" * 60)
    print("PREPARED DATASET DISTRIBUTION")
    print("=" * 60)

    all_categories = sorted(list({cat for sp in split_counts.values() for cat in sp.keys()}))
    headers = ["Split"] + [c.capitalize() for c in all_categories] + ["Total"]
    rows = []

    for split in ["train", "val", "test"]:
        row = [split.upper()]
        tot = 0
        for cat in all_categories:
            cnt = split_counts[split].get(cat, 0)
            row.append(cnt)
            tot += cnt
        row.append(tot)
        rows.append(row)

    print(tabulate(rows, headers=headers, tablefmt="grid"))
    print("\nDataset ready for YOLO11 training!")
    print("=" * 60)


if __name__ == "__main__":
    main()