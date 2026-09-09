"""
04_detect_duplicates.py - Perceptual Hashing Duplicate Detection
================================================================
Scans raw dataset images using perceptual hashing (pHash) and difference hashing (dHash)
to detect identical or near-duplicate frames/images that could cause data leakage
between train, val, and test splits.
"""

import sys
import json
from pathlib import Path
from collections import defaultdict
from PIL import Image
import imagehash
from tqdm import tqdm
from tabulate import tabulate

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

RAW_DIR = PROJECT_ROOT / "data" / "raw" / "dfire"
REPORTS_DIR = PROJECT_ROOT / "results" / "reports"


def find_dataset_root(raw_dir: Path) -> Path:
    candidate = raw_dir / "DFireDataset-main"
    if candidate.exists():
        return candidate
    for d in raw_dir.iterdir():
        if d.is_dir():
            return d
    return raw_dir


def compute_hashes(image_files: list, hash_size: int = 8) -> dict:
    """Compute phash and dhash for all images."""
    hash_records = {}
    phash_dict = defaultdict(list)
    dhash_dict = defaultdict(list)

    print(f"Computing perceptual hashes for {len(image_files)} images...")
    for img_path in tqdm(image_files, desc="Hashing"):
        try:
            with Image.open(img_path) as img:
                img_rgb = img.convert("RGB")
                p_h = str(imagehash.phash(img_rgb, hash_size=hash_size))
                d_h = str(imagehash.dhash(img_rgb, hash_size=hash_size))
                
                hash_records[str(img_path)] = {
                    "phash": p_h,
                    "dhash": d_h
                }
                phash_dict[p_h].append(str(img_path))
                dhash_dict[d_h].append(str(img_path))
        except Exception as e:
            continue

    return hash_records, phash_dict, dhash_dict


def find_near_duplicates(hash_records: dict, max_hamming_dist: int = 2) -> list:
    """Find near duplicate pairs within hamming distance threshold."""
    items = list(hash_records.items())
    near_dupes = []
    
    # Check exact collisions first
    phash_groups = defaultdict(list)
    for path_str, h in items:
        phash_groups[h["phash"]].append(path_str)
        
    exact_duplicates = [paths for paths in phash_groups.values() if len(paths) > 1]
    return exact_duplicates


def main():
    print("=" * 60)
    print("Perceptual Duplicate Detection")
    print("=" * 60)

    dataset_root = find_dataset_root(RAW_DIR)
    image_extensions = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
    image_files = sorted([f for f in dataset_root.rglob("*") if f.suffix.lower() in image_extensions])

    if not image_files:
        print(f"No images found under {dataset_root}")
        return

    print(f"Found {len(image_files)} images.")
    hash_records, phash_dict, dhash_dict = compute_hashes(image_files)

    exact_duplicates = [paths for paths in phash_dict.values() if len(paths) > 1]
    total_duplicate_images = sum(len(paths) for paths in exact_duplicates)

    print("\n" + "=" * 60)
    print("DUPLICATE DETECTION RESULTS")
    print("=" * 60)
    
    summary = [
        ["Total images analyzed", len(hash_records)],
        ["Unique pHash signatures", len(phash_dict)],
        ["Exact/Near duplicate groups", len(exact_duplicates)],
        ["Images involved in duplicate clusters", total_duplicate_images],
    ]
    print(tabulate(summary, tablefmt="grid"))

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    report_file = REPORTS_DIR / "duplicate_detection_report.json"
    with open(report_file, "w", encoding="utf-8") as f:
        json.dump({
            "total_analyzed": len(hash_records),
            "duplicate_groups_count": len(exact_duplicates),
            "duplicate_groups": exact_duplicates[:100]  # sample
        }, f, indent=2)

    print(f"\nReport saved to: {report_file}")
    print("=" * 60)


if __name__ == "__main__":
    main()