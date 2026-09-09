"""
01_download_dataset.py - Download D-Fire Wildfire & Smoke Dataset
==================================================================
Downloads the standard D-Fire dataset with ~21,527 images and ~26,557 annotations
for early wildfire and smoke detection in YOLO format.
All cache and dataset directories are strictly placed on D:\.
"""

import os
import sys
import shutil
from pathlib import Path

# Explicitly force all cache directories to D:\
PROJECT_ROOT = Path(__file__).resolve().parent.parent
CACHE_DIR = PROJECT_ROOT / "data" / "cache"
CACHE_DIR.mkdir(parents=True, exist_ok=True)

os.environ["KAGGLEHUB_CACHE"] = str(CACHE_DIR).replace("\\", "/")
os.environ["TMPDIR"] = str(CACHE_DIR).replace("\\", "/")
os.environ["TEMP"] = str(CACHE_DIR).replace("\\", "/")
os.environ["TMP"] = str(CACHE_DIR).replace("\\", "/")

sys.path.insert(0, str(PROJECT_ROOT))

RAW_DIR = PROJECT_ROOT / "data" / "raw" / "dfire"


def main():
    print("=" * 60)
    print("D-Fire Dataset Ingestion Pipeline")
    print("=" * 60)
    print(f"Target directory: {RAW_DIR}")
    print(f"Cache directory:  {CACHE_DIR}")

    RAW_DIR.mkdir(parents=True, exist_ok=True)

    # Check if files already present
    image_exts = {".jpg", ".jpeg", ".png", ".bmp"}
    existing = [f for f in RAW_DIR.rglob("*") if f.suffix.lower() in image_exts]
    if len(existing) > 1000:
        print(f"Dataset already present in {RAW_DIR} ({len(existing)} images found).")
        return

    print("\nFetching dataset via kagglehub ('sayedgamal99/smoke-fire-detection-yolo')...")
    import kagglehub
    download_dir = kagglehub.dataset_download("sayedgamal99/smoke-fire-detection-yolo")
    print(f"Dataset retrieved at: {download_dir}")

    download_path = Path(download_dir)
    print(f"\nLinking / moving dataset to {RAW_DIR}...")
    
    # Check what was extracted
    for item in download_path.iterdir():
        dest = RAW_DIR / item.name
        if item.is_dir():
            if dest.exists():
                shutil.rmtree(dest)
            print(f"  Copying {item.name}/...")
            shutil.copytree(item, dest)
        else:
            print(f"  Copying {item.name}...")
            shutil.copy2(item, dest)

    total_images = len([f for f in RAW_DIR.rglob("*") if f.suffix.lower() in image_exts])
    total_labels = len(list(RAW_DIR.rglob("*.txt")))

    print("\n" + "=" * 60)
    print("DOWNLOAD & INGESTION COMPLETE")
    print("=" * 60)
    print(f"Raw Images Found: {total_images}")
    print(f"Raw Labels Found: {total_labels}")
    print(f"Target Path: {RAW_DIR}")
    print("Next step: python scripts/02_inspect_dataset.py")
    print("=" * 60)


if __name__ == "__main__":
    main()