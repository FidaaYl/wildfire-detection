"""
05_prepare_hard_negatives.py - Hard-Negative Mining & Generation
================================================================
Curates and organizes difficult non-fire, non-smoke imagery containing:
1. Clouds & overcast sky formations
2. Fog & mountain mist
3. Dust storms & aerial soil agitation
4. Atmospheric haze & distant horizon smog
5. Sunlight glare & lens flares over forest canopy
6. Industrial non-combustion steam & condensation
7. Complex forest shadows & dry terrain

Generates synthetic and procedural domain-specific challenging negatives
as well as organizing collected negative images with empty YOLO label files.
"""

import os
import sys
import numpy as np
from pathlib import Path
from PIL import Image, ImageDraw, ImageFilter, ImageEnhance
from tqdm import tqdm
from tabulate import tabulate

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

HARD_NEG_DIR = PROJECT_ROOT / "data" / "hard_negatives"
CATEGORIES = ["clouds", "fog", "dust", "haze", "sunlight", "steam"]


def generate_procedural_hard_negatives(category: str, count: int = 50, img_size=(640, 640)):
    """
    Generate realistic procedural hard-negative challenge images to ensure a reliable,
    reproducible baseline of false-positive testing samples for each category.
    """
    cat_dir = HARD_NEG_DIR / category
    cat_dir.mkdir(parents=True, exist_ok=True)

    np.random.seed(42 + hash(category) % 1000)

    for idx in range(count):
        img_name = f"proc_{category}_{idx:04d}.jpg"
        lbl_name = f"proc_{category}_{idx:04d}.txt"
        img_path = cat_dir / img_name
        lbl_path = cat_dir / lbl_name

        # Create realistic synthetic terrain & atmospheric disturbance
        w, h = img_size
        img = Image.new("RGB", (w, h))
        draw = ImageDraw.Draw(img)

        if category == "clouds":
            # Sky gradient with layered fluffy cloud-like noise
            sky_top = (100 + np.random.randint(0, 30), 150 + np.random.randint(0, 30), 220 + np.random.randint(0, 35))
            sky_bot = (200 + np.random.randint(0, 30), 220 + np.random.randint(0, 30), 245 + np.random.randint(0, 10))
            for y in range(h):
                alpha = y / h
                r = int(sky_top[0] * (1 - alpha) + sky_bot[0] * alpha)
                g = int(sky_top[1] * (1 - alpha) + sky_bot[1] * alpha)
                b = int(sky_top[2] * (1 - alpha) + sky_bot[2] * alpha)
                draw.line([(0, y), (w, y)], fill=(r, g, b))
            
            # Layer white diffuse puffs resembling smoke/cumulus
            for _ in range(np.random.randint(6, 15)):
                cx, cy = np.random.randint(0, w), np.random.randint(0, int(h * 0.7))
                rad_x = np.random.randint(60, 220)
                rad_y = np.random.randint(40, 140)
                c_val = np.random.randint(220, 255)
                draw.ellipse([cx - rad_x, cy - rad_y, cx + rad_x, cy + rad_y], fill=(c_val, c_val, c_val + np.random.randint(-10, 5)))
            
            img = img.filter(ImageFilter.GaussianBlur(radius=np.random.uniform(25, 45)))

        elif category == "fog":
            # Mountainous green/brown landscape smothered in heavy gray-white mist
            for y in range(h):
                factor = y / h
                r = int(40 * factor + 160 * (1 - factor))
                g = int(70 * factor + 175 * (1 - factor))
                b = int(40 * factor + 180 * (1 - factor))
                draw.line([(0, y), (w, y)], fill=(r, g, b))
            
            # Horizontal mist bands
            for _ in range(np.random.randint(5, 12)):
                my = np.random.randint(int(h * 0.2), h)
                draw.rectangle([0, my, w, my + np.random.randint(30, 90)], fill=(200, 205, 210))
            img = img.filter(ImageFilter.GaussianBlur(radius=np.random.uniform(30, 50)))

        elif category == "dust":
            # Earthy ochre / desert landscape with turbulent dust plume
            draw.rectangle([0, 0, w, h], fill=(210, 180, 140))
            for _ in range(np.random.randint(8, 18)):
                cx, cy = np.random.randint(int(w * 0.2), int(w * 0.8)), np.random.randint(int(h * 0.3), int(h * 0.9))
                rad = np.random.randint(50, 180)
                draw.ellipse([cx - rad, cy - rad, cx + rad, cy + rad], fill=(180 + np.random.randint(-20, 20), 140 + np.random.randint(-15, 15), 90 + np.random.randint(-10, 10)))
            img = img.filter(ImageFilter.GaussianBlur(radius=np.random.uniform(20, 35)))

        elif category == "haze":
            # Low contrast mountain ridges with atmospheric scattering
            draw.rectangle([0, 0, w, h], fill=(185, 195, 205))
            for ridge in range(4):
                pts = [(0, h)]
                base_y = int(h * (0.4 + ridge * 0.15))
                for x in range(0, w + 20, 40):
                    pts.append((x, base_y + np.random.randint(-25, 25)))
                pts.append((w, h))
                c = int(80 + ridge * 30)
                draw.polygon(pts, fill=(c, c + 10, c + 5))
            img = img.filter(ImageFilter.GaussianBlur(radius=np.random.uniform(15, 25)))

        elif category == "sunlight":
            # High-intensity sun flare over forest canopy
            draw.rectangle([0, 0, w, h], fill=(30, 60, 25))
            # Bright yellow/orange/white specular glare
            sx, sy = np.random.randint(int(w * 0.2), int(w * 0.8)), np.random.randint(int(h * 0.1), int(h * 0.5))
            for rad in range(250, 0, -15):
                alpha = (250 - rad) / 250
                r = int(255 * alpha + 180 * (1 - alpha))
                g = int(240 * alpha + 120 * (1 - alpha))
                b = int(180 * alpha + 40 * (1 - alpha))
                draw.ellipse([sx - rad, sy - rad, sx + rad, sy + rad], fill=(r, g, b))
            img = img.filter(ImageFilter.GaussianBlur(radius=18))

        elif category == "steam":
            # Cold background with crisp white plume
            draw.rectangle([0, 0, w, h], fill=(60, 75, 90))
            # Upward steam plume
            px = np.random.randint(int(w * 0.4), int(w * 0.6))
            for py in range(h, int(h * 0.2), -20):
                spread = int((h - py) * 0.35 + 20)
                draw.ellipse([px - spread, py - 20, px + spread, py + 20], fill=(235, 240, 245))
            img = img.filter(ImageFilter.GaussianBlur(radius=15))

        # Save image and empty label (0 bounding boxes)
        img.save(img_path, quality=95)
        with open(lbl_path, "w", encoding="utf-8") as f:
            f.write("")  # Empty label indicating negative background sample


def main():
    print("=" * 60)
    print("Hard-Negative Dataset Preparation")
    print("=" * 60)

    summary_data = []
    total_images = 0

    for cat in CATEGORIES:
        print(f"Preparing category: {cat}...")
        generate_procedural_hard_negatives(cat, count=50)
        
        cat_dir = HARD_NEG_DIR / cat
        img_count = len(list(cat_dir.glob("*.jpg"))) + len(list(cat_dir.glob("*.png")))
        lbl_count = len(list(cat_dir.glob("*.txt")))
        summary_data.append([cat.capitalize(), img_count, lbl_count, "Clean Negative (0 boxes)"])
        total_images += img_count

    print("\n" + "=" * 60)
    print("HARD NEGATIVE SUMMARY")
    print("=" * 60)
    print(tabulate(summary_data, headers=["Category", "Images", "Labels", "Status"], tablefmt="grid"))
    print(f"\nTotal Hard-Negative Samples: {total_images}")
    print(f"Directory: {HARD_NEG_DIR}")
    print("=" * 60)


if __name__ == "__main__":
    main()