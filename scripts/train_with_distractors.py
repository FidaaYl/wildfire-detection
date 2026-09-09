"""
Train YOLO11n-WF with Negative Background Distractor Images (Clouds, Fog, Canopy).
In official YOLO training, images with empty label files (.txt) teach the model
that background distractors contain NO fire and NO smoke, eliminating false positives.
"""

import os
import sys
import shutil
import cv2
from pathlib import Path
from ultralytics import YOLO
import torch

def prepare_distractors_and_train(
    distractor_dir=r"D:\Downloads\forest",
    dataset_yaml="D:/wildfire-detection/data/dataset.yaml",
    base_weights="D:/wildfire-detection/runs/detect/wildfire_yolo11n_master/weights/best.pt",
    epochs=15,
    imgsz=640,
    batch_size=16
):
    print("=" * 70)
    print("  WILDFIRE AI: NEGATIVE DISTRACTOR FINE-TUNING PIPELINE")
    print("=" * 70)

    device = 0 if torch.cuda.is_available() else "cpu"
    print(f"-> Compute Device: {torch.cuda.get_device_name(0) if device == 0 else 'CPU'}")

    # Destination directories
    train_img_dir = Path("D:/wildfire-detection/data/prepared/images/train")
    train_lbl_dir = Path("D:/wildfire-detection/data/prepared/labels/train")

    # Cloud & negative image names to ingest as negative background samples
    known_distractors = [
        "pexels-160660303-10802289.jpg",
        "pexels-cannontaler-15949350.jpg",
        "pexels-christian-palau-579567521-38521767.jpg",
        "pexels-hishamzayadneh-14723520.jpg",
        "pexels-jaysphotography-33122500.jpg",
        "pexels-jean-daniel-31737036.jpg",
        "pexels-juan-felipe-ramirez-312591454-28154326.jpg",
        "pexels-neslihan-97164342-16155635.jpg",
        "pexels-reanimatedmanx-14111238.jpg",
        "pexels-theenemyyt-17504015.jpg",
        "pexels-vantik93-39144687.jpg",
        "pexels-zlfdmr23-38828096.jpg",
        "green forest.jpg"
    ]

    print(f"\n[1/3] Ingesting {len(known_distractors)} clean background images as negative samples...")
    distractor_path = Path(distractor_dir)
    added_count = 0

    if distractor_path.exists():
        for i, fname in enumerate(known_distractors):
            src_file = distractor_path / fname
            if src_file.exists():
                stem = f"neg_distractor_{i:03d}"
                dst_img = train_img_dir / f"{stem}.jpg"
                dst_lbl = train_lbl_dir / f"{stem}.txt"

                # Read and save clean image
                img = cv2.imread(str(src_file))
                if img is not None:
                    cv2.imwrite(str(dst_img), img)
                    # Create empty label file (tells YOLO: ZERO OBJECTS HERE)
                    with open(dst_lbl, "w") as f:
                        pass
                    added_count += 1

        print(f" -> Successfully ingested {added_count} negative background samples into training set.")
    else:
        print(f" -> Distractor directory {distractor_dir} not found. Proceeding with existing dataset.")

    # 2. Load model
    print(f"\n[2/3] Loading YOLO11n-WF from: {base_weights}")
    model = YOLO(base_weights)

    # 3. Fine-tuning with negative samples
    print(f"\n[3/3] Starting Fine-Tuning for {epochs} epochs (Batch: {batch_size}, ImgSz: {imgsz})...")
    output_project = "D:/wildfire-detection/runs/detect"
    output_name = "wildfire_yolo11n_retrained"

    results = model.train(
        data=dataset_yaml,
        epochs=epochs,
        imgsz=imgsz,
        batch=batch_size,
        device=device,
        project=output_project,
        name=output_name,
        exist_ok=True,
        workers=2,
        patience=5,
        save=True,
        verbose=True
    )

    new_best = Path(output_project) / output_name / "weights" / "best.pt"
    if new_best.exists():
        print("\n" + "=" * 70)
        print("  RETRAINING COMPLETE: High-fidelity weights saved!")
        print(f"  New Best Model: {new_best}")
        print("=" * 70)

if __name__ == "__main__":
    prepare_distractors_and_train()
