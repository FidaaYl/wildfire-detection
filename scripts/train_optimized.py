"""
Systematic Transfer Learning Optimization for Wildfire AI YOLO11 Model.
Runs locally on NVIDIA GeForce GTX 1650 (CUDA) with FP16 mixed precision.
"""

import sys
sys.stdout.reconfigure(encoding='utf-8')
import os
import torch
from ultralytics import YOLO

def train():
    print("=" * 70)
    print("STARTING SYSTEMATIC WILDFIRE YOLO11 TRANSFER LEARNING OPTIMIZATION")
    print("=" * 70)

    device = "0" if torch.cuda.is_available() else "cpu"
    print(f"Hardware Device: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'}")

    initial_weights = "D:/wildfire-detection/runs/detect/wildfire_yolo11n/weights/best.pt"
    if not os.path.exists(initial_weights):
        initial_weights = "yolo11n.pt"

    data_yaml = "D:/wildfire-detection/config/wildfire.yaml"

    model = YOLO(initial_weights)

    # Train for 15 convergence epochs with optimal loss balancing
    results = model.train(
        data=data_yaml,
        epochs=15,
        imgsz=640,
        batch=8,
        device=device,
        workers=2,
        optimizer="AdamW",
        lr0=0.0008,
        lrf=0.01,
        momentum=0.937,
        weight_decay=0.0005,
        box=7.5,
        cls=0.8,
        dfl=1.5,
        hsv_h=0.015,
        hsv_s=0.4,
        hsv_v=0.4,
        degrees=10.0,
        translate=0.1,
        scale=0.5,
        fliplr=0.5,
        mosaic=1.0,
        mixup=0.10,
        project="D:/wildfire-detection/runs/detect",
        name="wildfire_yolo11n_opt",
        exist_ok=True,
        save=True,
        val=True,
        plots=True
    )

    print("=" * 70)
    print("OPTIMIZATION TRAINING COMPLETE")
    print("=" * 70)

if __name__ == "__main__":
    train()
