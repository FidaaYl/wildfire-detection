import sys
sys.stdout.reconfigure(encoding='utf-8')
import os
import shutil
import torch

# 1. Strictly redirect all system temp and cache directories to D: drive
os.environ["TEMP"] = "D:/wildfire-detection/.temp"
os.environ["TMP"] = "D:/wildfire-detection/.temp"
os.environ["TORCH_HOME"] = "D:/wildfire-detection/.cache/torch"
os.makedirs("D:/wildfire-detection/.temp", exist_ok=True)
os.makedirs("D:/wildfire-detection/.cache/torch", exist_ok=True)

from ultralytics import YOLO

def run_master_training():
    print("=" * 70)
    print("STARTING ZERO-C-IMPACT MASTER TRAINING ON LOCAL GPU")
    print("=" * 70)

    device = "0" if torch.cuda.is_available() else "cpu"
    print(f"Device: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'}")
    
    total_c, used_c, free_c = shutil.disk_usage("C:/")
    print(f"Initial C: Free Space: {free_c / (1024**3):.2f} GB (Protected)")

    initial_weights = "D:/wildfire-detection/runs/detect/wildfire_yolo11n/weights/best.pt"
    if not os.path.exists(initial_weights):
        initial_weights = "yolo11n.pt"

    data_yaml = "D:/wildfire-detection/config/wildfire.yaml"

    model = YOLO(initial_weights)

    # Master Training with ZERO C: drive swap memory impact
    model.train(
        data=data_yaml,
        epochs=12,
        imgsz=640,
        batch=8,
        device=device,
        workers=0,          # Zero multiprocessing swap overhead on C:
        cache=False,        # Direct D: disk streaming
        optimizer="AdamW",
        lr0=0.0008,
        lrf=0.01,
        momentum=0.937,
        weight_decay=0.0005,
        box=7.5,
        cls=0.85,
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
        name="wildfire_yolo11n_master",
        exist_ok=True,
        save=True,
        val=True,
        plots=True
    )

    print("=" * 70)
    print("MASTER TRAINING COMPLETED SUCCESSFULLY ON D: DRIVE")
    print("=" * 70)

if __name__ == "__main__":
    run_master_training()
