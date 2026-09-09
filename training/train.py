"""
train.py - YOLO11n Model Training & Fine-Tuning Pipeline
=========================================================
Trains and fine-tunes YOLO11n for early smoke and fire object detection
with reproducible configuration, checkpointing, and validation.
"""

import sys
import yaml
import torch
from pathlib import Path
from ultralytics import YOLO
from tabulate import tabulate

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

CONFIG_FILE = PROJECT_ROOT / "config" / "train_config.yaml"
DATA_YAML = PROJECT_ROOT / "config" / "wildfire.yaml"


def load_config(config_path: Path) -> dict:
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def main():
    print("=" * 70)
    print("WILDFIRE & SMOKE AI LABORATORY - MODEL TRAINING")
    print("=" * 70)

    # 1. Verify Dataset
    if not DATA_YAML.exists():
        print(f"ERROR: Dataset config not found at {DATA_YAML}")
        print("Please run scripts/06_assemble_dataset.py before training.")
        return

    # 2. Load Hyperparameters
    cfg = load_config(CONFIG_FILE)
    print(f"Loaded configuration from: {CONFIG_FILE}")

    # Check CUDA Availability
    cuda_avail = torch.cuda.is_available()
    device = "0" if cuda_avail else "cpu"
    print(f"Device: {device} (CUDA Available: {cuda_avail})")
    if cuda_avail:
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        print(f"VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.2f} GB")

    cfg["device"] = device
    cfg["data"] = str(DATA_YAML).replace("\\", "/")

    # 3. Instantiate Model
    model_name = cfg.get("model", "yolo11n.pt")
    print(f"\nInitializing base architecture: {model_name}")
    model = YOLO(model_name)

    # 4. Train Model
    print("\nStarting model training...")
    print(f"Epochs: {cfg.get('epochs', 50)} | Batch Size: {cfg.get('batch', 8)} | ImgSize: {cfg.get('imgsz', 640)}")
    print("-" * 70)

    train_results = model.train(
        data=cfg["data"],
        epochs=cfg.get("epochs", 50),
        imgsz=cfg.get("imgsz", 640),
        batch=cfg.get("batch", 8),
        patience=cfg.get("patience", 15),
        save_period=cfg.get("save_period", 10),
        device=cfg["device"],
        optimizer=cfg.get("optimizer", "AdamW"),
        lr0=cfg.get("lr0", 0.001),
        lrf=cfg.get("lrf", 0.01),
        weight_decay=cfg.get("weight_decay", 0.0005),
        hsv_h=cfg.get("hsv_h", 0.015),
        hsv_s=cfg.get("hsv_s", 0.5),
        hsv_v=cfg.get("hsv_v", 0.4),
        degrees=cfg.get("degrees", 10.0),
        translate=cfg.get("translate", 0.1),
        scale=cfg.get("scale", 0.5),
        fliplr=cfg.get("fliplr", 0.5),
        flipud=cfg.get("flipud", 0.0),
        mosaic=cfg.get("mosaic", 1.0),
        mixup=cfg.get("mixup", 0.15),
        project=str(PROJECT_ROOT / "runs" / "detect").replace("\\", "/"),
        name=cfg.get("name", "wildfire_yolo11n"),
        exist_ok=True,
        plots=True
    )

    # 5. Summary & Best Checkpoint
    save_dir = Path(train_results.save_dir)
    best_pt = save_dir / "weights" / "best.pt"
    print("\n" + "=" * 70)
    print("TRAINING COMPLETED")
    print("=" * 70)
    print(f"Training Artifacts Directory: {save_dir}")
    print(f"Optimal Checkpoint: {best_pt}")
    print("Next step: python evaluation/evaluate.py")
    print("=" * 70)


if __name__ == "__main__":
    main()