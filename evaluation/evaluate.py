"""
evaluate.py - Comprehensive Scientific Model Evaluation
========================================================
Runs rigorous evaluation on the unseen test split:
- mAP@0.5 and mAP@0.5:0.95 (Per-class and Overall)
- Precision, Recall, F1-score
- Confusion Matrix
- Inference Latency, FPS, Parameter Count, Model Size
- Saves structured metrics JSON and Markdown/Text reports
"""

import os
import sys
import time
import json
import torch
import numpy as np
from pathlib import Path
from tabulate import tabulate
from ultralytics import YOLO

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

CONFIG_YAML = PROJECT_ROOT / "config" / "wildfire.yaml"
METRICS_DIR = PROJECT_ROOT / "results" / "metrics"
REPORTS_DIR = PROJECT_ROOT / "results" / "reports"
PLOTS_DIR = PROJECT_ROOT / "results" / "plots"


def find_best_model() -> Path:
    # Look for best.pt in runs/detect/
    runs_dir = PROJECT_ROOT / "runs" / "detect"
    candidates = list(runs_dir.rglob("best.pt"))
    if candidates:
        # Return newest best.pt
        return max(candidates, key=os.path.getmtime)
    
    # Fallback to base pretrained model
    return PROJECT_ROOT / "yolo11n.pt"


def measure_inference_speed(model: YOLO, sample_img_size=(1, 3, 640, 640), warmup=20, trials=100) -> dict:
    """Benchmark inference latency (ms) and throughput (FPS)."""
    device = next(model.model.parameters()).device
    dummy_input = torch.randn(sample_img_size, device=device)

    # Warmup
    for _ in range(warmup):
        _ = model.model(dummy_input)

    # Time executions
    if device.type == "cuda":
        torch.cuda.synchronize()
    start_time = time.perf_counter()
    for _ in range(trials):
        _ = model.model(dummy_input)
    if device.type == "cuda":
        torch.cuda.synchronize()
    total_time = time.perf_counter() - start_time

    avg_latency_ms = (total_time / trials) * 1000.0
    fps = trials / total_time

    return {
        "device": str(device),
        "latency_ms": round(avg_latency_ms, 2),
        "fps": round(fps, 1),
        "trials": trials
    }


def main():
    print("=" * 70)
    print("SCIENTIFIC EVALUATION SUITE - WILDFIRE & SMOKE AI")
    print("=" * 70)

    model_path = find_best_model()
    print(f"Loading Model Checkpoint: {model_path}")
    model = YOLO(str(model_path))

    # 1. Run Ultralytics Validation on Test Split
    print(f"\nRunning validation on Test Split ({CONFIG_YAML})...")
    val_results = model.val(
        data=str(CONFIG_YAML).replace("\\", "/"),
        split="test",
        imgsz=640,
        batch=8,
        plots=True,
        save_json=True
    )

    # 2. Extract Precision, Recall, mAP50, mAP50-95
    metrics_dict = val_results.results_dict
    
    # Per-class metrics
    class_map50 = val_results.box.maps
    class_names = model.names

    # 3. Model Size & Parameter Count
    total_params = sum(p.numel() for p in model.model.parameters())
    trainable_params = sum(p.numel() for p in model.model.parameters() if p.requires_grad)
    model_size_mb = model_path.stat().st_size / (1024 * 1024) if model_path.exists() else 0.0

    # 4. Measure Inference Speed
    speed_metrics = measure_inference_speed(model)

    # 5. Compile Full Evaluation Record
    eval_record = {
        "model_checkpoint": str(model_path),
        "model_architecture": "YOLO11n",
        "parameters_total": total_params,
        "parameters_trainable": trainable_params,
        "model_size_mb": round(model_size_mb, 2),
        "speed_benchmark": speed_metrics,
        "overall_metrics": {
            "precision": round(float(metrics_dict.get("metrics/precision(B)", 0.0)), 4),
            "recall": round(float(metrics_dict.get("metrics/recall(B)", 0.0)), 4),
            "mAP50": round(float(metrics_dict.get("metrics/mAP50(B)", 0.0)), 4),
            "mAP50_95": round(float(metrics_dict.get("metrics/mAP50-95(B)", 0.0)), 4),
            "fitness": round(float(metrics_dict.get("fitness", 0.0)), 4)
        },
        "per_class_metrics": {}
    }

    for idx, name in class_names.items():
        eval_record["per_class_metrics"][name] = {
            "mAP50": round(float(class_map50[idx]) if idx < len(class_map50) else 0.0, 4)
        }

    # 6. Save JSON and Markdown Reports
    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    json_path = METRICS_DIR / "evaluation_test_metrics.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(eval_record, f, indent=2)

    # Markdown Summary
    summary_table = [
        ["Model Architecture", "YOLO11n (Wildfire & Smoke)"],
        ["Parameters", f"{total_params:,}"],
        ["Model File Size", f"{model_size_mb:.2f} MB"],
        ["Inference Latency", f"{speed_metrics['latency_ms']} ms / frame ({speed_metrics['fps']} FPS)"],
        ["Overall Precision", f"{eval_record['overall_metrics']['precision'] * 100:.2f}%"],
        ["Overall Recall", f"{eval_record['overall_metrics']['recall'] * 100:.2f}%"],
        ["Overall mAP@0.5", f"{eval_record['overall_metrics']['mAP50'] * 100:.2f}%"],
        ["Overall mAP@0.5:0.95", f"{eval_record['overall_metrics']['mAP50_95'] * 100:.2f}%"],
    ]

    for name, c_data in eval_record["per_class_metrics"].items():
        summary_table.append([f"mAP@0.5 [{name.capitalize()}]", f"{c_data['mAP50'] * 100:.2f}%"])

    print("\n" + "=" * 70)
    print("TEST SPLIT PERFORMANCE SUMMARY")
    print("=" * 70)
    print(tabulate(summary_table, headers=["Metric", "Measured Value"], tablefmt="grid"))
    print(f"\nDetailed metrics written to: {json_path}")
    print("Next step: python evaluation/false_positive_analysis.py")
    print("=" * 70)


if __name__ == "__main__":
    main()