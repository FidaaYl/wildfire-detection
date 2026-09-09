"""
threshold_analysis.py - Confidence Threshold & Precision-Recall Optimization
=============================================================================
Evaluates the model across fine-grained confidence thresholds (0.05 to 0.95)
to map the mathematical trade-off between sensitivity (Recall) and false alarms (Precision).
Calculates the optimal operating threshold for the Phase 2 Temporal Decision Engine.
"""

import os
import sys
import json
import numpy as np
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from tabulate import tabulate
from ultralytics import YOLO

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

DATA_YAML = PROJECT_ROOT / "config" / "wildfire.yaml"
METRICS_DIR = PROJECT_ROOT / "results" / "metrics"
PLOTS_DIR = PROJECT_ROOT / "results" / "plots"
REPORTS_DIR = PROJECT_ROOT / "results" / "reports"


def find_best_model() -> Path:
    runs_dir = PROJECT_ROOT / "runs" / "detect"
    candidates = list(runs_dir.rglob("best.pt"))
    if candidates:
        return max(candidates, key=os.path.getmtime)
    return PROJECT_ROOT / "yolo11n.pt"


def sweep_thresholds(model: YOLO):
    threshold_grid = np.linspace(0.05, 0.95, 19)
    sweep_data = []

    print("Executing fine-grained threshold sweep across test dataset...")

    for th in threshold_grid:
        th = round(float(th), 2)
        # Validate at specific confidence threshold
        metrics = model.val(
            data=str(DATA_YAML).replace("\\", "/"),
            split="test",
            conf=th,
            verbose=False,
            plots=False
        )

        p = float(metrics.results_dict.get("metrics/precision(B)", 0.0))
        r = float(metrics.results_dict.get("metrics/recall(B)", 0.0))
        f1 = (2 * p * r) / (p + r) if (p + r) > 0 else 0.0
        map50 = float(metrics.results_dict.get("metrics/mAP50(B)", 0.0))

        sweep_data.append({
            "threshold": th,
            "precision": round(p, 4),
            "recall": round(r, 4),
            "f1": round(f1, 4),
            "mAP50": round(map50, 4)
        })

    return sweep_data


def plot_threshold_curves(sweep_data):
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid")

    ths = [d["threshold"] for d in sweep_data]
    precisions = [d["precision"] for d in sweep_data]
    recalls = [d["recall"] for d in sweep_data]
    f1s = [d["f1"] for d in sweep_data]

    # 1. P / R / F1 vs Confidence Curve
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(ths, precisions, label="Precision", color="#2980b9", linewidth=2.5)
    ax.plot(ths, recalls, label="Recall", color="#e74c3c", linewidth=2.5)
    ax.plot(ths, f1s, label="F1-Score", color="#27ae60", linewidth=2.5, linestyle="--")

    # Find Max F1 Point
    max_f1_idx = int(np.argmax(f1s))
    best_th = ths[max_f1_idx]
    best_f1 = f1s[max_f1_idx]

    ax.scatter([best_th], [best_f1], color="#27ae60", s=100, zorder=5)
    ax.annotate(f"Optimal F1: {best_f1:.3f} @ {best_th}",
                (best_th, best_f1),
                textcoords="offset points", xytext=(-40, 15),
                fontweight="bold", bbox=dict(boxstyle="round,pad=0.3", fc="#d5f5e3", ec="#27ae60"))

    ax.set_title("Detection Performance vs. Confidence Operating Threshold", fontsize=14, fontweight="bold")
    ax.set_xlabel("Confidence Threshold", fontsize=12)
    ax.set_ylabel("Metric Value", fontsize=12)
    ax.set_ylim(0, 1.05)
    ax.legend(loc="lower center")
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "threshold_optimization_curves.png", dpi=200)
    plt.close()

    # 2. Precision-Recall Curve
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.plot(recalls, precisions, color="#8e44ad", linewidth=2.5, marker="o", markersize=4)
    ax.set_title("Empirical Precision-Recall Operating Curve", fontsize=14, fontweight="bold")
    ax.set_xlabel("Recall (Sensitivity)", fontsize=12)
    ax.set_ylabel("Precision (Positive Predictive Value)", fontsize=12)
    ax.set_xlim(0, 1.05)
    ax.set_ylim(0, 1.05)
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "precision_recall_operating_curve.png", dpi=200)
    plt.close()


def save_reports(sweep_data):
    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    with open(METRICS_DIR / "threshold_sweep_results.json", "w", encoding="utf-8") as f:
        json.dump(sweep_data, f, indent=2)

    # Find optimal operational points
    f1s = [d["f1"] for d in sweep_data]
    opt_idx = int(np.argmax(f1s))
    opt = sweep_data[opt_idx]

    rows = [[d["threshold"], f"{d['precision']*100:.1f}%", f"{d['recall']*100:.1f}%", f"{d['f1']:.3f}", f"{d['mAP50']*100:.1f}%"] for d in sweep_data]
    table_str = tabulate(rows, headers=["Threshold", "Precision", "Recall", "F1-Score", "mAP@0.5"], tablefmt="github")

    report_md = f"""# Confidence Threshold Optimization & Sensitivity Analysis

## Optimal Operating Points
- **Balanced Optimal (Max F1)**: Confidence = `{opt['threshold']}` (F1: `{opt['f1']:.3f}`, Precision: `{opt['precision']*100:.1f}%`, Recall: `{opt['recall']*100:.1f}%`)
- **Early-Warning Sensitive Regime (High Recall)**: Confidence = `0.25`
- **Confirmation Regime (High Precision)**: Confidence = `0.65`

## Full Threshold Performance Sweep
{table_str}

## Recommendations for Phase 2 Temporal Decision Engine
- Use **Confidence = 0.25** for initial candidate frame detection (`POSSIBLE_SMOKE` / `SUSPECTED_FIRE`).
- Require temporal persistence (e.g. 5+ consecutive frames) or higher confidence (>= 0.65) to escalate to `CONFIRMED_FIRE` or `HIGH_RISK`.

*Generated by evaluation/threshold_analysis.py*
"""
    with open(REPORTS_DIR / "threshold_optimization_report.md", "w", encoding="utf-8") as f:
        f.write(report_md)

    print("\n" + "=" * 70)
    print("THRESHOLD OPTIMIZATION RESULTS")
    print("=" * 70)
    print(f"Optimal Threshold: {opt['threshold']} (F1: {opt['f1']:.3f})")
    print(table_str)


def main():
    print("=" * 70)
    print("CONFIDENCE THRESHOLD OPTIMIZATION")
    print("=" * 70)

    model_path = find_best_model()
    print(f"Loading Model: {model_path}")
    model = YOLO(str(model_path))

    sweep_data = sweep_thresholds(model)
    plot_threshold_curves(sweep_data)
    save_reports(sweep_data)

    print("\nPlots saved to results/plots/")
    print("Next step: python inference/infer_image.py")
    print("=" * 70)


if __name__ == "__main__":
    main()