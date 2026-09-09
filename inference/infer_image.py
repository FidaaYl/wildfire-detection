"""
infer_image.py - Image Inference & Structured Event Generation
================================================================
Runs early wildfire and smoke detection on single or batch images.
- Overlays bounding boxes and confidence badges
- Emits structured FrameDetectionEvent JSON objects
- Saves annotated visuals to results/predictions/
"""

import os
import sys
import time
import argparse
from pathlib import Path
import cv2
import numpy as np
from tabulate import tabulate
from ultralytics import YOLO

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from inference.detection_schema import create_detection_event

PRED_DIR = PROJECT_ROOT / "results" / "predictions"

COLORS = {
    0: (0, 69, 255),    # Fire: Vibrant Red-Orange (BGR)
    1: (180, 180, 180)  # Smoke: Cool Silver-Gray (BGR)
}


def find_best_model() -> Path:
    runs_dir = PROJECT_ROOT / "runs" / "detect"
    candidates = list(runs_dir.rglob("best.pt"))
    if candidates:
        return max(candidates, key=os.path.getmtime)
    return PROJECT_ROOT / "yolo11n.pt"


def draw_detection_hud(img: np.ndarray, event) -> np.ndarray:
    """Draw clean bounding boxes and status HUD on the image."""
    canvas = img.copy()
    h, w = canvas.shape[:2]

    # Draw detections
    for det in event.detections:
        bbox = det.bbox
        x1, y1, x2, y2 = int(bbox.x1), int(bbox.y1), int(bbox.x2), int(bbox.y2)
        color = COLORS.get(det.class_id, (0, 255, 0))

        # Bounding box
        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 2)

        # Label badge
        label = f"{det.class_name.upper()} {det.confidence*100:.1f}%"
        font = cv2.FONT_HERSHEY_SIMPLEX
        scale = 0.55
        thickness = 1
        (lw, lh), baseline = cv2.getTextSize(label, font, scale, thickness)
        
        # Badge background
        cv2.rectangle(canvas, (x1, max(0, y1 - lh - 8)), (x1 + lw + 6, max(lh + 8, y1)), color, -1)
        # Text
        cv2.putText(canvas, label, (x1 + 3, max(lh + 2, y1 - 4)), font, scale, (255, 255, 255), thickness, cv2.LINE_AA)

    # Top Status Bar
    status_color = (0, 0, 255) if event.has_fire else ((0, 165, 255) if event.has_smoke else (0, 200, 0))
    status_text = "ALERT: FIRE DETECTED" if event.has_fire else ("WARNING: SMOKE DETECTED" if event.has_smoke else "NORMAL: NO THREAT")

    # Header banner
    cv2.rectangle(canvas, (0, 0), (w, 32), (20, 20, 20), -1)
    cv2.putText(canvas, f"[AI MONITOR] {status_text} | Conf: {event.max_confidence*100:.1f}% | Latency: {event.inference_time_ms:.1f}ms",
                (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, status_color, 2, cv2.LINE_AA)

    return canvas


def process_image(model: YOLO, img_path: Path, conf_threshold: float = 0.25) -> dict:
    img = cv2.imread(str(img_path))
    if img is None:
        print(f"ERROR: Unable to load image {img_path}")
        return None

    h, w = img.shape[:2]
    
    t0 = time.perf_counter()
    preds = model(str(img_path), conf=conf_threshold, verbose=False)[0]
    inference_ms = (time.perf_counter() - t0) * 1000.0

    event = create_detection_event(
        source_name=img_path.name,
        frame_index=0,
        image_width=w,
        image_height=h,
        inference_time_ms=inference_ms,
        raw_boxes=preds.boxes,
        source_type="image"
    )

    annotated = draw_detection_hud(img, event)

    PRED_DIR.mkdir(parents=True, exist_ok=True)
    out_img_path = PRED_DIR / f"annotated_{img_path.name}"
    cv2.imwrite(str(out_img_path), annotated)

    out_json_path = PRED_DIR / f"event_{img_path.stem}.json"
    with open(out_json_path, "w", encoding="utf-8") as f:
        f.write(event.to_json())

    return {
        "event": event,
        "annotated_path": out_img_path,
        "json_path": out_json_path
    }


def main():
    parser = argparse.ArgumentParser(description="Wildfire Image Inference")
    parser.add_argument("--source", type=str, default="", help="Path to input image or directory")
    parser.add_argument("--conf", type=float, default=0.25, help="Confidence threshold")
    parser.add_argument("--model", type=str, default="", help="Path to weights file")
    args = parser.parse_args()

    model_path = Path(args.model) if args.model else find_best_model()
    print(f"Loading Model: {model_path}")
    model = YOLO(str(model_path))

    # Determine input sources
    if args.source and Path(args.source).exists():
        src = Path(args.source)
        if src.is_file():
            img_list = [src]
        else:
            img_list = list(src.glob("*.jpg")) + list(src.glob("*.png"))
    else:
        # Default: sample from test set
        test_dir = PROJECT_ROOT / "data" / "prepared" / "images" / "test"
        if test_dir.exists():
            img_list = sorted(test_dir.glob("*.*"))[:5]
        else:
            print("No test images found. Please specify --source <path_to_image>")
            return

    print(f"\nProcessing {len(img_list)} image(s)...")
    for img_p in img_list:
        res = process_image(model, img_p, conf_threshold=args.conf)
        if res:
            evt = res["event"]
            print(f"Processed: {img_p.name} | Detections: {len(evt.detections)} | Fire: {evt.has_fire} | Smoke: {evt.has_smoke} | Time: {evt.inference_time_ms:.1f}ms")

    print(f"\nVisual predictions saved to: {PRED_DIR}")


if __name__ == "__main__":
    main()