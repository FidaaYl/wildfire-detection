"""
infer_video.py - Video Stream Inference & Temporal Event Logging
=================================================================
Processes video files or live camera streams frame-by-frame:
- Performs continuous smoke and fire detection
- Real-time HUD rendering (bounding boxes, class tags, latency, FPS)
- Logs structured detection events for each frame into a sequential JSON log
- Saves annotated MP4 video output to results/predictions/
"""

import os
import sys
import time
import json
import argparse
from pathlib import Path
import cv2
import numpy as np
from tqdm import tqdm
from ultralytics import YOLO

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from inference.detection_schema import create_detection_event
from inference.infer_image import draw_detection_hud

PRED_DIR = PROJECT_ROOT / "results" / "predictions"


def find_best_model() -> Path:
    runs_dir = PROJECT_ROOT / "runs" / "detect"
    candidates = list(runs_dir.rglob("best.pt"))
    if candidates:
        return max(candidates, key=os.path.getmtime)
    return PROJECT_ROOT / "yolo11n.pt"


def process_video_stream(
    model: YOLO,
    video_source: str,
    output_path: Optional_str = None,
    conf_threshold: float = 0.25,
    max_frames: int = 0
):
    # Check if integer (webcam index)
    try:
        source_val = int(video_source)
    except ValueError:
        source_val = video_source

    cap = cv2.VideoCapture(source_val)
    if not cap.isOpened():
        print(f"ERROR: Unable to open video source '{video_source}'")
        return

    # Video properties
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) if isinstance(source_val, str) else 0
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    print(f"Opened Video Stream: {video_source}")
    print(f"Resolution: {width}x{height} | Base FPS: {fps:.1f} | Total Frames: {total_frames or 'Live'}")

    PRED_DIR.mkdir(parents=True, exist_ok=True)
    if output_path is None:
        src_stem = Path(video_source).stem if isinstance(source_val, str) else f"stream_{source_val}"
        output_path = PRED_DIR / f"annotated_{src_stem}.mp4"
        json_log_path = PRED_DIR / f"events_{src_stem}.json"
    else:
        output_path = Path(output_path)
        json_log_path = output_path.with_suffix(".json")

    # Video Writer
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out_writer = cv2.VideoWriter(str(output_path), fourcc, fps, (width, height))

    frame_idx = 0
    events_log = []
    t_start = time.perf_counter()

    pbar = tqdm(total=total_frames if total_frames > 0 else None, desc="Processing Video")

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            frame_idx += 1
            if max_frames > 0 and frame_idx > max_frames:
                break

            t0 = time.perf_counter()
            preds = model(frame, conf=conf_threshold, verbose=False)[0]
            inf_ms = (time.perf_counter() - t0) * 1000.0

            # Create event
            event = create_detection_event(
                source_name=str(video_source),
                frame_index=frame_idx,
                image_width=width,
                image_height=height,
                inference_time_ms=inf_ms,
                raw_boxes=preds.boxes,
                source_type="video_stream"
            )
            events_log.append(event.to_dict())

            # Draw HUD
            annotated_frame = draw_detection_hud(frame, event)
            out_writer.write(annotated_frame)
            pbar.update(1)

    except KeyboardInterrupt:
        print("\nProcessing interrupted by user.")
    finally:
        cap.release()
        out_writer.release()
        pbar.close()

    total_time = time.perf_counter() - t_start
    avg_fps = frame_idx / max(0.001, total_time)

    # Save events log
    with open(json_log_path, "w", encoding="utf-8") as f:
        json.dump({
            "source": str(video_source),
            "total_frames_processed": frame_idx,
            "duration_seconds": round(total_time, 2),
            "average_fps": round(avg_fps, 2),
            "events": events_log
        }, f, indent=2)

    print("\n" + "=" * 60)
    print("VIDEO INFERENCE COMPLETE")
    print("=" * 60)
    print(f"Frames Processed: {frame_idx}")
    print(f"Average Throughput: {avg_fps:.1f} FPS")
    print(f"Annotated Video Saved: {output_path}")
    print(f"Structured Events JSON: {json_log_path}")
    print("=" * 60)


def main():
    parser = argparse.ArgumentParser(description="Wildfire Video Inference")
    parser.add_argument("--source", type=str, required=True, help="Video file path or webcam index (0, 1)")
    parser.add_argument("--out", type=str, default=None, help="Output MP4 video path")
    parser.add_argument("--conf", type=float, default=0.25, help="Confidence threshold")
    parser.add_argument("--max_frames", type=int, default=0, help="Max frames to process (0 for all)")
    parser.add_argument("--model", type=str, default="", help="Path to model weights")
    args = parser.parse_args()

    model_path = Path(args.model) if args.model else find_best_model()
    print(f"Loading Model: {model_path}")
    model = YOLO(str(model_path))

    process_video_stream(
        model=model,
        video_source=args.source,
        output_path=args.out,
        conf_threshold=args.conf,
        max_frames=args.max_frames
    )


if __name__ == "__main__":
    main()