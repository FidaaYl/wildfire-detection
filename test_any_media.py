"""
Interactive Testing Tool for Arbitrary Images, Drone Videos, and Webcam Feeds
Pass any real-world image or video to test early fire, smoke, and ember detection with HUD overlay.
"""

import argparse
import os
import sys
import time
import cv2
import numpy as np

# Ensure project root is in sys.path
sys.path.insert(0, "D:/wildfire-detection")

from temporal.temporal_pipeline import TemporalWildfireEngine
from temporal.geolocation import UAVTelemetry


def test_media(source_path: str, conf_threshold: float = 0.25, save_dir: str = "D:/wildfire-detection/results/test_output"):
    os.makedirs(save_dir, exist_ok=True)
    weights_path = "D:/wildfire-detection/runs/detect/wildfire_yolo11n/weights/best.pt"

    print("=" * 75)
    print("EARLY WILDFIRE & SMOKE DETECTION TESTER")
    print(f"Model Checkpoint: {weights_path}")
    print(f"Input Source: {source_path}")
    print(f"Confidence Threshold: {conf_threshold}")
    print("=" * 75)

    # Initialize AI Pipeline
    engine = TemporalWildfireEngine(weights_path=weights_path, conf_threshold=conf_threshold)

    # Check if input is image or video
    is_image = any(source_path.lower().endswith(ext) for ext in [".jpg", ".jpeg", ".png", ".bmp", ".webp"])

    # Default simulated telemetry
    telemetry = UAVTelemetry(
        latitude=37.7749,
        longitude=-122.4194,
        altitude_agl=100.0,
        heading_deg=45.0,
        gimbal_pitch_deg=-45.0,
        gimbal_yaw_rel_deg=0.0
    )

    if is_image:
        frame = cv2.imread(source_path)
        if frame is None:
            print(f"[ERROR] Could not load image: {source_path}")
            return

        annotated_frame, event = engine.process_frame(frame, timestamp=time.time(), telemetry=telemetry)
        
        out_name = "annotated_" + os.path.basename(source_path)
        out_path = os.path.join(save_dir, out_name)
        cv2.imwrite(out_path, annotated_frame)

        print(f"\n[ANALYSIS RESULT]")
        print(f"  Threat Level: {event['state']}")
        print(f"  Plumes Detected: {event['tracked_plumes_count']}")
        print(f"  Persistent Plumes: {event['persistent_plumes_count']}")
        for i, plume in enumerate(event["plumes"]):
            gps_str = f"({plume['target_lat']:.5f}, {plume['target_lon']:.5f})" if plume.get("target_lat") else "N/A"
            area_val = plume.get("area", 0)
            print(f"   -> Track #{plume['track_id']} | Class: {plume['class_name']} | Conf: {plume['ema_confidence']:.3f} | Area: {area_val:.1f}px | Ground GPS: {gps_str}")
        print(f"\nAnnotated Image Saved to: {out_path}")
        print("=" * 75)

    else:
        # Video stream processing
        cap = cv2.VideoCapture(source_path)
        if not cap.isOpened():
            print(f"[ERROR] Could not open video: {source_path}")
            return

        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        out_name = "annotated_" + os.path.splitext(os.path.basename(source_path))[0] + ".mp4"
        out_path = os.path.join(save_dir, out_name)
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(out_path, fourcc, fps, (width, height))

        print(f"Processing Video ({total_frames} frames at {fps:.1f} FPS)...")
        frame_idx = 0
        threat_frames = 0

        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break

            sim_time = frame_idx / fps
            annotated_frame, event = engine.process_frame(frame, timestamp=sim_time, telemetry=telemetry)
            writer.write(annotated_frame)

            if event["state"] in ["POSSIBLE_SMOKE", "SUSPECTED_FIRE", "CONFIRMED_FIRE"]:
                threat_frames += 1

            if frame_idx % 30 == 0:
                print(f"  Frame {frame_idx:04d}/{total_frames} | State: {event['state']:<14} | Tracks: {event['tracked_plumes_count']}")

            frame_idx += 1

        cap.release()
        writer.release()

        print(f"\n[VIDEO ANALYSIS COMPLETE]")
        print(f"  Total Frames Processed: {frame_idx}")
        print(f"  Threat Frames: {threat_frames} ({(threat_frames/max(1, frame_idx))*100:.1f}%)")
        print(f"  Annotated Video Saved to: {out_path}")
        print("=" * 75)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Test early wildfire detection on any image or video.")
    parser.add_argument("--source", type=str, default="D:/wildfire-detection/data/prepared/images/test/dfire_AoF00000.jpg", help="Path to image or video file.")
    parser.add_argument("--conf", type=float, default=0.25, help="Confidence threshold (0.05 to 0.90).")
    args = parser.parse_args()

    test_media(args.source, args.conf)