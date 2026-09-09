"""
Demonstration Script for Phase 2: Temporal Wildfire Stream Simulation
Simulates a live UAV video feed with changing telemetry and feeds frames through the TemporalWildfireEngine.
"""

import sys
import os
import glob
import json
import cv2
import numpy as np

# Ensure project root is in sys.path
sys.path.insert(0, "D:/wildfire-detection")

from temporal.temporal_pipeline import TemporalWildfireEngine
from temporal.geolocation import UAVTelemetry


def run_temporal_stream_demo():
    print("=" * 70)
    print("PHASE 2: TEMPORAL REASONING & UAV STREAM SIMULATION")
    print("=" * 70)

    # Initialize Engine
    weights_path = "D:/wildfire-detection/runs/detect/wildfire_yolo11n/weights/best.pt"
    engine = TemporalWildfireEngine(weights_path=weights_path, conf_threshold=0.30)
    print("Initialized TemporalWildfireEngine on GPU.")

    # Collect sample test images with fire/smoke
    test_images = sorted(glob.glob("D:/wildfire-detection/data/prepared/images/test/*.jpg"))[:20]
    print(f"Loaded {len(test_images)} consecutive stream frames.")

    output_dir = "D:/wildfire-detection/results/temporal_demo"
    os.makedirs(output_dir, exist_ok=True)

    # Simulate UAV flight path (Moving North along forest boundary)
    base_lat = 37.7749
    base_lon = -122.4194
    base_alt = 120.0  # 120m AGL
    heading = 15.0    # 15 deg North-North-East
    pitch = -35.0     # 35 deg look-down angle

    events_log = []

    for idx, img_path in enumerate(test_images):
        frame = cv2.imread(img_path)
        if frame is None:
            continue

        timestamp = idx * 0.1  # 10 FPS simulated stream
        # Move UAV forward 2 meters per frame
        current_lat = base_lat + (idx * 2.0 / 111320.0)
        telemetry = UAVTelemetry(
            latitude=current_lat,
            longitude=base_lon,
            altitude_agl=base_alt,
            heading_deg=heading,
            gimbal_pitch_deg=pitch,
            gimbal_yaw_rel_deg=0.0
        )

        annotated_frame, event = engine.process_frame(frame, timestamp, telemetry)
        events_log.append(event)

        # Save annotated HUD frame
        out_frame_path = os.path.join(output_dir, f"frame_{idx:03d}.jpg")
        cv2.imwrite(out_frame_path, annotated_frame)

        print(f"  Frame {idx+1:02d}/20 | State: {event['state']:<14} | Tracks: {event['tracked_plumes_count']} | Persistent: {event['persistent_plumes_count']}")

    # Save event log JSON
    event_log_path = os.path.join(output_dir, "temporal_stream_events.json")
    with open(event_log_path, "w") as f:
        json.dump(events_log, f, indent=2)

    print("\n" + "=" * 70)
    print(f"DEMO COMPLETE: Processed {len(test_images)} frames.")
    print(f"Annotated HUD frames saved to: {output_dir}")
    print(f"Structured event log saved to: {event_log_path}")
    print("=" * 70)


if __name__ == "__main__":
    run_temporal_stream_demo()