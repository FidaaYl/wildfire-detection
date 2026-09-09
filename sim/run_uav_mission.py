"""
End-to-End UAV Autonomous Wildfire Patrol & Inspection Mission Runner
Connects 6-DOF UAV Dynamics + Mission Controller + MAVLink + Camera Simulator + Phase 1/2 AI Engine.
"""

import sys
import os
import time
import math
import json
import csv
import cv2
import numpy as np

# Ensure project root is in sys.path
sys.path.insert(0, "D:/wildfire-detection")

from sim.uav_dynamics import UAVDynamics, UAVState
from sim.mission_controller import MissionController, MissionMode
from sim.mavlink_bridge import MAVLinkBridge
from sim.camera_simulator import CameraSimulator
from temporal.temporal_pipeline import TemporalWildfireEngine
from temporal.geolocation import UAVTelemetry


def run_full_uav_mission(max_steps: int = 150):
    print("=" * 75)
    print("PHASE 3: AUTONOMOUS UAV WILDFIRE PATROL & RESPONSE MISSION")
    print("=" * 75)

    output_dir = "D:/wildfire-detection/results/sim_demo"
    os.makedirs(output_dir, exist_ok=True)

    # 1. Initialize UAV Physics & Dynamics
    home_lat = 37.7749
    home_lon = -122.4194
    uav = UAVDynamics(base_latitude=home_lat, base_longitude=home_lon, initial_altitude=100.0, max_speed_ms=14.0)

    # 2. Initialize Mission Planner & Generate Search Grid
    controller = MissionController(home_lat=home_lat, home_lon=home_lon, patrol_altitude=100.0, cruising_speed_ms=12.0)
    wps = controller.generate_search_grid(area_width_m=500.0, area_height_m=500.0, lane_spacing_m=100.0)
    print(f"Generated Autonomous Search Grid: {len(wps)} waypoints covering 500m x 500m forest sector.")

    # 3. Initialize MAVLink Telemetry Bridge & Virtual Camera
    mavlink = MAVLinkBridge(system_id=1)
    camera = CameraSimulator(image_width=640, image_height=640, fov_horizontal_deg=62.0, fov_vertical_deg=48.0)

    # 4. Initialize Phase 1 + 2 AI Engine
    weights_path = "D:/wildfire-detection/runs/detect/wildfire_yolo11n/weights/best.pt"
    ai_engine = TemporalWildfireEngine(weights_path=weights_path, conf_threshold=0.30)
    print("Initialized Phase 1 + Phase 2 AI Engine (YOLO11n + PlumeTracker + FSM).")

    # 5. Place Simulated Wildfire Event in Forest Sector (East: 200m, North: 220m)
    wildfire_targets = [
        {"x": 200.0, "y": 220.0, "radius_m": 12.0, "type": "fire"}
    ]
    fire_gps_lat = home_lat + (220.0 / 111320.0)
    fire_gps_lon = home_lon + (200.0 / (111320.0 * math.cos(math.radians(home_lat))))
    print(f"Active Ground Wildfire Spawned at GPS: ({fire_gps_lat:.6f}, {fire_gps_lon:.6f}) [Local: 200m E, 220m N]")

    # Logging structures
    telemetry_records = []
    mavlink_records = []
    detection_events = []

    dt = 0.2  # 5 Hz simulation loop
    confirmed_orbit_frames = 0

    print("\nExecuting Autonomous Flight Mission...")
    print("-" * 75)

    for step in range(max_steps):
        sim_time = step * dt

        # A. Mission Controller computes guidance setpoints
        vx_cmd, vy_cmd, z_cmd, yaw_cmd, pitch_cmd = controller.update(uav.state, dt=dt)
        uav.state.gimbal_pitch_deg = pitch_cmd

        # B. UAV Physics step
        state = uav.step(target_vx=vx_cmd, target_vy=vy_cmd, target_z=z_cmd, target_yaw_deg=yaw_cmd, dt=dt)

        # C. Camera Simulator renders synthetic view
        raw_frame = camera.render_frame(state, wildfire_targets, frame_idx=step)

        # D. Convert telemetry for AI Geolocation
        telemetry = UAVTelemetry(
            latitude=state.latitude,
            longitude=state.longitude,
            altitude_agl=state.z,
            heading_deg=state.yaw_deg,
            gimbal_pitch_deg=state.gimbal_pitch_deg,
            gimbal_yaw_rel_deg=state.gimbal_yaw_rel_deg
        )

        # E. Process through Phase 1 + 2 AI Pipeline
        annotated_frame, event = ai_engine.process_frame(raw_frame, sim_time, telemetry)

        # F. MAVLink Telemetry serialization
        mav_pkt = mavlink.generate_telemetry_packet(state, controller.mode.value)
        mavlink_records.append(mav_pkt)

        # G. Autonomous Closed-Loop Threat Reaction
        # If AI detects threat and controller is currently in regular patrol, trigger inspection!
        if event["state"] in ["POSSIBLE_SMOKE", "SUSPECTED_FIRE", "CONFIRMED_FIRE"] and controller.mode == MissionMode.PATROL_GRID:
            # Find closest detected plume with valid GPS
            for plume in event["plumes"]:
                if plume.get("target_lat") is not None:
                    print(f"\n[ALERT] Threat Detected by AI ({event['state']})! Autonomous Mission Controller Rerouting UAV to Target GPS: ({plume['target_lat']:.5f}, {plume['target_lon']:.5f})")
                    controller.trigger_threat_inspection(plume["target_lat"], plume["target_lon"])
                    break

        if controller.mode == MissionMode.ORBITING:
            confirmed_orbit_frames += 1
            if confirmed_orbit_frames >= 30 and event["state"] == "CONFIRMED_FIRE":
                print("\n[VERIFIED] Threat Verified & Fully Documented. Resuming Autonomous Search Grid.")
                controller.resume_patrol_grid()

        # Log records
        telemetry_records.append({
            "step": step,
            "time_s": round(sim_time, 2),
            "mode": controller.mode.value,
            "x_m": round(state.x, 2),
            "y_m": round(state.y, 2),
            "alt_m": round(state.z, 2),
            "speed_ms": round(state.groundspeed, 2),
            "heading_deg": round(state.yaw_deg, 1),
            "battery_pct": round(state.battery_percentage, 1),
            "fsm_state": event["state"],
            "tracked_plumes": event["tracked_plumes_count"],
            "persistent_plumes": event["persistent_plumes_count"]
        })

        # Save HUD frame every 5 steps
        if step % 5 == 0 or controller.mode == MissionMode.ORBITING:
            frame_path = os.path.join(output_dir, f"sim_frame_{step:03d}.jpg")
            cv2.imwrite(frame_path, annotated_frame)

        if step % 15 == 0:
            print(f"  Step {step:03d} (t={sim_time:4.1f}s) | Mode: {controller.mode.value:<16} | Pos: [{state.x:5.1f}m, {state.y:5.1f}m] | Alt: {state.z:4.1f}m | Bat: {state.battery_percentage:.1f}% | AI: {event['state']}")

    # 6. Save Telemetry CSV
    csv_path = os.path.join(output_dir, "flight_telemetry_log.csv")
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=telemetry_records[0].keys())
        writer.writeheader()
        writer.writerows(telemetry_records)

    # 7. Save MAVLink JSON Stream
    mav_path = os.path.join(output_dir, "mavlink_stream.json")
    with open(mav_path, "w") as f:
        json.dump(mavlink_records[:50], f, indent=2)

    print("\n" + "=" * 75)
    print("PHASE 3 MISSION COMPLETED SUCCESSFULLY!")
    print(f"Flight Telemetry Log exported to: {csv_path}")
    print(f"MAVLink Stream exported to: {mav_path}")
    print(f"Simulated HUD Visualizations exported to: {output_dir}")
    print("=" * 75)


if __name__ == "__main__":
    run_full_uav_mission(max_steps=120)