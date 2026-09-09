"""
Multi-UAV Fleet Simulation Runner
Simulates coordinated 3-drone patrol, autonomous detection, QRF drone dispatch, and multi-view fusion.
"""

import sys
import os
import json
import csv
import time
import math
import cv2
import numpy as np

# Ensure project root is in sys.path
sys.path.insert(0, "D:/wildfire-detection")

from net.mqtt_client import MQTTBrokerRouter, MQTTMessage
from swarm.fleet_orchestrator import FleetOrchestrator
from swarm.target_correlator import MultiUAVTargetCorrelator
from swarm.swarm_dispatcher import SwarmDispatcher


def run_full_swarm_simulation(total_steps: int = 120):
    print("=" * 75)
    print("PHASE 5: MULTI-UAV FLEET PATROL & AUTONOMOUS SWARM DISPATCH")
    print("=" * 75)

    output_dir = "D:/wildfire-detection/results/swarm_demo"
    os.makedirs(output_dir, exist_ok=True)

    # 1. Initialize Central Broker, Correlator, and Dispatcher
    broker = MQTTBrokerRouter()
    correlator = MultiUAVTargetCorrelator(cluster_radius_m=60.0)
    dispatcher = SwarmDispatcher(broker=broker, correlator=correlator)

    # 2. Initialize 3-UAV Fleet
    base_lat = 37.7749
    base_lon = -122.4194
    orchestrator = FleetOrchestrator(base_lat=base_lat, base_lon=base_lon, broker=broker)
    orchestrator.initialize_standard_3uav_fleet()

    # 3. Ground Wildfire Target (Located in Sector Alpha at 20m East, 120m North)
    wildfire_targets = [
        {"x": 20.0, "y": 120.0, "radius_m": 12.0, "type": "fire"}
    ]
    fire_lat = base_lat + (120.0 / 111320.0)
    fire_lon = base_lon + (20.0 / (111320.0 * math.cos(math.radians(base_lat))))
    print(f"Active Ground Wildfire Active at GPS: ({fire_lat:.6f}, {fire_lon:.6f}) [Local: 20m E, 120m N]")

    fleet_logs = []
    dt = 0.2  # 5 Hz loop

    print("\nExecuting Multi-UAV Swarm Simulation...")
    print("-" * 75)

    for step in range(total_steps):
        sim_time = step * dt

        # Step all 3 UAV agents concurrently
        results = orchestrator.step_fleet(wildfire_targets, sim_time=sim_time, dt=dt)

        # Record fleet telemetry
        for uav_id, (state, event) in results.items():
            fleet_logs.append({
                "step": step,
                "time_s": round(sim_time, 2),
                "uav_id": uav_id,
                "mode": orchestrator.fleet[uav_id].controller.mode.value,
                "x_m": round(state.x, 2),
                "y_m": round(state.y, 2),
                "alt_m": round(state.z, 2),
                "speed_ms": round(state.groundspeed, 2),
                "heading_deg": round(state.yaw_deg, 1),
                "battery_pct": round(state.battery_percentage, 1),
                "ai_state": event["state"]
            })

        if step % 15 == 0:
            u1_state = results["UAV-01"][0]
            u2_state = results["UAV-02"][0]
            u3_state = results["UAV-03"][0]
            u1_mode = orchestrator.fleet["UAV-01"].controller.mode.value
            u3_mode = orchestrator.fleet["UAV-03"].controller.mode.value
            inc_count = len(correlator.incidents)
            print(f"  Step {step:03d} (t={sim_time:4.1f}s) | UAV-01 [{u1_state.x:4.0f}m, {u1_state.y:4.0f}m, {u1_mode:<12}] | UAV-03 [{u3_state.x:4.0f}m, {u3_state.y:4.0f}m, {u3_mode:<12}] | Incidents: {inc_count}")

    # 4. Save Telemetry CSV
    csv_path = os.path.join(output_dir, "fleet_telemetry.csv")
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fleet_logs[0].keys())
        writer.writeheader()
        writer.writerows(fleet_logs)

    # 5. Save Correlated Incidents JSON
    incidents_json = correlator.get_all_incidents()
    inc_path = os.path.join(output_dir, "swarm_incidents.json")
    with open(inc_path, "w") as f:
        json.dump(incidents_json, f, indent=2)

    print("\n" + "=" * 75)
    print("MULTI-UAV SWARM SIMULATION COMPLETED SUCCESSFULLY!")
    print(f"Fleet Telemetry exported to: {csv_path}")
    print(f"Correlated Incidents exported to: {inc_path}")
    print(f"Total Tracked Wildfire Incidents: {len(incidents_json)}")
    for inc in incidents_json:
        print(f"  -> Incident {inc['incident_id']} | GPS: ({inc['latitude']}, {inc['longitude']}) | Drones: {inc['reporting_uavs']} | State: {inc['state']} | Conf: {inc['fused_confidence']:.2f}")
    print("=" * 75)


if __name__ == "__main__":
    run_full_swarm_simulation(total_steps=120)